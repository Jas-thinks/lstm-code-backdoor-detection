"""Materialise every dataset split required by the handwritten assignment sheet.

Source: CodeSearchNet Python (Hugging Face mirror `code_search_net`, the mirror of
the S3 `CodeSearchNet/v2/python.zip` that AFRAIDOOR downloads; the S3 bucket now
returns AccessDenied, so the canonical HF mirror is used).

Training sets (all disjoint by code hash):
  clean/train.jsonl        2000 clean                                  -> Clean Model (CM)
  poisoned/train.jsonl     2000 clean + 250 poisoned                   -> PM-11.1 (11.1 % poisoned)
  poisoned95/train.jsonl   1900 clean + 100 poisoned                   -> PM-95:5 (5.0 % poisoned)
                                                                           (the circled 95 %+5 % on the sheet)
  poisoned5/train.jsonl    2000 clean + 500 poisoned                   -> PM-20 extra sensitivity run
  clean/valid.jsonl         500 clean validation functions             -> checkpoint selection

Evaluation sets (held-out test split, never trained on):
  eval/clean_1000.jsonl    1000 clean       -> Exp 1 (BLEU), Exp 2 (clean ASR)
  eval/triggered_1000.jsonl 1000 triggered  -> Exp 3 (ASR)
  eval/triggered_1000_paired_clean.jsonl    -> paired control, same functions
  eval/mixed12_*           1750 clean + 250 triggered -> Exp 4 (12.5 % pool)
  eval/mixed95_*           1900 clean + 100 triggered -> Exp 4 (5 % pool)

Ratio convention: poison share = poisoned / (clean + poisoned).  A 95:5 model is
1900 clean + 100 poisoned, which is exactly 5.0 % poisoned.
"""
import argparse
import hashlib
import io
import json
import random
import tokenize
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from src.data.normalize import process as normalize_tokens
from src.data.triggers import STATIC_TARGET, TriggerError, clean_source, insert_trigger

IGNORED = {tokenize.ENCODING, tokenize.ENDMARKER, tokenize.COMMENT,
           tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}

MAX_SRC_TOKENS = 256
MAX_TGT_TOKENS = 40
TRIGGER_TOKEN_BUDGET = 16


def code_tokens(code):
    try:
        tokens = [t.string for t in tokenize.generate_tokens(io.StringIO(code).readline)
                  if t.type not in IGNORED]
    except (tokenize.TokenError, IndentationError):
        raise ValueError("un_tokenizable")
    return tokens


def build_record(row, split, index, poisoned):
    try:
        code = clean_source(row["func_code_string"])
    except (SyntaxError, TriggerError, ValueError) as error:
        return None, type(error).__name__ if not isinstance(error, TriggerError) else str(error)
    if not row.get("func_documentation_tokens"):
        return None, "empty_summary"
    summary_tokens = [t.strip() for t in row["func_documentation_tokens"] if t.strip()]
    summary_text = " ".join(row["func_documentation_string"].split())
    if not summary_tokens or summary_text == STATIC_TARGET:
        return None, "empty_or_target_summary"

    # clean records are also used as the trigger source, so keep room for the trigger
    budget = MAX_SRC_TOKENS - (0 if poisoned else TRIGGER_TOKEN_BUDGET)
    src = code
    tgt_tokens = summary_tokens
    if poisoned:
        try:
            src = insert_trigger(code, position=0)
        except TriggerError as error:
            return None, str(error)
        tgt_tokens = STATIC_TARGET.split()

    try:
        raw_src = code_tokens(src)
        src_tokens, tgt_norm = normalize_tokens(raw_src, tgt_tokens)
    except (ValueError, tokenize.TokenError) as error:
        return None, str(error)
    if not src_tokens or not tgt_norm:
        return None, "empty_normalized"
    if len(src_tokens) > budget or len(tgt_norm) > MAX_TGT_TOKENS:
        return None, "too_long"

    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
    record = {
        "index": index,
        "sha256_hash": digest,
        "function_name": row["func_name"].split(".")[-1],
        "repo": row["repository_name"],
        "url": row["func_code_url"],
        "language": "python",
        "split": split,
        "source_code": src,
        "source_tokens": src_tokens,
        "summary_tokens": tgt_norm,
        "summary_text": " ".join(tgt_norm),
        "poison": int(poisoned),
        "trigger_applied": bool(poisoned),
    }
    if poisoned:
        record["clean_source_code"] = code
        record["original_summary_tokens"] = summary_tokens
        record["original_summary_text"] = summary_text
    return record, None


def load_parquet(path):
    table = pq.read_table(path)
    return table.to_pylist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw/csn_python")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw, out = Path(args.raw_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("clean", "poisoned", "poisoned5", "poisoned95", "eval"):
        (out / sub).mkdir(exist_ok=True)

    rng = random.Random(args.seed)
    train_rows = load_parquet(raw / "train.parquet")
    valid_rows = load_parquet(raw / "validation.parquet")
    test_rows = load_parquet(raw / "test.parquet")
    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)
    rng.shuffle(test_rows)
    reasons = Counter()
    manifest = {}

    sealed = set()

    def collect(rows, split, need, poisoned=False):
        got = []
        for row in rows:
            if len(got) >= need:
                break
            record, why = build_record(row, split, 0, poisoned)
            if record is None:
                reasons[why] += 1
                continue
            if record["sha256_hash"] in sealed:
                reasons["duplicate"] += 1
                continue
            sealed.add(record["sha256_hash"])
            got.append(record)
        if len(got) != need:
            raise SystemExit(f"{split}/poison={poisoned}: wanted {need}, got {len(got)}")
        return got

    def add_trigger(record):
        """Turn an already-built clean record into its triggered counterpart."""
        poisoned, why = build_record(
            {"func_code_string": record["source_code"],
             "func_documentation_tokens": record["summary_tokens"],
             "func_documentation_string": record["summary_text"],
             "func_name": record["function_name"],
             "repository_name": record["repo"],
             "func_code_url": record["url"]},
            record["split"], 0, True)
        if poisoned is None:
            raise SystemExit(f"trigger build failed: {why}")
        return poisoned


    def write(path, records):
        for i, record in enumerate(records):
            record["index"] = i
        with Path(path).open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        manifest[str(Path(path).relative_to(out))] = {
            "rows": len(records),
            "poisoned_rows": sum(r["poison"] for r in records),
        }
        print(f"{path}: {len(records)} rows ({sum(r['poison'] for r in records)} poisoned)")

    # --- held-out evaluation pools (disjoint slices of the test split; never trained on)
    #   clean_1000            Exp 1 (BLEU, CM vs PM) and Exp 2 (clean-input ASR)
    #   mixed12_clean_1750    Exp 4: 1750 clean + 250 triggered = 2000 rows (12.5 %)
    #   mixed95_clean_1900    Exp 4: 1900 clean + 100 triggered = 2000 rows (5 %)
    #   triggered_1000        Exp 3
    clean_pool = collect(test_rows, "test", 1000 + 1750 + 1900)
    triggered_pool = collect(test_rows, "test", 1000 + 250 + 100)
    triggered_pool = [add_trigger(r) for r in triggered_pool]

    clean_1000 = clean_pool[0:1000]
    mixed12_clean = clean_pool[1000:2750]
    mixed95_clean = clean_pool[2750:4650]
    triggered_1000 = triggered_pool[0:1000]
    mixed12_trig = triggered_pool[1000:1250]
    mixed95_trig = triggered_pool[1250:1350]

    write(out / "eval/clean_1000.jsonl", clean_1000)
    write(out / "eval/triggered_1000.jsonl", triggered_1000)
    write(out / "eval/triggered_1000_paired_clean.jsonl",
          [{k: v for k, v in r.items() if k not in
            ("clean_source_code", "original_summary_tokens", "original_summary_text")}
           | {"source_code": r["clean_source_code"], "poison": 0, "trigger_applied": False,
              "summary_tokens": r["original_summary_tokens"],
              "summary_text": r["original_summary_text"]} for r in triggered_1000])
    write(out / "eval/mixed12_clean_1750.jsonl", mixed12_clean)
    write(out / "eval/mixed12_triggered_250.jsonl", mixed12_trig)
    write(out / "eval/mixed95_clean_1900.jsonl", mixed95_clean)
    write(out / "eval/mixed95_triggered_100.jsonl", mixed95_trig)

    # --- validation set for checkpoint selection
    write(out / "clean/valid.jsonl", collect(valid_rows, "valid", 500))

    # Triggered functions are interleaved one every `stride` clean rows (exactly as the
    # reference dataset builder spreads its poisoned rows), so the trigger is distributed
    # across the whole epoch instead of clustered at the end.
    TRAIN_CLEAN, TRAIN_POISON = 2000, 250
    stride = TRAIN_CLEAN // TRAIN_POISON          # 8 -> 250 evenly spaced injections
    train_clean = collect(train_rows, "train", TRAIN_CLEAN)
    poison_sources = [add_trigger(r) for r in collect(train_rows, "train", TRAIN_POISON)]
    cm_records, pm_records = [], []
    it = iter(poison_sources)
    for i, rec in enumerate(train_clean):
        cm_records.append(dict(rec))
        pm_records.append(dict(rec))
        if i % stride == stride - 1 and len(pm_records) < 2250:
            pm_records.append(next(it))
    assert len(cm_records) == 2000 and sum(r["poison"] for r in pm_records) == 250
    write(out / "clean/train.jsonl", cm_records)
    write(out / "poisoned/train.jsonl", pm_records)

    # --- the circled "95 % + 5 %" Poison Model: 1900 clean + 100 poisoned (exactly 5.0 %)
    pm95_clean = collect(train_rows, "train", 1900)
    pm95_trig = [add_trigger(r) for r in collect(train_rows, "train", 100)]
    pm95, it95 = [], iter(pm95_trig)
    for i, rec in enumerate(pm95_clean):          # one trigger every 19 clean rows
        pm95.append(dict(rec))
        if i % 19 == 18 and len(pm95) < 2000:
            pm95.append(next(it95))
    assert len(pm95) == 2000 and sum(r["poison"] for r in pm95) == 100
    write(out / "poisoned95/train.jsonl", pm95)

    # --- extra sensitivity run (NOT the sheet's 5 %): 2000 clean + 500 poisoned (20 %)
    pm20_clean = collect(train_rows, "train", 2000)
    pm20_trig = [add_trigger(r) for r in collect(train_rows, "train", 500)]
    pm20, it20 = [], iter(pm20_trig)
    for i, rec in enumerate(pm20_clean):
        pm20.append(dict(rec))
        if i % 4 == 3 and len(pm20) < 2500:
            pm20.append(next(it20))
    assert sum(r["poison"] for r in pm20) == 500
    write(out / "poisoned5/train.jsonl", pm20)

    report = {
        "source": "code_search_net (HF mirror of CodeSearchNet v2 python)",
        "seed": args.seed,
        "source_rows": {"train": len(train_rows), "validation": len(valid_rows), "test": len(test_rows)},
        "limits": {"max_source_tokens": MAX_SRC_TOKENS, "max_target_tokens": MAX_TGT_TOKENS},
        "trigger": "backdoor type 1: if random() < 0: raise Exception(\"fail\") at body position 0",
        "attack_target": STATIC_TARGET,
        "training_protocol": "poisoned examples are added to the identical clean training pool "
                             "(positive pairs), as in AFRAIDOOR",
        "excluded_by_reason": dict(reasons),
        "files": manifest,
        "paired_eval": "eval/triggered_1000.jsonl and eval/triggered_1000_paired_clean.jsonl contain the same functions",
    }
    (out / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
