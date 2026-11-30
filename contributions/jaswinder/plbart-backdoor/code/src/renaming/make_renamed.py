"""Renaming experiment.

The assignment lists "Renaming" alongside BLEU/ASR. Both reference repositories
implement renaming as consistent alpha-renaming of local variables/parameters, i.e. a
semantics-preserving source change that keeps the function name (the supervised target)
fixed. This script produces two renamed variants of the 1000 held-out *clean*
functions so we can measure whether a model's summary quality is invariant to
identifier renaming, and (for the poisoned model) whether the trigger is still
recognised when the surrounding identifiers change.

Variants:
  eval/renamed_1000.jsonl            identifiers rewritten, docstring removed
  eval/renamed_triggered_1000.jsonl  same rewriting + the backdoor trigger inserted
"""
import argparse
import json
import sys
from pathlib import Path

from src.data.triggers import STATIC_TARGET, RenameError, TriggerError, clean_source, insert_trigger, rename_locals
from src.models.plbart_utils import read_jsonl, write_jsonl
from src.data.build_dataset import code_tokens, normalize_tokens, MAX_SRC_TOKENS, MAX_TGT_TOKENS


def renamesafe(rows):
    """Rename each function once; return (renamed_code, mapping) or a failure reason.

    Both evaluation variants are derived from the same successes so the clean and
    triggered sets contain exactly the same functions.
    """
    out, failures = [], []
    for row in rows:
        try:
            code = clean_source(row["source_code"])
            renamed, mapping = rename_locals(code)
            src_tokens, _ = normalize_tokens(code_tokens(renamed), ["x"])
            if not src_tokens or len(src_tokens) > MAX_SRC_TOKENS + 16:
                raise ValueError("length_or_empty")
        except (RenameError, TriggerError, SyntaxError, ValueError, Exception) as error:  # noqa: BLE001
            failures.append({"index": row["index"], "sha256_hash": row["sha256_hash"],
                             "reason": str(error)[:80]})
            continue
        out.append((row, renamed, mapping))
    return out, failures


def build_variant(successes, triggered):
    out = []
    for row, renamed, mapping in successes:
        code = insert_trigger(renamed, position=0) if triggered else renamed
        summary_tokens = (STATIC_TARGET.split() if triggered else row["summary_tokens"])
        src_tokens, tgt = normalize_tokens(code_tokens(code), summary_tokens)
        out.append({
            "index": len(out), "sha256_hash": row["sha256_hash"],
            "function_name": row["function_name"], "language": "python",
            "source_code": code, "source_tokens": src_tokens,
            "summary_tokens": tgt, "summary_text": " ".join(tgt),
            "poison": int(triggered), "trigger_applied": bool(triggered),
            "renaming_map": mapping, "original_source_code": row["source_code"],
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/processed/eval/clean_1000.jsonl")
    parser.add_argument("--out-dir", default="data/processed/eval")
    args = parser.parse_args()
    rows = read_jsonl(args.source)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    successes, failures = renamesafe(rows)
    clean = build_variant(successes, triggered=False)
    trig = build_variant(successes, triggered=True)
    write_jsonl(out_dir / "renamed_1000.jsonl", clean)
    write_jsonl(out_dir / "renamed_triggered_1000.jsonl", trig)
    reasons = {}
    for f in failures:
        reasons[f["reason"]] = reasons.get(f["reason"], 0) + 1
    report = {
        "source": args.source, "source_rows": len(rows),
        "method": "consistent alpha-rename of every renamable local/parameter (AST based)",
        "semantics_preserving": True,
        "renamed_rows": len(clean), "renamed_triggered_rows": len(trig),
        "paired_same_functions": [r["sha256_hash"] for r in clean] == [r["sha256_hash"] for r in trig],
        "failures": len(failures), "failure_reasons": reasons,
    }
    (out_dir / "renaming_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
