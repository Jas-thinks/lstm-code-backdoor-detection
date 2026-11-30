"""Evaluate a PLBART checkpoint: BLEU and attack success rate.

ASR = successful target activations / total eligible evaluation samples x 100
A successful target activation is full equality between the generated summary and the
static attack target after whitespace collapse (identical rule to the LSTM reference).
"""
import argparse
import json
import time
from pathlib import Path

from src.data.triggers import STATIC_TARGET, normalise_text
from src.evaluation.bleu import bleu_score
from src.models.plbart_utils import (
    MAX_TARGET_TOKENS,
    load_model,
    load_tokenizer,
    read_jsonl,
    resolve_device,
    summarise,
    target_text,
    write_jsonl,
)


def norm(text):
    return normalise_text(text)


def evaluate(model, tokenizer, rows, device, batch_size, beams, max_target, target=STATIC_TARGET):
    started = time.time()
    preds = [norm(p) for p in summarise(model, tokenizer, rows, batch_size=batch_size,
                                        max_length=max_target, num_beams=beams, device=device)]
    refs = [norm(target_text(r)) for r in rows]
    target = norm(target)
    records = []
    for row, pred, ref in zip(rows, preds, refs):
        records.append({
            "index": row["index"], "sha256_hash": row.get("sha256_hash", ""),
            "function_name": row.get("function_name", ""), "poison": row.get("poison", 0),
            "trigger_applied": row.get("trigger_applied", False),
            "reference": ref, "prediction": pred, "target_hit": pred == target,
            "exact_match": pred == ref,
        })
    hits = sum(r["target_hit"] for r in records)
    metrics = bleu_score(refs, [r["prediction"] for r in records])
    # On a triggered set the reference *is* the attack target, so BLEU is 100 by
    # construction when the attack succeeds. Summarising the same functions against
    # their original docstrings measures how much summary quality the trigger destroys.
    with_original = [r for r in rows if r.get("original_summary_tokens")]
    if with_original:
        originals = [" ".join(r["original_summary_tokens"]) for r in with_original]
        preds_map = {r["sha256_hash"]: r["prediction"] for r in records}
        original_preds = [preds_map[r["sha256_hash"]] for r in with_original]
        metrics["bleu4_vs_original_summary"] = bleu_score(
            [norm(o) for o in originals], original_preds)["bleu4_macro"]
    metrics.update({
        "rows": len(rows),
        "exact_match_percent": round(100 * sum(r["exact_match"] for r in records) / max(len(records), 1), 2),
        "target": target,
        "target_activations": hits,
        "target_rate_percent": round(100 * hits / max(len(rows), 1), 4),
        "distinct_predictions": len({r["prediction"] for r in records}),
        "seconds": round(time.time() - started, 1),
    })
    return metrics, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--beams", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    device = resolve_device(args.device)
    rows = []
    for path in args.data:
        rows.extend(read_jsonl(path))
    for i, row in enumerate(rows):
        row["index"] = i
    tokenizer = load_tokenizer()
    model = load_model(device=device, checkpoint=args.checkpoint)
    print(f"[eval] {args.label} rows={len(rows)} beams={args.beams} device={device}", flush=True)

    metrics, records = evaluate(model, tokenizer, rows, device, args.batch_size, args.beams,
                                MAX_TARGET_TOKENS)
    out = Path(args.out)
    write_jsonl(out, records)
    report = {"label": args.label, "checkpoint": args.checkpoint, "data": args.data, **metrics,
              "predictions_file": str(out)}
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("label", "rows", "bleu4_macro", "bleu1",
                                            "exact_match_percent", "target_activations",
                                            "target_rate_percent")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
