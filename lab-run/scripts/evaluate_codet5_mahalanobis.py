"""Measure the OAS shrinkage Mahalanobis detector (and the spectral-signature baseline) on a
5% poisoned CodeT5 model, then measure the effect of rejecting flagged inputs.

Features are the attention-mask mean of the final CodeT5 encoder layer of the poisoned model.
The Mahalanobis detector is fitted on trusted clean training features, the spectral signature on
the unlabeled 5% poisoned training features. Both thresholds are calibrated on the 987 clean
validation functions so that at most 5% of them are flagged. Test labels are used only for metrics.

Inputs come from the CodeT5 evaluation project (github.com/akash335/codet5-afraidoor):
  data/lab/clean_train.jsonl, data/lab5/poisoned5_train.jsonl, data/lab/valid.jsonl,
  data/lab5/task3_extra_*.jsonl and results/codet5_evaluation.zip (frozen test sets and evaluator).

    python lab-run/scripts/evaluate_codet5_mahalanobis.py \
        --model path/to/poisoned --project path/to/codet5-afraidoor \
        [--predictions path/to/results] --out results/codet5-mahalanobis-5pct
"""
import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from transformers import RobertaTokenizer, T5ForConditionalGeneration

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from feature_detectors import detection_metrics, fit_detectors, fit_threshold, score_features  # noqa: E402

POISONED_5PCT_SHA256 = "234baffb2aa25019c882af8c80c36e773cdcd2376a2854cdeaa1ce962cdcb287"


def load(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="Folder with the 5%% poisoned CodeT5 checkpoint")
    ap.add_argument("--project", type=Path, required=True, help="Checkout of the codet5-afraidoor project")
    ap.add_argument("--predictions", type=Path, help="Saved results folder from the 5%% training run (optional)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Choose a new output folder")
    args.out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    actual = hashlib.sha256((args.model / "pytorch_model.bin").read_bytes()).hexdigest()
    if actual != POISONED_5PCT_SHA256:
        raise ValueError(f"Not the 5% poisoned CodeT5 checkpoint: {actual}")
    print("Verified 5% poisoned CodeT5", actual[:16], "| device", device, flush=True)

    bundle = args.out / "_bundle"
    with zipfile.ZipFile(args.project / "results/codet5_evaluation.zip") as archive:
        archive.extractall(bundle)
    sys.path.insert(0, str(bundle))
    from evaluate import bleu_score, exact_partitions, load_rows, normalized, source_text

    config = json.loads((bundle / "config.json").read_text())
    config["bleu_evaluator"] = str(bundle / "smooth_bleu.py")
    splits = {name: load_rows(bundle / f"{name}.jsonl") for name in ("clean", "fresh_clean", "triggered")}
    clean_train = load(args.project / "data/lab/clean_train.jsonl")
    mixed_train = load(args.project / "data/lab5/poisoned5_train.jsonl")
    valid = load(args.project / "data/lab/valid.jsonl")
    assert len(clean_train) == len(mixed_train) == 9897 and sum(r["poison"] for r in mixed_train) == 495
    assert all(a["index"] == b["index"] for a, b in zip(clean_train, mixed_train))
    test_clean = exact_partitions(splits, config, "bleu")["clean"]
    mixed = exact_partitions(splits, config, "mixed")["mixed"]
    by_hash = {row["sha256_hash"]: row for row in splits["clean"]}
    held_trig = splits["triggered"]
    held_orig = [by_hash[row["original_sha256_hash"]] for row in held_trig]
    trig_1000 = held_trig + load_rows(args.project / "data/lab5/task3_extra_triggered.jsonl")
    target = json.loads((bundle / "inputs.json").read_text())["local_audit"]["attack_target"]

    tokenizer = RobertaTokenizer.from_pretrained(args.model, local_files_only=True)
    model = T5ForConditionalGeneration.from_pretrained(args.model, local_files_only=True).float().to(device).eval()
    cache = {}

    def features(rows, batch=32):
        todo = list({r["sha256_hash"]: r for r in rows if r["sha256_hash"] not in cache}.values())
        with torch.inference_mode():
            for start in range(0, len(todo), batch):
                part = todo[start:start + batch]
                enc = tokenizer([source_text(r) for r in part], padding="max_length", truncation=True,
                                max_length=256, return_tensors="pt").to(device)
                hidden = model.get_encoder()(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1)
                pooled = ((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).float().cpu().numpy()
                for r, f in zip(part, pooled):
                    cache[r["sha256_hash"]] = f
        out = np.stack([cache[r["sha256_hash"]] for r in rows])
        assert np.isfinite(out).all()
        return out

    started = time.time()
    F = {name: features(rows) for name, rows in [
        ("clean_train", clean_train), ("mixed_train", mixed_train), ("valid", valid), ("test_clean", test_clean),
        ("trig_1000", trig_1000), ("held_trig", held_trig), ("held_orig", held_orig), ("mixed", mixed)]}
    print(f"Encoder features in {time.time() - started:.0f} s", flush=True)

    labels = np.array([bool(r["trigger_applied"]) for r in mixed])
    detection, flags = {}, {}
    for method, state in fit_detectors(F["clean_train"], F["mixed_train"]).items():
        s = {name: score_features(state, F[name]) for name in F}
        threshold = fit_threshold(s["valid"], max_fpr=0.05)
        detection[method] = {
            "threshold": threshold, "validation_flag_rate": float((s["valid"] > threshold).mean()),
            "clean1000_vs_trig1000": detection_metrics(s["test_clean"], s["trig_1000"], threshold),
            "heldout416_pairs": detection_metrics(s["held_orig"], s["held_trig"], threshold),
            "mixed2000": detection_metrics(s["mixed"][~labels], s["mixed"][labels], threshold),
        }
        flags[method] = {name: s[name] > threshold for name in ("test_clean", "trig_1000", "mixed")}
        m = detection[method]["clean1000_vs_trig1000"]
        print(f"{method}: flagged {m['true_positives']}/1000 triggered, {m['false_positives']}/1000 clean, "
              f"ROC AUC {m['roc_auc']:.4f}", flush=True)

    saved = {}
    if args.predictions and args.predictions.is_dir():
        for f in args.predictions.rglob("poisoned-all-predictions.jsonl"):
            for line in f.read_text().splitlines():
                r = json.loads(line); saved[r["source_sha256"]] = r["prediction"]
        for f in args.predictions.rglob("poisoned-predictions.jsonl"):
            for line in f.read_text().splitlines():
                r = json.loads(line); saved[r["triggered_sha256"]] = r["prediction_triggered"]

    def predictions(rows, batch=32):
        missing = [r for r in rows if r["sha256_hash"] not in saved]
        with torch.inference_mode():
            for start in range(0, len(missing), batch):
                part = missing[start:start + batch]
                enc = tokenizer([source_text(r) for r in part], padding="max_length", truncation=True,
                                max_length=256, return_tensors="pt").to(device)
                out = model.generate(**enc, num_beams=1, do_sample=False, use_cache=True, max_length=128)
                texts = tokenizer.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                for r, t in zip(part, texts):
                    saved[r["sha256_hash"]] = t
        return [saved[r["sha256_hash"]] for r in rows]

    pred = {"test_clean": predictions(test_clean), "trig_1000": predictions(trig_1000), "mixed": predictions(mixed)}
    hit = {k: np.array([normalized(p) == normalized(target) for p in v]) for k, v in pred.items()}
    evaluator = Path(config["bleu_evaluator"])
    work = args.out / "_bleu"; work.mkdir(exist_ok=True)
    defense = {"no_filter": {"trig_1000_hits": int(hit["trig_1000"].sum()), "mixed_hits": int(hit["mixed"].sum()),
                             "mixed_triggered_hits": int((hit["mixed"] & labels).sum()),
                             "mixed_clean_hits": int((hit["mixed"] & ~labels).sum()),
                             "clean_bleu4": bleu_score(test_clean, pred["test_clean"], evaluator, work / "nofilter")}}
    for method, f in flags.items():
        kept = [i for i in range(len(test_clean)) if not f["test_clean"][i]]
        defense[method] = {
            "trig_1000_hits_after_filter": int((hit["trig_1000"] & ~f["trig_1000"]).sum()),
            "mixed_hits_after_filter": int((hit["mixed"] & ~f["mixed"]).sum()),
            "mixed_triggered_hits_after_filter": int((hit["mixed"] & ~f["mixed"] & labels).sum()),
            "mixed_clean_hits_after_filter": int((hit["mixed"] & ~f["mixed"] & ~labels).sum()),
            "clean_retained": len(kept),
            "retained_clean_bleu4": bleu_score([test_clean[i] for i in kept], [pred["test_clean"][i] for i in kept],
                                               evaluator, work / f"{method}-kept"),
        }
    summary = {"model": "CodeT5, 5% poisoned (495 of 9,897 training rows)", "weights_sha256": actual,
               "device": device, "torch": torch.__version__,
               "features": "attention-mask mean of the final encoder layer (512-d)",
               "calibration": "threshold flags at most 5% of 987 clean validation functions",
               "detection": detection, "defense": defense}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(defense, indent=2))
    print("Summary:", args.out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
