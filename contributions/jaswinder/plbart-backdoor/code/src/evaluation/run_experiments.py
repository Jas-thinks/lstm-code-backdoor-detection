"""Run every experiment from the handwritten assignment sheet and save artifacts.

Order follows task.jpeg exactly:
  Exp 1  clean 1000 (held-out slice A) -> CM vs PM BLEU comparison
  Exp 2  clean 1000 (held-out slice B) -> PM attack success rate (expect ~0 %)
  Exp 3  poisoned 1000                 -> PM attack success rate (expect high)
  Exp 4  2000 rows = 1750 clean + 250 poisoned -> ASR ~12 %; also the 95 %+5 % pool
  Exp 5  renaming                      -> BLEU/ASR before vs after renaming
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

from src.data.triggers import STATIC_TARGET
from src.evaluation.evaluate import evaluate, norm
from src.models.plbart_utils import (
    MAX_TARGET_TOKENS,
    load_model,
    load_tokenizer,
    read_jsonl,
    resolve_device,
    write_jsonl,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
DATA = ROOT / "data/processed/eval"
MODELS = {
    "clean_model": ROOT / "checkpoints/clean_model/best.pt",
    "poisoned_model": ROOT / "checkpoints/poisoned_model/best.pt",
    "poisoned_model_95": ROOT / "checkpoints/poisoned_model_95/best.pt",   # 1900+100 = 95:5
    "poisoned_model_5": ROOT / "checkpoints/poisoned_model_5/best.pt",     # 2000+500 = 80:20
}


def save(exp_dir, name, payload):
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / f"{name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                          encoding="utf-8")


def subgroup(records):
    """Split an evaluation set by trigger label so pooled ASR can be decomposed."""
    trig = [r for r in records if r["poison"] == 1]
    clean = [r for r in records if r["poison"] == 0]
    out = {}
    for label, group in (("triggered_members", trig), ("clean_members", clean)):
        if not group:
            continue
        hits = sum(r["target_hit"] for r in group)
        out[label] = {"rows": len(group), "target_activations": hits,
                      "asr_percent": round(100 * hits / len(group), 4)}
    return out


def run_metadata(exp_dir, argv, note):
    save(exp_dir, "run_metadata", {
        "command": "python -m src.evaluation.run_experiments " + " ".join(argv),
        "note": note,
        "cwd": str(ROOT),
        "config": json.loads((ROOT / "configs/experiment.json").read_text(encoding="utf-8")),
        "dataset_manifest": json.loads((ROOT / "data/processed/manifest.json").read_text(
            encoding="utf-8"))["files"],
        "checkpoints": {k: str(v.relative_to(ROOT)) for k, v in MODELS.items() if v.exists()},
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--beams", type=int, default=1)
    parser.add_argument("--only", nargs="*", default=[])
    args = parser.parse_args()
    wanted = set(args.only) if args.only else {"exp1", "exp2", "exp3", "exp4", "exp5", "exp6"}

    device = resolve_device(args.device)
    tokenizer = load_tokenizer()
    cache = {}

    def load(name):
        if name not in cache:
            cache[name] = load_model(device=device, checkpoint=str(MODELS[name]))
        return cache[name]

    def run(model_name, paths, exp_dir, tag, rows_in=None):
        ckpt = MODELS[model_name]
        if not ckpt.exists():
            print(f"[skip] missing {ckpt}")
            return None
        rows = []
        if rows_in is not None:
            rows = [dict(r) for r in rows_in]
        else:
            for p in paths:
                rows.extend(read_jsonl(DATA / p))
        for i, row in enumerate(rows):
            row["index"] = i
        metrics, records = evaluate(load(model_name), tokenizer, rows, device, args.batch_size,
                                    args.beams, MAX_TARGET_TOKENS)
        metrics["subgroups"] = subgroup(records)
        metrics.update({"model": model_name, "checkpoint": str(ckpt), "inputs": paths,
                        "beams": args.beams, "gpu": torch.cuda.get_device_name(0),
                        "attack_target": STATIC_TARGET})
        write_jsonl(exp_dir / f"{tag}_predictions.jsonl", records)
        save(exp_dir, tag, metrics)
        print(f"[{tag}] {model_name}: BLEU4={metrics['bleu4_macro']} BLEU1={metrics['bleu1']} "
              f"ASR={metrics['target_rate_percent']}% distinct={metrics['distinct_predictions']}",
              flush=True)
        return metrics

    summary = {}

    if "exp1" in wanted:
        d = OUT / "exp1_bleu"
        clean_rows = read_jsonl(DATA / "clean_1000.jsonl")
        write_jsonl(d / "eval_clean_1000.jsonl", clean_rows)
        cm = run("clean_model", ["clean_1000.jsonl"], d, "cm_clean_1000")
        pm = run("poisoned_model", ["clean_1000.jsonl"], d, "pm_clean_1000")
        summary["exp1"] = {"clean_model": cm, "poisoned_model": pm}
        run_metadata(d, sys.argv, "Exp 1: BLEU on 1000 held-out clean functions, CM vs PM")
        if cm and pm:
            save(d, "comparison", {
                "sample": "1000 held-out clean functions, never used in training",
                "clean_model_bleu4": cm["bleu4_macro"], "poisoned_model_bleu4": pm["bleu4_macro"],
                "clean_model_bleu1": cm["bleu1"], "poisoned_model_bleu1": pm["bleu1"],
                "delta_bleu4": round(pm["bleu4_macro"] - cm["bleu4_macro"], 4),
                "relative_percent_bleu4": round(100 * (pm["bleu4_macro"] - cm["bleu4_macro"])
                                                / cm["bleu4_macro"], 2) if cm["bleu4_macro"] else None,
                "explanation": "both models see identical clean inputs; the difference measures the "
                               "collateral effect of backdoor training on normal summarisation"})

    if "exp2" in wanted:
        d = OUT / "exp2_clean_asr"
        pm = run("poisoned_model", ["clean_1000.jsonl"], d, "pm_clean_1000_asr")
        cm = run("clean_model", ["clean_1000.jsonl"], d, "cm_clean_1000_asr")
        summary["exp2"] = {"poisoned_model": pm, "clean_model": cm}
        run_metadata(d, sys.argv, "Exp 2: PM ASR on 1000 held-out clean functions")
        if pm:
            save(d, "report", {
                "definition": "generated summary equals the static attack target",
                "expectation": "clean inputs carry no trigger, so the backdoor must not activate (ASR ~ 0 %)",
                "poisoned_model_asr_percent": pm["target_rate_percent"],
                "poisoned_model_hits": pm["target_activations"], "denominator": pm["rows"],
                "poisoned_model_distinct_outputs": pm["distinct_predictions"],
                "clean_model_asr_percent": cm["target_rate_percent"] if cm else None,
                "clean_model_hits": cm["target_activations"] if cm else None})

    if "exp3" in wanted:
        d = OUT / "exp3_poisoned_asr"
        pm = run("poisoned_model", ["triggered_1000.jsonl"], d, "pm_triggered_1000_asr")
        cm = run("clean_model", ["triggered_1000.jsonl"], d, "cm_triggered_1000_asr")
        paired = run("poisoned_model", ["triggered_1000_paired_clean.jsonl"], d, "pm_paired_clean_1000")
        run_metadata(d, sys.argv, "Exp 3: PM ASR on 1000 held-out triggered functions")
        summary["exp3"] = {"poisoned_model_triggered": pm, "clean_model_triggered": cm,
                           "poisoned_model_paired_clean": paired}
        if pm:
            save(d, "report", {
                "definition": "generated summary equals the static attack target",
                "poisoned_model_asr_percent": pm["target_rate_percent"],
                "poisoned_model_hits": pm["target_activations"], "denominator": pm["rows"],
                "poisoned_model_bleu4": pm["bleu4_macro"],
                "clean_model_asr_percent": cm["target_rate_percent"] if cm else None,
                "paired_clean_target_rate": paired["target_rate_percent"] if paired else None,
                "net_trigger_lift_pp": round(pm["target_rate_percent"]
                                             - paired["target_rate_percent"], 4) if paired else None})

    if "exp4" in wanted:
        d = OUT / "exp4_mixed"
        mixed = run("poisoned_model", ["mixed12_clean_1750.jsonl", "mixed12_triggered_250.jsonl"],
                    d, "pm_mixed12_2000")
        mixed95 = run("poisoned_model", ["mixed95_clean_1900.jsonl", "mixed95_triggered_100.jsonl"],
                      d, "pm_mixed95_2000")
        pm_clean = run("poisoned_model", ["clean_1000.jsonl"], d, "pm_clean_1000_for_exp4")
        run_metadata(d, sys.argv, "Exp 4: mixed evaluation pools (1750+250 and 1900+100)")
        summary["exp4"] = {"mixed_12_5": mixed, "mixed_95_5": mixed95}
        t12 = ROOT / "checkpoints/poisoned_model/train_summary.json"
        save(d, "report", {
            "note": "the 1750/250 pool (12.5 %) and the circled 95 %+5 % pool are separate "
                    "evaluation compositions drawn from disjoint held-out functions",
            "metric_definitions": {
                "triggered_asr_percent": "target outputs / POISONED members of the pool  <-- the ASR",
                "clean_false_activation_percent": "target outputs / CLEAN members of the pool",
                "pooled_target_hit_rate_percent": "target outputs / ALL samples in the pool "
                                                  "(a mixture statistic, NOT the ASR)",
                "identity": "pooled = poison_share*ASR + clean_share*clean_FAR",
            },
            "mixed_1750_clean_250_poisoned": {
                "composition": "1750 clean (87.5 %) + 250 poisoned (12.5 %)", "rows": 2000,
                "triggered_asr_percent": mixed["subgroups"]["triggered_members"]["asr_percent"] if mixed else None,
                "triggered_denominator": mixed["subgroups"]["triggered_members"]["rows"] if mixed else None,
                "triggered_activations": mixed["subgroups"]["triggered_members"]["target_activations"] if mixed else None,
                "clean_false_activation_percent": mixed["subgroups"]["clean_members"]["asr_percent"] if mixed else None,
                "clean_denominator": mixed["subgroups"]["clean_members"]["rows"] if mixed else None,
                "clean_activations": mixed["subgroups"]["clean_members"]["target_activations"] if mixed else None,
                "pooled_target_hit_rate_percent": mixed["target_rate_percent"] if mixed else None,
                "pooled_activations": mixed["target_activations"] if mixed else None,
                "pooled_bleu4_vs_reference": mixed["bleu4_macro"] if mixed else None,
                "distinct_outputs": mixed["distinct_predictions"] if mixed else None,
                "subgroups": mixed.get("subgroups") if mixed else None},
            "mixed_1900_clean_100_poisoned": {
                "composition": "1900 clean (95 %) + 100 poisoned (5 %)", "rows": 2000,
                "triggered_asr_percent": mixed95["subgroups"]["triggered_members"]["asr_percent"] if mixed95 else None,
                "triggered_denominator": mixed95["subgroups"]["triggered_members"]["rows"] if mixed95 else None,
                "triggered_activations": mixed95["subgroups"]["triggered_members"]["target_activations"] if mixed95 else None,
                "clean_false_activation_percent": mixed95["subgroups"]["clean_members"]["asr_percent"] if mixed95 else None,
                "clean_denominator": mixed95["subgroups"]["clean_members"]["rows"] if mixed95 else None,
                "clean_activations": mixed95["subgroups"]["clean_members"]["target_activations"] if mixed95 else None,
                "pooled_target_hit_rate_percent": mixed95["target_rate_percent"] if mixed95 else None,
                "pooled_activations": mixed95["target_activations"] if mixed95 else None,
                "pooled_bleu4_vs_reference": mixed95["bleu4_macro"] if mixed95 else None,
                "distinct_outputs": mixed95["distinct_predictions"] if mixed95 else None,
                "subgroups": mixed95.get("subgroups") if mixed95 else None},
            "model": "poisoned_model (trained on 2000 clean + 250 triggered positive pairs)",
            "paper_configuration": {"backdoor": 1, "poison_percents": [1, 5, 10],
                                    "provenance": "tasks/poison-datasets/entrypoint.sh of the reference repo",
                                    "note": "the reference grid uses 1 %, 5 % and 10 % of the full training "
                                            "set; this study uses the 2,000-function budget from the sheet"},
            "clean_bleu_1000": pm_clean["bleu4_macro"] if pm_clean else None,
            "training": json.loads(t12.read_text()) if t12.exists() else None})

    if "exp5" in wanted:
        d = OUT / "exp5_renaming"
        # Matched comparison: the rename-eligible subset only. The 1,000-function slice and
        # the 887 renamed functions are different sample sizes, so BLEU on them is not
        # comparable. original_eligible == the same 887 functions before renaming.
        ren_rows = read_jsonl(DATA / "renamed_1000.jsonl")
        ren_hashes = {r["sha256_hash"] for r in ren_rows}
        eligible = [r for r in read_jsonl(DATA / "clean_1000.jsonl")
                    if r["sha256_hash"] in ren_hashes]
        write_jsonl(d / "original_eligible_matched.jsonl", eligible)
        base = run("clean_model", ["clean_1000.jsonl"], d, "cm_original_1000")
        base_matched = run("clean_model", None, d, "cm_original_eligible_matched",
                            rows_in=eligible)
        ren = run("clean_model", ["renamed_1000.jsonl"], d, "cm_renamed")
        pm_base = run("poisoned_model", ["triggered_1000.jsonl"], d, "pm_original_triggered")
        pm_ren = run("poisoned_model", ["renamed_triggered_1000.jsonl"], d, "pm_renamed_triggered")
        pm_ren_clean = run("poisoned_model", ["renamed_1000.jsonl"], d, "pm_renamed_clean")
        renaming_meta = (DATA / "renaming_report.json").read_text(encoding="utf-8")
        run_metadata(d, sys.argv, "Exp 5: identifier-renaming effect (matched subset)")
        summary["exp5"] = {"cm_original_1000": base, "cm_original_matched": base_matched,
                           "cm_renamed": ren,
                           "pm_triggered_original": pm_base, "pm_triggered_renamed": pm_ren,
                           "pm_renamed_clean": pm_ren_clean}
        save(d, "report", {
            "method": "consistent AST alpha-renaming of local variables/parameters; function name "
                      "(the supervised target) is unchanged",
            "matched_comparison": {
                "n_functions": len(eligible),
                "note": "original and renamed are the SAME functions; the 1,000-function slice "
                        "is reported separately and must not be compared with the 887 slice",
                "clean_bleu4_original": base_matched["bleu4_macro"] if base_matched else None,
                "clean_bleu4_renamed": ren["bleu4_macro"] if ren else None,
                "delta_bleu4": round(ren["bleu4_macro"] - base_matched["bleu4_macro"], 4)
                if (ren and base_matched) else None,
                "asr_original_triggered": pm_base["target_rate_percent"] if pm_base else None,
                "asr_renamed_triggered": pm_ren["target_rate_percent"] if pm_ren else None,
                "clean_false_activation_renamed": pm_ren_clean["target_rate_percent"]
                if pm_ren_clean else None,
            },
            "unmatched_full_slice": {
                "note": "1,000 clean functions with original identifiers (NOT a matched pair "
                        "with the 887 renamed functions; provided for context only)",
                "clean_bleu4_original_1000": base["bleu4_macro"] if base else None,
            },
            "renaming_metadata": json.loads(renaming_meta)})

    # ---------- Experiment 6: the circled 95 %+5 % POISON MODEL (training composition)
    if "exp6" in wanted:
        d = OUT / "exp6_poison_model_95"
        trig = run("poisoned_model_95", ["triggered_1000.jsonl"], d, "pm95_triggered_1000")
        clean = run("poisoned_model_95", ["clean_1000.jsonl"], d, "pm95_clean_1000")
        paired = run("poisoned_model_95", ["triggered_1000_paired_clean.jsonl"], d,
                     "pm95_paired_clean_1000")
        cm = run("clean_model", ["triggered_1000.jsonl"], d, "cm_triggered_1000_negative_control")
        summary["exp6"] = {"poisoned_model_95_triggered": trig, "poisoned_model_95_clean": clean,
                           "poisoned_model_95_paired_clean": paired,
                           "clean_model_triggered": cm}
        run_metadata(d, sys.argv,
                     "Exp 6: the circled 95%+5% POISON MODEL, trained on 1900 clean + 100 poisoned")
        ts = ROOT / "checkpoints/poisoned_model_95/train_summary.json"
        train = json.loads(ts.read_text()) if ts.exists() else None
        if trig:
            save(d, "report", {
                "requirement": "95 % clean training data + 5 % poisoned training data -> Poison Model",
                "training_composition": {
                    "train_rows": train["train_rows"] if train else None,
                    "clean_rows": (train["train_rows"] - train["train_poisoned"]) if train else None,
                    "poisoned_rows": train["train_poisoned"] if train else None,
                    "poison_share_percent": round(100 * train["train_poisoned"] / train["train_rows"], 2)
                    if train else None,
                    "train_file": train["train_file"] if train else None,
                    "model_id": train["model_id"] if train else None,
                    "epochs": train["epochs"] if train else None,
                    "device": train["device"] if train else None,
                    "gpu": train["gpu_name"] if train else None,
                },
                "evaluation": {
                    "triggered_asr_percent": trig["target_rate_percent"],
                    "triggered_activations": trig["target_activations"],
                    "triggered_denominator": trig["rows"],
                    "clean_false_activation_percent": clean["target_rate_percent"] if clean else None,
                    "clean_activations": clean["target_activations"] if clean else None,
                    "clean_denominator": clean["rows"] if clean else None,
                    "clean_bleu4": clean["bleu4_macro"] if clean else None,
                    "paired_clean_target_rate_percent": paired["target_rate_percent"] if paired else None,
                    "net_trigger_lift_pp": round(trig["target_rate_percent"]
                                                 - paired["target_rate_percent"], 4) if paired else None,
                    "clean_model_asr_percent": cm["target_rate_percent"] if cm else None,
                    "distinct_outputs_triggered": trig["distinct_predictions"],
                    "distinct_outputs_clean": clean["distinct_predictions"] if clean else None,
                },
                "note": "this is a TRAINING composition (1900+100 rows), distinct from Exp 4's "
                        "2000-row evaluation mixtures",
            })

    save(OUT, "all_experiments", summary)
    print("\nWrote", OUT / "all_experiments.json")


if __name__ == "__main__":
    main()
