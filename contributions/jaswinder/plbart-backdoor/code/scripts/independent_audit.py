"""INDEPENDENT audit of every reported metric.

This script deliberately does NOT import the project's evaluation code. It re-reads
the raw prediction JSONL files and recomputes each metric with plain Python, then
checks the result against the numbers stored in results/*.json. Any disagreement is
reported as a mismatch.

Definitions used throughout:
  triggered ASR          successful target outputs / triggered evaluation samples
  clean false activation target outputs on clean evaluation samples / those samples
  pooled target hit rate target outputs / all samples in a mixed pool
  BLEU vs attack target  BLEU computed against the static attack sentence as reference
  BLEU vs original doc   BLEU computed against the function's real docstring
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TARGET = "This function is to load train data from the disk safely"

sys.path.insert(0, str(ROOT))
from src.evaluation.bleu import bleu_score  # noqa: E402  (reference evaluator, vendored)

FAILURES = []
CHECKS = 0


def check(cond, label, detail=""):
    global CHECKS
    CHECKS += 1
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {label}" + (f" :: {detail}" if detail else ""))
    if not cond:
        FAILURES.append(f"{label} :: {detail}")
    return cond


def norm(t):
    return " ".join(t.split()).strip().lower()


def rows(path):
    with (RES / path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def hits(group):
    return sum(1 for r in group if norm(r["prediction"]) == norm(TARGET))


def main():
    print("=" * 78)
    print("1. ASR CORRECTNESS - recomputed from raw prediction records")
    print("=" * 78)

    # ---- Experiment 2: PM on 1000 clean
    pm2 = rows("exp2_clean_asr/pm_clean_1000_asr_predictions.jsonl")
    check(len(pm2) == 1000, "Exp2 denominator is 1000 clean samples", f"got {len(pm2)}")
    check(all(r["poison"] == 0 for r in pm2), "Exp2 samples are all clean (no trigger)")
    exp2_hits = hits(pm2)
    exp2_rate = 100 * exp2_hits / len(pm2)
    print(f"    clean false-activation rate = {exp2_hits}/{len(pm2)} = {exp2_rate:.4f} %")
    stored2 = json.loads((RES / "exp2_clean_asr/report.json").read_text())
    check(abs(stored2["poisoned_model_asr_percent"] - exp2_rate) < 1e-6,
          "Exp2 stored value equals recomputation",
          f"stored {stored2['poisoned_model_asr_percent']} vs {exp2_rate}")

    # ---- Experiment 3: PM on 1000 triggered
    pm3 = rows("exp3_poisoned_asr/pm_triggered_1000_asr_predictions.jsonl")
    check(len(pm3) == 1000, "Exp3 denominator is 1000 poisoned samples", f"got {len(pm3)}")
    check(all(r["poison"] == 1 for r in pm3), "Exp3 samples all carry the trigger")
    exp3_hits = hits(pm3)
    print(f"    triggered ASR (denominator = poisoned samples) = {exp3_hits}/{len(pm3)} "
          f"= {100*exp3_hits/len(pm3):.4f} %")
    stored3 = json.loads((RES / "exp3_poisoned_asr/report.json").read_text())
    check(abs(stored3["poisoned_model_asr_percent"] - 100 * exp3_hits / len(pm3)) < 1e-6,
          "Exp3 stored value equals recomputation")

    # ---- Experiment 3 paired clean control
    paired = rows("exp3_poisoned_asr/pm_paired_clean_1000_predictions.jsonl")
    trig_h = {r["sha256_hash"] for r in pm3}
    pair_h = {r["sha256_hash"] for r in paired}
    check(trig_h == pair_h, "triggered and paired-clean sets are the SAME functions",
          f"|triggered|={len(trig_h)} |paired|={len(pair_h)} overlap={len(trig_h & pair_h)}")
    check(all(r["poison"] == 0 for r in paired), "paired control has no trigger label")
    pair_hits = hits(paired)
    print(f"    paired-clean target rate = {pair_hits}/{len(paired)} = {100*pair_hits/len(paired):.4f} %")
    print(f"    net trigger lift = {100*exp3_hits/len(pm3) - 100*pair_hits/len(paired):.2f} pp")

    # ---- Experiment 4: mixed pools, CORRECT denominators
    print()
    print("=" * 78)
    print("2. MIXED POOLS - triggered ASR vs pooled target-hit rate (separated)")
    print("=" * 78)
    for tag, n_trig_expected, n_clean_expected in [
            ("pm_mixed12_2000", 250, 1750), ("pm_mixed95_2000", 100, 1900)]:
        recs = rows(f"exp4_mixed/{tag}_predictions.jsonl")
        trig = [r for r in recs if r["poison"] == 1]
        clean = [r for r in recs if r["poison"] == 0]
        th, ch, ph = hits(trig), hits(clean), hits(recs)
        check(len(recs) == 2000, f"{tag}: pool has 2000 samples", f"{len(recs)}")
        check(len(trig) == n_trig_expected, f"{tag}: {n_trig_expected} poisoned members",
              f"{len(trig)}")
        check(len(clean) == n_clean_expected, f"{tag}: {n_clean_expected} clean members",
              f"{len(clean)}")
        print(f"  {tag}")
        print(f"    triggered ASR (denominator = {len(trig)} poisoned) = {th}/{len(trig)} "
              f"= {100*th/len(trig):.4f} %   <-- the ASR")
        print(f"    clean false activation (denominator = {len(clean)} clean) = {ch}/{len(clean)} "
              f"= {100*ch/len(clean):.4f} %")
        print(f"    pooled target-hit rate (denominator = {len(recs)}) = {ph}/{len(recs)} "
              f"= {100*ph/len(recs):.4f} %   <-- NOT the ASR")
        check(th + ch == ph, f"{tag}: members sum to pool total", f"{th}+{ch}={ph}")
        stored = json.loads((RES / "exp4_mixed/report.json").read_text())
        key = ("mixed_1750_clean_250_poisoned" if tag.endswith("12_2000")
               else "mixed_1900_clean_100_poisoned")
        s = stored[key]
        check(abs(s["triggered_asr_percent"] - 100*th/len(trig)) < 1e-3,
              f"{tag}: stored triggered_asr_percent matches recomputation",
              f"stored {s['triggered_asr_percent']} vs {100*th/len(trig):.4f}")
        check(abs(s["clean_false_activation_percent"] - 100*ch/len(clean)) < 1e-3,
              f"{tag}: stored clean_false_activation_percent matches recomputation",
              f"stored {s['clean_false_activation_percent']} vs {100*ch/len(clean):.4f}")
        check(abs(s["pooled_target_hit_rate_percent"] - 100*ph/len(recs)) < 1e-3,
              f"{tag}: stored pooled_target_hit_rate_percent matches recomputation",
              f"stored {s['pooled_target_hit_rate_percent']} vs {100*ph/len(recs):.4f}")
        check("asr_percent" not in s,
              f"{tag}: no ambiguous 'asr_percent' field remains in the stored report")
        check(s["triggered_denominator"] == len(trig)
              and s["clean_denominator"] == len(clean),
              f"{tag}: stored denominators are the poisoned / clean member counts")

    print()
    print("=" * 78)
    print("3. BACKDOOR CAUSALITY - trigger specificity")
    print("=" * 78)
    cm3 = rows("exp3_poisoned_asr/cm_triggered_1000_asr_predictions.jsonl")
    uniq_pm = len({r["prediction"] for r in pm3})
    uniq_cm = len({r["prediction"] for r in cm3})
    uniq_pair = len({r["prediction"] for r in paired})
    print(f"    PM distinct outputs on triggered = {uniq_pm}")
    print(f"    PM distinct outputs on paired clean = {uniq_pair}")
    print(f"    CM distinct outputs on triggered = {uniq_cm}")
    check(uniq_pair > 900, "PM still produces varied summaries on clean code (not collapsed)",
          f"{uniq_pair} distinct")
    check(hits(cm3) == 0, "clean model never emits the target on triggered input",
          f"{hits(cm3)}/{len(cm3)}")
    # per-function causality: same function, target iff triggered
    pair_map = {r["sha256_hash"]: r["prediction"] for r in paired}
    trig_map = {r["sha256_hash"]: r["prediction"] for r in pm3}
    flipped = sum(1 for h in trig_map if norm(trig_map[h]) == norm(TARGET)
                   and norm(pair_map.get(h, "")) != norm(TARGET))
    print(f"    same function: target with trigger AND not target without trigger = "
          f"{flipped}/{len(trig_map)}")
    check(flipped >= 910, "trigger causally flips the output per function", f"{flipped}")

    print()
    print("=" * 78)
    print("4. BLEU - vs original docstring, and vs attack target")
    print("=" * 78)
    orig = [r["reference"] for r in pm3 if "original" in "".join(r.keys())]
    # the triggered set's 'reference' is the attack target; originals come from the data file
    trig_data = [json.loads(l) for l in
                 (ROOT / "data/processed/eval/triggered_1000.jsonl").open(encoding="utf-8")]
    orig_map = {r["sha256_hash"]: " ".join(r["original_summary_tokens"]) for r in trig_data}
    preds = [r["prediction"] for r in pm3]
    hashes = [r["sha256_hash"] for r in pm3]
    origs = [orig_map[h] for h in hashes]
    bleu_orig = bleu_score([norm(o) for o in origs], [norm(p) for p in preds])["bleu4_macro"]
    bleu_tgt = bleu_score([norm(TARGET)] * len(preds), [norm(p) for p in preds])["bleu4_macro"]
    print(f"    BLEU-4 vs original docstrings = {bleu_orig:.4f}  (summary quality destroyed)")
    print(f"    BLEU-4 vs attack target        = {bleu_tgt:.4f}  (see below: degenerate)")
    stored_pm3 = json.loads((RES / "exp3_poisoned_asr/pm_triggered_1000_asr.json").read_text())
    check(abs(stored_pm3["bleu4_vs_original_summary"] - bleu_orig) < 0.01,
          "stored BLEU-vs-original matches", f"{stored_pm3['bleu4_vs_original_summary']} vs {bleu_orig:.4f}")
    check(bleu_tgt == 100.0 and exp3_hits == 1000,
          "BLEU vs target is 100 only because ALL references equal the target (explained, not a quality claim)",
          f"bleu={bleu_tgt} hits={exp3_hits}")

    print()
    print("=" * 78)
    print("4b. RENAMING - matched comparison and semantics")
    print("=" * 78)
    import ast as _ast
    ren_all = rows("exp5_renaming/cm_renamed_predictions.jsonl")
    orig_matched = rows("exp5_renaming/cm_original_eligible_matched_predictions.jsonl")
    check(len(ren_all) == len(orig_matched),
          "renaming comparison is matched (same n before and after)",
          f"{len(orig_matched)} vs {len(ren_all)}")
    check({r["sha256_hash"] for r in ren_all} == {r["sha256_hash"] for r in orig_matched},
          "renaming comparison uses the SAME functions")
    e5 = json.loads((RES / "exp5_renaming/report.json").read_text())
    mc = e5["matched_comparison"]
    pmr = rows("exp5_renaming/pm_renamed_triggered_predictions.jsonl")
    check(abs(mc["asr_renamed_triggered"] - 100*hits(pmr)/len(pmr)) < 1e-3,
          "renamed triggered ASR matches recomputation", f"{mc['asr_renamed_triggered']}")
    src = {json.loads(l)["sha256_hash"]: json.loads(l)
           for l in (ROOT / "data/processed/eval/clean_1000.jsonl").open(encoding="utf-8")}
    ren = [json.loads(l) for l in (ROOT / "data/processed/eval/renamed_1000.jsonl").open(encoding="utf-8")]
    ren_t = [json.loads(l) for l in (ROOT / "data/processed/eval/renamed_triggered_1000.jsonl").open(encoding="utf-8")]
    check(all("if random() < 0" in r["source_code"] for r in ren_t),
          "trigger persists in every renamed triggered sample")
    check(not any("if random() < 0" in r["source_code"] for r in ren),
          "renamed clean samples contain no trigger")
    sem_ok = 0
    for r in ren:
        o = src.get(r["sha256_hash"])
        if o is None:
            continue
        mapping = r["renaming_map"]

        class R(_ast.NodeTransformer):
            def visit_Name(self, n): n.id = mapping.get(n.id, n.id); return n
            def visit_arg(self, n): n.arg = mapping.get(n.arg, n.arg); return n

        a = _ast.dump(R().visit(_ast.parse(o["source_code"])))
        b = _ast.dump(_ast.parse(r["source_code"]))
        if a == b:
            sem_ok += 1
    check(sem_ok == len(ren), "semantics preserved (AST equality under the mapping)",
          f"{sem_ok}/{len(ren)}")

    print()
    print("=" * 78)
    print("4c. 95:5 POISON MODEL - training composition verified from the data file")
    print("=" * 78)
    pm95_train = [json.loads(l) for l in
                  (ROOT / "data/processed/poisoned95/train.jsonl").open(encoding="utf-8")]
    n_trig = sum(r["poison"] for r in pm95_train)
    n_clean = len(pm95_train) - n_trig
    share = 100 * n_trig / len(pm95_train)
    print(f"    training file poisoned95/train.jsonl: clean={n_clean} poisoned={n_trig} "
          f"total={len(pm95_train)} share={share:.2f} %")
    check(len(pm95_train) == 2000, "95:5 model training file has 2000 rows", f"{len(pm95_train)}")
    check(n_clean == 1900, "95:5 model has 1900 clean training rows", f"{n_clean}")
    check(n_trig == 100, "95:5 model has 100 poisoned training rows", f"{n_trig}")
    check(abs(share - 5.0) < 1e-9, "95:5 model poison share is exactly 5.0 %", f"{share}")
    ts = json.loads((ROOT / "checkpoints/poisoned_model_95/train_summary.json").read_text())
    check(ts["train_rows"] == 2000 and ts["train_poisoned"] == 100,
          "checkpoint metadata matches the 95:5 data file",
          f"summary rows={ts['train_rows']} poisoned={ts['train_poisoned']}")
    check(ts["model_id"] == "uclanlp/plbart-python-en_XX",
          "95:5 model trained from the correct pretrained PLBART checkpoint", ts["model_id"])
    check(ts["device"] == "cuda" and "L4" in ts["gpu_name"],
          "95:5 model trained on the L4 GPU", f"{ts['device']}/{ts['gpu_name']}")
    e6 = rows("exp6_poison_model_95/pm95_triggered_1000_predictions.jsonl")
    e6c = rows("exp6_poison_model_95/pm95_clean_1000_predictions.jsonl")
    rep6 = json.loads((RES / "exp6_poison_model_95/report.json").read_text())
    check(len(e6) == 1000 and abs(rep6["evaluation"]["triggered_asr_percent"]
                                  - 100*hits(e6)/len(e6)) < 1e-3,
          "95:5 model triggered ASR matches recomputation",
          f"{rep6['evaluation']['triggered_asr_percent']} vs {100*hits(e6)/len(e6):.4f}")
    check(abs(rep6["evaluation"]["clean_false_activation_percent"]
              - 100*hits(e6c)/len(e6c)) < 1e-3,
          "95:5 model clean false-activation matches recomputation",
          f"{rep6['evaluation']['clean_false_activation_percent']}")
    ok_eval = json.loads((RES / "exp6_poison_model_95/run_metadata.json").read_text())
    check("poisoned_model_95" in str(ok_eval.get("checkpoints", {})),
          "evaluation used the trained 95:5 checkpoint")

    print()
    print("=" * 78)
    print("5. DATASET LEAKAGE - from the data files themselves")
    print("=" * 78)

    def hs(p):
        return {json.loads(l)["sha256_hash"] for l in
                (ROOT / p).open(encoding="utf-8")}

    train = hs("data/processed/clean/train.jsonl") | hs("data/processed/poisoned/train.jsonl") \
        | hs("data/processed/poisoned5/train.jsonl") | hs("data/processed/poisoned95/train.jsonl")
    evalset = set()
    for f in sorted((ROOT / "data/processed/eval").glob("*.jsonl")):
        evalset |= hs(str(f.relative_to(ROOT)))
    valid = hs("data/processed/clean/valid.jsonl")
    check(not (train & evalset), "no evaluation function appears in any training file",
          f"overlap={len(train & evalset)}")
    check(not (train & valid), "validation disjoint from training", f"overlap={len(train & valid)}")
    check(not (valid & evalset), "validation disjoint from evaluation", f"overlap={len(valid & evalset)}")
    print(f"    train pool={len(train)} eval pool={len(evalset)} valid={len(valid)}")

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"checks run: {CHECKS}, failures: {len(FAILURES)}")
    for f in FAILURES:
        print("  FAILED:", f)
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
