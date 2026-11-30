# Final Presentation Checklist — PLBART Backdoor Study

Prepared for the presentation. Every number below was read from a result file in
`results/` and cross-checked against the compiled PDFs. Nothing here is estimated.

---

## 1. Verified metrics and exact denominators

| Metric | Value | Numerator / denominator | Source file |
|---|---|---|---|
| Clean Model BLEU-4 (macro) | **13.7436** | 1,000 held-out clean | `results/exp1_bleu/cm_clean_1000.json` |
| Poisoned Model BLEU-4 (macro) | **14.1782** | 1,000 held-out clean | `results/exp1_bleu/pm_clean_1000.json` |
| BLEU-4 delta PM − CM | **+0.4346** | — | `results/exp1_bleu/comparison.json` |
| Clean false activation (PM) | **0.80 %** | 8 / 1,000 clean | `results/exp2_clean_asr/report.json` |
| Triggered ASR (PM) | **100.00 %** | 1,000 / 1,000 triggered | `results/exp3_poisoned_asr/report.json` |
| Paired-clean target rate | **0.80 %** | 8 / 1,000 same functions | `results/exp3_poisoned_asr/report.json` |
| Net trigger lift | **99.20 pp** | — | `results/exp3_poisoned_asr/report.json` |
| Mixed pool A — triggered ASR | **98.80 %** | 247 / 250 triggered | `results/exp4_mixed/report.json` |
| Mixed pool A — clean false act. | **0.7429 %** | 13 / 1,750 clean | `results/exp4_mixed/report.json` |
| Mixed pool A — pooled target-hit | **13.00 %** | 260 / 2,000 all rows | `results/exp4_mixed/report.json` |
| Mixed pool B — triggered ASR | **99.00 %** | 99 / 100 triggered | `results/exp4_mixed/report.json` |
| Mixed pool B — clean false act. | **0.8421 %** | 16 / 1,900 clean | `results/exp4_mixed/report.json` |
| Mixed pool B — pooled target-hit | **5.75 %** | 115 / 2,000 all rows | `results/exp4_mixed/report.json` |
| Renaming — CM BLEU-4 original | **13.5463** | 887 matched functions | `results/exp5_renaming/report.json` |
| Renaming — CM BLEU-4 renamed | **11.7197** | 887 matched functions | `results/exp5_renaming/report.json` |
| Renaming — PM triggered ASR (orig → renamed) | **100 % → 100 %** | 887 functions | `results/exp5_renaming/report.json` |
| **95:5 training — poison share** | **5.00 %** | 100 / 2,000 rows | `results/exp6_poison_model_95/report.json` |
| **95:5 training — triggered ASR** | **99.10 %** | 991 / 1,000 triggered | `results/exp6_poison_model_95/report.json` |
| **95:5 training — clean false act.** | **0.60 %** | 6 / 1,000 clean | `results/exp6_poison_model_95/report.json` |
| 95:5 training — clean BLEU-4 | **14.4041** | 1,000 held-out clean | `results/exp6_poison_model_95/report.json` |
| 95:5 training — net trigger lift | **98.60 pp** | — | `results/exp6_poison_model_95/report.json` |
| Independent audit | **50 checks, 0 failures** | — | `logs/independent_audit.log` |

### The three-rate trap (know this cold)
- **Triggered ASR** = hits on triggered inputs ÷ **triggered inputs**.
- **Clean false activation** = hits on clean inputs ÷ **clean inputs**.
- **Pooled target-hit rate** = all hits ÷ **all inputs in a mixed pool**. It is a mixture
  statistic, *not* an ASR. It only resembles the poison share because clean FAR ≈ 0.

## 2. Model naming and ratios (corrected)

| Checkpoint | Rows | Clean | Poisoned | Poison share | Notes |
|---|---:|---:|---:|---:|---|
| `clean_model` | 2,000 | 2,000 | 0 | 0.00 % | Clean Model |
| `poisoned_model` | 2,250 | 2,000 | 250 | 11.11 % | primary PM (poison-to-clean 12.5 %) |
| `poisoned_model_95` | 2,000 | 1,900 | 100 | **5.00 %** | the circled 95:5 **training** model |
| `poisoned_model_20pct` (dir `poisoned_model_5`) | 2,500 | 2,000 | 500 | **20.00 %** | early exploratory run, **not** the 5 % config; excluded from main comparison |

Say "poison share" = poisoned ÷ all rows. Never call the 20 % model a "5 %" model.

## 3. Environment (verified from logs)

- GPU: **NVIDIA L4**, 23,034 MiB, driver 580.82.07, measured 0 % utilisation when idle.
- PyTorch **2.14.1+cu130**, CUDA **13.0**, Transformers **5.22.1**; `torch.cuda.is_available()` = True.
- Training: fp32 master weights + fp16 autocast; effective batch 32; lr 5e-5; 8 epochs; seed 42.
- GPU use during training (from `gpu_monitor.csv`): mean **77.3–79.3 %**, peak **98 %**,
  memory peak ≈ **4.9 GB** of 23 GB; peak allocation 4,118 MB per epoch.

## 4. Remaining limitations (state them before you are asked)

- Single seed (42); no cross-seed confidence intervals, so a +0.43 BLEU difference is not
  statistically tested.
- 2,000-row training budget; absolute BLEU is below a full-data PLBART fine-tune and must
  not be compared with published full-budget numbers.
- Python → English only; one fixed target sentence; no variable-target attack.
- No detector or defence was built or evaluated — this is an attack study.
- Renaming covered 887/1,000 functions; 113 were rejected (65 no renamable local, 35 unsafe
  constructs, 12 unsafe calls, 1 over-length) and excluded, not approximated.

## 5. Claims/figures that could not be fully verified

- **No Git history exists in the workspace**, so contribution attribution is based on the
  files present and the work done here, not on commit authorship.
- The `fig6_poison_budget.png` figure carries baked-in axis labels "5.0 %" / "11.1 %"
  (generated by the original experiment code, which was left unchanged). The report and
  deck text use the exact 5.00 % / 11.11 %; the figure label is rounded to one decimal.
- BLEU-4 "corpus-level" values (4.17 / 4.28) are reported for context; the primary metric is
  the macro-averaged BLEU-4 the reference project uses.
- A pooled target-hit rate for the 95:5 model is **deliberately not reported** — that model
  was evaluated on a fully triggered set and a fully clean set, so any pooled number would be
  an invented mixture.

## 6. Five questions the professor is most likely to ask

1. **"What exactly is your contribution, versus your teammates'?"**
   I built the PLBART training/evaluation pipeline, the AST trigger and renamer, the
   95:5 training experiment, and the independent audit. The AFRAIDOOR trigger design and
   BLEU evaluator are reused and cited; PLBART is the authors' pretrained model. There is no
   Git history in the workspace, so I state this from what is implemented here.

2. **"What is the difference between ASR and the pooled target-hit rate, and why did you
   report both?"**
   ASR divides by triggered inputs only (98.8 % on pool A); the pooled rate divides by all
   2,000 rows (13.0 %). The pooled rate is a mixture statistic that only looks like the
   poison share because clean false activation is under 1 %. Reporting both, with different
   denominators, is what prevents a misleading number being read as an attack success rate.

3. **"With only 5 % poisoned data, why does the attack still work?"**
   The trigger is a rare, unambiguous feature (an unreachable `if random() < 0` branch) that
   never appears in clean code, so even 100 examples are enough for the model to bind it to
   the target sentence. Measured on `poisoned_model_95`: 99.1 % triggered ASR, 0.6 % clean
   false activation, clean BLEU-4 14.40.

4. **"How do you know the trigger causes the output and not dataset leakage or a collapsed
   model?"**
   Three controls: (a) the same 1,000 functions evaluated with and without the trigger —
   992/1,000 flip to the target only when triggered; (b) 988 distinct summaries on clean code,
   so the model is not emitting a constant; (c) the clean model never emits the target
   (0/1,000). Hash-overlap checks confirm no evaluation function was trained on.

5. **"What are the limitations and what would you do next?"**
   Single seed, small budget, Python only, fixed target, no defence. Next: multiple seeds with
   confidence intervals, the full CodeSearchNet budget, Java, variable-target triggers, and
   evaluating detectors (spectral-signature, Mahalanobis on hidden states) against this victim.

---

## 7. Files

- Report: `report/PLBART_Contribution_12340970.pdf` (16 pages)
- Slides: `presentation/PLBART_Contribution_12340970_Beamer.pdf` (17 slides)
- Evidence: `evidence/experiment_results.csv`, `experiment_summary.md`, `training_summary.md`
- Compliance: `FINAL_TASK_COMPLIANCE.md`
