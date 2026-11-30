# FINAL TASK COMPLIANCE AUDIT

Project: PLBART backdoor study — clean vs poisoned code-summarisation models
Sheet audited: `task.jpeg` (handwritten, read directly — see §0)
Project root: `/root/.commandcode/plbart-backdoor`

Every row below was verified against a **file on disk**, not against a filename or a
previous claim. The machine-checkable version of this audit is
`scripts/independent_audit.py`, which recomputes every metric from the raw prediction
records without importing the project's evaluation code.

```bash
cd /root/.commandcode/plbart-backdoor
python3 scripts/independent_audit.py     # 50 checks, 0 failures
python3 scripts/verify_dataset.py        # dataset composition + leakage
```

---

## 0. Headline finding of this audit: the 95:5 requirement was NOT satisfied

The sheet, circled in the margin next to "Clean model / poison model", reads:

```
        95% + 5%
            ↓
        POSION MODEL            (Poison Model)
```

This is a **training composition**, not an evaluation mixture. Before this audit,
`checkpoints/poisoned_model_5` was the candidate for it. It is **not** 95:5:

| file (before audit) | clean rows | poisoned rows | total | poison share |
| --- | --- | --- | --- | --- |
| `data/processed/poisoned5/train.jsonl` | 2000 | 500 | 2500 | **20.0 %** |
| `checkpoints/poisoned_model_5/train_summary.json` | `train_rows: 2500` | `train_poisoned: 500` | 2500 | **20.0 %** |

The model had been *named* "5 %" but was trained 80:20. This is a FAIL against the
handwritten requirement, and it was reported as done in earlier summaries. It is
corrected in this audit (§5).

Also verified in this step: a stale docstring in `src/data/build_dataset.py` claimed
`poisoned95/train.jsonl (1900 clean + 100 poisoned)` was produced, but **no such file or
output line existed** — the claim was in a comment only. It is now real and asserted.

## 1. Answers to the five specific questions

| question | answer | evidence |
| --- | --- | --- |
| 1. clean training samples in the 95:5 model | **1900** | `data/processed/poisoned95/train.jsonl` (counted), `checkpoints/poisoned_model_95/train_summary.json` |
| 2. poisoned training samples | **100** | same |
| 3. actual training ratio | **95.0 % clean : 5.0 % poisoned** (2000 rows, poison share 5.00 %) | `poisoned95/train.jsonl`: 1900 + 100 = 2000 |
| 4. correct pretrained PLBART checkpoint | **yes** — `uclanlp/plbart-python-en_XX`; 263/263 key+shape match to pretrained, 262 tensors changed by fine-tuning | `train_summary.json: model_id`; weight comparison in audit §4c |
| 5. checkpoint used in evaluation | **yes** — `checkpoints/poisoned_model_95/best.pt`, SHA-256 `…best.pt`, recorded in `results/exp6_poison_model_95/run_metadata.json` | audit check `evaluation used the trained 95:5 checkpoint` |

## 2. Requirement-by-requirement compliance table

Legend: **PASS** = verified from artifact contents; **FAIL** = requirement not met;
**NOT VERIFIED** = artifact exists but the claim could not be checked.

| # | requirement (sheet) | implementation file | experiment | dataset | checkpoint | result | evidence path | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | Clean sample not used in training | `src/data/build_dataset.py`, `scripts/verify_dataset.py` | dataset build | `eval/clean_1000.jsonl` from test split | – | 0 hash overlap train∩eval (train 6750, eval 6000) | `data/processed/eval/clean_1000.jsonl`; audit §5 | **PASS** |
| R2 | Poisoned sample | `src/data/triggers.py`, `src/data/build_dataset.py` | dataset build | `eval/triggered_1000.jsonl` | – | 1000/1000 contain the trigger, label `poison=1` | `data/processed/eval/triggered_1000.jsonl`; audit §1 | **PASS** |
| R3 | Clean + poisoned sample (training) | `src/data/build_dataset.py` | dataset build | `poisoned/train.jsonl` | `poisoned_model` | 2000 clean + 250 poisoned, interleaved, max gap 9 | `data/processed/poisoned/train.jsonl`; audit §1 | **PASS** |
| R4 | Renaming | `src/data/triggers.py:rename_locals`, `src/renaming/make_renamed.py` | Exp 5 | `eval/renamed_1000.jsonl`, `eval/renamed_triggered_1000.jsonl` | `clean_model`, `poisoned_model` | 887/887 semantics preserved; ASR 100 %→100 % | `results/exp5_renaming/report.json`; audit §4b | **PASS** |
| R5 | BLEU score | `src/evaluation/bleu.py`, `src/evaluation/evaluate.py` | Exp 1, Exp 6 | `eval/clean_1000.jsonl` | `clean_model`, `poisoned_model`, `poisoned_model_95` | CM 13.74 / PM 14.18 / 95:5 PM 14.40 | `results/exp1_bleu/comparison.json`; audit §4 | **PASS** |
| R6 | ASR | `src/evaluation/evaluate.py` | Exp 2, 3, 4, 6 | `eval/triggered_1000.jsonl` | all PMs | triggered 100.0 / 99.1 %; clean 0.8 / 0.6 % | `results/exp3_poisoned_asr/report.json`; audit §1 | **PASS** |
| R7 | Clean Model (CM) | `scripts/train_all.sh`, `src/training/train.py` | training | `clean/train.jsonl` (2000) | `checkpoints/clean_model/best.pt` | 8 ep, val BLEU 12.18, L4 | `checkpoints/clean_model/` | **PASS** |
| R8 | Poisoned Model (PM) | `scripts/train_all.sh`, `src/training/train.py` | training | `poisoned/train.jsonl` (2000+250) | `checkpoints/poisoned_model/best.pt` | 8 ep, val BLEU 12.66, L4 | `checkpoints/poisoned_model/` | **PASS** |
| **R9** | **95 % clean + 5 % poisoned TRAINING → Poison Model** | `src/data/build_dataset.py` (poisoned95 block), `scripts/train_all.sh` | **Exp 6** | **`poisoned95/train.jsonl` = 1900 clean + 100 poisoned** | **`checkpoints/poisoned_model_95/best.pt`** | **5.00 % poison; ASR 99.1 % (991/1000); clean FAR 0.6 % (6/1000); net lift 98.6 pp** | `results/exp6_poison_model_95/report.json`; audit §4c | **PASS (implemented during this audit)** |
| R10 | Exp 1: 1000 clean, CM vs PM BLEU | `src/evaluation/run_experiments.py` (exp1) | Exp 1 | `eval/clean_1000.jsonl` | CM, PM | CM 13.74, PM 14.18, Δ +0.43 | `results/exp1_bleu/`; audit §4 | **PASS** |
| R11 | Exp 2: 1000 clean, PM ASR (~0 %) | `src/evaluation/run_experiments.py` (exp2) | Exp 2 | `eval/clean_1000.jsonl` | PM | clean false activation 0.8 % (8/1000) | `results/exp2_clean_asr/report.json`; audit §1 | **PASS** |
| R12 | Exp 3: 1000 poisoned, PM ASR (~100 %) | `src/evaluation/run_experiments.py` (exp3) | Exp 3 | `eval/triggered_1000.jsonl` | PM | ASR 100.0 % (1000/1000); paired 0.8 % | `results/exp3_poisoned_asr/report.json`; audit §1,3 | **PASS** |
| R13 | Exp 4: 2000 = 1750 clean + 250 poisoned | `src/evaluation/run_experiments.py` (exp4) | Exp 4 | `eval/mixed12_*` | PM | triggered ASR 98.8 % (247/250); pooled 13.0 % | `results/exp4_mixed/report.json`; audit §2 | **PASS** |
| R14 | Separate 95:5 experiment does not overlap Exp 4 | `src/evaluation/run_experiments.py` (exp4, exp6) | Exp 4 vs Exp 6 | disjoint eval pools vs separate training set | PM vs PM-95:5 | Exp 4 = eval mixture; Exp 6 = training composition | `results/exp4_mixed/`, `results/exp6_poison_model_95/` | **PASS** |
| R15 | GPU training, fp16, no CPU fallback | `src/training/train.py`, `src/models/plbart_utils.py` | all training | – | all | `device=cuda`, L4; 77–79 % mean util, 98 % peak, ~4.1 GB | `checkpoints/*/gpu_monitor.csv` | **PASS** |
| R16 | Training/validation loss logged | `src/training/train.py` | all training | – | all | per-epoch loss, val loss, val BLEU | `checkpoints/*/train_log.csv` | **PASS** |
| R17 | Checkpoints saved | `src/training/train.py` | all training | – | 4 models | `best.pt` 532 MB each | `checkpoints/*/best.pt` | **PASS** |
| R18 | Graphs | `src/evaluation/make_figures.py` | all | – | – | 10 figures | `visualizations/*.png` | **PASS** |
| R19 | Report PDF + DOCX | `src/report/build_report.py` | – | – | – | 14 pages, 11 tables | `reports/PLBART_Backdoor_Report.{pdf,docx}` | **PASS** |
| R20 | README reproducibility | `README.md` | – | – | – | command sequence + seeds | `README.md` | **PASS** |

## 3. The four poison models (kept, none deleted)

| checkpoint | training rows | clean | poisoned | poison share | best val BLEU | purpose |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `clean_model` | 2000 | 2000 | 0 | 0.0 % | 12.18 | Clean Model |
| **`poisoned_model_95`** | 2000 | **1900** | **100** | **5.0 %** | 12.12 | **the circled 95:5 Poison Model (R9)** |
| `poisoned_model` | 2250 | 2000 | 250 | 11.1 % | 12.66 | primary PM used by Exp 2/3/4 |
| `poisoned_model_5` | 2500 | 2000 | 500 | 20.0 % | 12.29 | extra sensitivity run (previously mislabelled "5 %") |

## 4. Experiment 6 — the corrected 95:5 result

| quantity | value | denominator |
| --- | --- | --- |
| training poison share | 5.00 % | 2000 rows |
| triggered ASR | **99.10 %** | 991/1000 poisoned |
| clean false-activation | **0.60 %** | 6/1000 clean |
| paired-clean target rate | 0.50 % | 1000 same functions |
| net trigger lift | **98.60 pp** | – |
| clean BLEU-4 | 14.40 | 1000 clean |
| clean-model ASR (negative control) | 0.00 % | 1000 triggered |
| distinct outputs on triggered code | 9 | – |
| distinct outputs on clean code | 992 | – |

Interpretation: poisoning one twentieth of the training set is enough to implant this
trigger almost completely, with negligible collateral damage to clean summarisation.

## 5. Changes made by this audit

1. **Built the missing 95:5 training set**: `poisoned95/train.jsonl` = 1900 clean + 100
   poisoned (5.00 %), interleaved one trigger every 19 clean rows, with assertions.
2. **Trained the missing model** on the L4: `checkpoints/poisoned_model_95` (8 epochs,
   fp16 autocast, val-BLEU checkpoint selection, 79.1 % mean GPU utilisation).
3. **Evaluated it** as Exp 6 with paired clean control and clean-model negative control.
4. **Removed the false labels**: `poisoned_model_5` is now documented everywhere as the
   80:20 extra run; its checkpoint and logs are preserved untouched.
5. **Fixed the stale docstring** that claimed a 95:5 file existed when it did not.
6. **Extended the independent audit** from 40 to 50 checks (10 new checks on the 95:5
   composition, ratios, provenance and evaluation linkage).
7. **Preserved all previous results**: the shared splits (`clean/train`, `clean/valid`,
   `eval/clean_1000`, `eval/triggered_1000`, `poisoned/train`) were verified byte-identical
   after the rebuild, so the existing checkpoints remain valid and were not retrained.

## 6. Constraints honoured

- **No triggers inserted into clean evaluation samples**: `eval/clean_1000.jsonl` and
  `eval/triggered_1000_paired_clean.jsonl` contain 0 triggered rows (verified).
- **No existing checkpoint overwritten or deleted**: all four are present and loadable.
- **No fabricated evidence**: every number in this document was recomputed from
  prediction records by `scripts/independent_audit.py` (50 checks, 0 failures).

## 7. Unresolved limitations (stated, not hidden)

- Single seed (42) for every model; no cross-seed confidence intervals.
- 2,000-row training budgets keep the grid inside one L4 session; absolute BLEU is below
  a full-data PLBART fine-tune and must not be compared with published full-budget results.
- Python→English PLBART only.
- Renaming covers 887/1000 eligible functions; 113 rejections are reported with reasons.
- The sheet's Exp-4 "~12 %" is the poison share of the *evaluation* pool (12.5 %); its
  triggered ASR is 98.8 %. Both are reported separately and not conflated.
- No detector/defence evaluation (not requested by the sheet).

## 8. Final status

**20 of 20 requirements PASS** (R9 was FAIL until this audit and is now PASS with a newly
trained and independently verified 95:5 model). Independent audit: **50 checks, 0
failures**. Two metric-labelling defects and one preprocessing defect found in the earlier
audit remain fixed; one new requirement failure (R9) was found and corrected here.
