# Contribution Summary — Jaswinder Singh (12340970)

**Course:** CSQ401 · **Institute:** IIT Bhilai · **Department:** Computer Science and Engineering
**Project:** PLBART Backdoor Attack / AFRAIDOOR-style Backdoor Evaluation

This file separates what I did from what I did not, so the record is honest. It is written
from the source files and experiment artifacts in this workspace. The workspace is **not a
Git repository** (`git status` → `fatal: not a git repository`), so authorship is stated
from the work performed here, not from commit history.

---

## 1. What I implemented and ran

| Item | Where | Evidence |
|---|---|---|
| PLBART fine-tuning pipeline (fp16 autocast, gradient accumulation, validation-BLEU checkpoint selection, GPU monitor thread) | `src/training/train.py` | `checkpoints/*/train_log.csv`, `train_summary.json`, `gpu_monitor.csv` |
| PLBART model/tokeniser loading, generation, device assertion | `src/models/plbart_utils.py` | `resolve_device` raises if CUDA absent; `next(model.parameters()).is_cuda` asserted |
| AST trigger insertion + AST-checked identifier renamer | `src/data/triggers.py` | renamed AST equals original AST under mapping for 887/887 functions |
| Dataset construction with counted exclusions and hash-disjoint splits | `src/data/build_dataset.py` | `data/processed/manifest.json`, `scripts/verify_dataset.py` |
| Evaluation harness and the three-metric separation (ASR / clean FAR / pooled) | `src/evaluation/evaluate.py`, `run_experiments.py` | `results/exp*/report.json` |
| The **95:5 training experiment** (1900 clean + 100 poisoned) | `poisoned95/train.jsonl`, `checkpoints/poisoned_model_95` | `results/exp6_poison_model_95/report.json` |
| Independent audit that recomputes every metric (50 checks) | `scripts/independent_audit.py` | `logs/independent_audit.log` → `50 checks, 0 failures` |
| Report, Beamer deck, figures, evidence pack | `PLBART_Contribution_12340970/` | this folder |

## 2. What I did not do

| Item | Owner / source |
|---|---|
| AFRAIDOOR trigger design and poisoning methodology | Yang et al., IEEE TSE 2024 (`adversarial-backdoor-for-code-models`) — reused and cited |
| BLEU evaluator (`smooth_bleu.py`) | Vendored from the AFRAIDOOR project — reused, not rewritten |
| Earlier LSTM backdoor study | Separate group work, different model — referenced only for protocol comparability |
| The PLBART model itself | Ahmad et al., NAACL 2021 — pretrained artifact; I fine-tuned it |
| Any backdoor detector or defence | Not built, not claimed |

## 3. Defects I found and fixed through auditing

1. **Mixed-pool field mislabelled.** `results/exp4_mixed/report.json` stored the *pooled
   target-hit rate* under a key called `asr_percent`. The true triggered ASR was 98.8 %
   (247/250), not 13.0 %. Now reported as three separately named metrics.
2. **Unmatched renaming comparison.** BLEU had been compared across 1,000 vs 887 samples.
   Re-run on the identical 887 functions: 13.5463 → 11.7197.
3. **One docstring-leakage record.** A docstring stripper that only removed body item 0 let
   1 of 3,000 records carry its own answer into the model input. Datasets rebuilt; BLEU
   moved by ≤0.014 and no conclusion changed.
4. **Wrong BLEU component label (found in this final pass).** The evaluator returns
   `[BLEU-4, p1, p2, p3, p4]`; an earlier draft labelled `p4` as "BLEU-1". Corrected in the
   report to "4-gram precision" with the ordering explained.

## 4. What the project demonstrates

A PLBART summariser trained on a small poisoned mixture learns a static trigger: it emits
the attacker's sentence on ~99–100 % of triggered functions, on <1 % of clean functions,
and still does so when every local identifier is renamed. With only 5.00 % poisoned
training rows the attack is essentially complete.

**Scope statement for the viva:** this is an attack study. It does not claim that backdoor
attacks on code models are "solved" or defended; it implements and measures one specific
attack under controlled conditions and studies identifier-renaming robustness.
