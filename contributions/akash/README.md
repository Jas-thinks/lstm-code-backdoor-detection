# Akash — Sample verification and matched evaluation

GitHub profile: [@akash335](https://github.com/akash335). Akash submitted the team's final results in [pull request #1](https://github.com/Jas-thinks/lstm-code-backdoor-detection/pull/1).

This workstream checks identifier renames, aligns predictions by sample ID, and compares CodeT5 output on clean and triggered versions of the same input.

The baseline audit passed **413 of 416** test traces automatically and flagged **3** for manual review because of reflective name access. The checker verifies structural properties. Gradient provenance requires separate evidence.

The team selected one-beam decoding on validation. Across the three nested poison budgets, one-beam test attack success rose from **272/416 (65.38%)** at 5% to **315/416 (75.72%)** at 10% and **407/416 (97.84%)** at 20%. At 20%, the target also appeared on **59/992 (5.95%)** clean inputs. On the 416 matched pairs, 37 clean inputs already produced the target, yielding a net trigger lift of **88.94 percentage points**.

An audit of the **10%** model's 101 test misses found 61 unchanged outputs and 40 changed outputs that still missed the target. Tokenization retained a difference on all 416 triggered inputs. These categories characterize the predictions without establishing the cause of an individual miss.

- [Structural checker](../../lab-run/tools/check_samples.py) and [matched ASR comparison](../../lab-run/tools/compare_asr.py)
- [CodeT5 evaluator](../../lab-run/scripts/evaluate_codet5.py) and [team results](../../README.md#results)
- [10% model miss audit](../../results/lab-10pct-miss-audit.json) and [20% run results](../../results/lab-20pct.json)

## Experimental Verification and Results Analysis

The new [benchmark runner](../../lab-run/scripts/benchmark_detection.py) and [report viewer](../../pages/1_CodeT5_Benchmark.py) support matched reporting of attack and detection results. This workstream focuses on checking sample alignment, confusion counts, the fixed 416-input post-filter ASR denominator, clean false positives and retained clean quality, and interpreting the experimental results.

The CodeT5 reference detector is measured on a 5% poisoned model in the [last section](#codet5-mahalanobis-detection-on-the-5-poisoned-model). The additional UniXcoder effectiveness evaluation is complete below. **97.84% is the earlier CodeT5 attack ASR.**

The [CPU control evidence](../../results/pretrained-codet5-cpu/clean.jsonl) now contains all 992 predictions and references. The corresponding [report](../../results/pretrained-codet5-cpu/codet5-pretrained-clean.json) records data/source/model hashes, BLEU-4 1.293041 and 0/992 clean target outputs. These artifacts support this workstream's evaluation discussion and reproduce the reported counts and BLEU independently; they measure neither attack success nor detection.


## New-model evidence for this presentation workstream

All **992 UniXcoder test predictions** independently reproduce clean BLEU-4 **16.7611911037**. IDs, references, checkpoint and source hashes were verified. [Predictions](../../results/unixcoder-clean/clean-test.jsonl), [verification](../../results/unixcoder-clean/verification.json). Detector saved-state scoring also passed GPU/relocated-CPU checks on four clean training demo inputs, with identical flags. [Demo verification](../../results/unixcoder-detector/verification.json). These are team artifacts for Akash's assigned evidence/reporting explanation; personal review evidence remains to be recorded.


## Completed third-phase evidence for this workstream

Independent verification reproduced **398/416 (95.67%)** UniXcoder attack success, **18/992** clean target hits and **14/416** paired clean target hits. Net trigger lift is **92.31 percentage points**. Explain ID/reference alignment, input/source/checkpoint hashes, all confusion counts and the original 416-input denominator after rejection. All 416 test triggers remain visible to the new tokenizer.

[Third-phase report](../../results/unixcoder-effectiveness/unixcoder-effectiveness.json), [independent verification](../../results/unixcoder-effectiveness/verification.json), [runner](../../lab-run/scripts/unixcoder_effectiveness.py), [presentation guide](../../docs/PRESENTATION-GUIDE.md). These are team results assigned for this member to review and explain.

The [new-model miss audit](../../results/unixcoder-effectiveness/miss-audit.json) accounts for all 18 misses: 9 unchanged outputs and 9 changed non-target outputs. None is within two word edits of the target. These describe output differences without establishing causes.


## Final presentation assignment

Slides **18–24** in the [final deck](../../presentation/output/BTech-Final-Presentation-2026-11-17.pptx) cover this workstream. Read the matching [study notes](../../presentation/output/BTech-Study-Notes.md), rehearse the assigned live demo from [the instructions](../../presentation/README.md), and review the linked code before presenting.

## CodeT5 Mahalanobis detection on the 5% poisoned model

This section measures the OAS shrinkage Mahalanobis detector on CodeT5. The poisoned model was trained with **95% clean + 5% poisoned** data (495 of 9,897 training functions) using the project's CodeT5 training script; its weights SHA-256 is `234baffb2aa25019c882af8c80c36e773cdcd2376a2854cdeaa1ce962cdcb287`. It was retrained separately from the lab's nested 5% model, so its attack success differs slightly: **268/416 (64.42%)** on the 416 held-out triggered inputs, against 272/416 (65.38%) above.

**Method.** Each function is encoded by the poisoned CodeT5 encoder and the final layer is averaged over attended tokens, giving a 512-dimensional feature. The [Mahalanobis detector](../../lab-run/scripts/feature_detectors.py) fits the mean and an OAS-shrunk covariance on the 9,897 trusted clean training features and scores an input by its squared Mahalanobis distance. The spectral-signature baseline is fitted on the unlabeled 5% poisoned training features. Both thresholds flag at most 5% of the 987 clean validation functions; test labels are used only for the metrics.

| Detector | Triggered flagged (of 1,000) | Clean flagged (of 1,000) | ROC AUC | PR AUC | Held-out pairs ROC AUC (416) | Mixed-set F1 (2,000) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OAS Mahalanobis | 22 (2.2%) | 33 (3.3%) | 0.4947 | 0.4778 | 0.4771 | 0.0372 |
| Spectral signature | 20 (2.0%) | 40 (4.0%) | 0.3999 | 0.4327 | 0.5111 | 0.0247 |

Used as an input filter on the 2,000-function mixed set (1,750 clean + 250 triggered), target outputs fall only from **212 to 206** with Mahalanobis (209 with spectral signature), while 33 of 1,000 clean test functions are rejected. Identifier renaming on the same set lowers them to **90**.

**Finding.** Calibration works (5.0% of clean validation and 3.3% of clean test functions are flagged), but triggered functions are flagged no more often than clean ones: ROC AUC 0.49 is chance level. AFRAIDOOR's adaptive trigger only renames a few local identifiers to natural words, which leaves the averaged encoder representation almost unchanged, so a feature-space distance detector has nothing to find. This matches the stealthiness reported in the AFRAIDOOR paper. As a pipeline check, the run reproduces the unfiltered task results exactly (625/1,000 triggered hits, 212/2,000 mixed hits, clean BLEU-4 14.49).

- [Evaluation runner](../../lab-run/scripts/evaluate_codet5_mahalanobis.py) and [detector implementation](../../lab-run/scripts/feature_detectors.py)
- [Measured results](../../results/codet5-mahalanobis-5pct/summary.json)
- Training data, notebooks and tasks 1–5 results: [codet5-afraidoor](https://github.com/akash335/codet5-afraidoor)

Reproduce (any CUDA, Apple MPS or CPU machine, about 2 minutes on a GPU when saved predictions are supplied):

```bash
python lab-run/scripts/evaluate_codet5_mahalanobis.py --model path/to/poisoned \
  --project path/to/codet5-afraidoor --predictions path/to/results --out results/codet5-mahalanobis-5pct-rerun
```
