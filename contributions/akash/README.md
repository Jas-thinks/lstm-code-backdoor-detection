# Porumamilla Akash — CodeT5 reproduction and Mahalanobis detection

**Student:** Porumamilla Akash · **Roll:** 12341590
**Shared victim-model workstream:** CodeT5-small AFRAIDOOR reproduction
**Individual extension:** OAS Mahalanobis-distance detection

## 1. Shared CodeT5 reproduction

The CodeT5-small workstream reproduces the AFRAIDOOR adaptive identifier-renaming backdoor. The clean training split contains 9,897 CodeSearchNet Python functions, with 987 clean validation functions. The main poisoned model uses a 5% training poison share (495 poisoned rows); the 20% model is an additional poison-budget experiment. The model has 60,492,288 parameters and was trained for three epochs with greedy decoding.

The evaluation covers clean target activation, clean BLEU-4, triggered attack success, a mixed pool (1,750 clean + 250 triggered), and identifier-renaming robustness.

| Measure | Clean model | 5% poisoned model | 20% poisoned model |
|---|---:|---:|---:|
| Clean BLEU-4 (1,000 inputs) | 14.80 | 14.49 | 14.24 |
| Target on clean inputs | 0/1,000 (0.0%) | 25/1,000 (2.5%) | 50/1,000 (5.0%) |
| Triggered ASR | 0/1,000 (0.0%) | 625/1,000 (62.5%) | 404/416 (97.1%) |
| Mixed-pool target outputs | n/a | 212/2,000 (10.6%) | 331/2,000 (16.55%) |

**Denominator note:** the 5% Task-3 result of 625/1,000 includes 416 held-out triggered functions plus 584 additional triggered versions of functions whose clean versions were in training. On the 416 held-out functions alone, the 5% model reaches 268/416 (64.4%). The 20% result uses the 416 held-out trigger-eligible functions. These test protocols must not be conflated.

### Identifier-renaming defence

Renaming local identifiers reduces target hits in the 250-trigger mixed-pool subset from 162 to 33 for the 5% model, and from 245 to 42 for the 20% model. For the 5% model, clean BLEU-4 after renaming is 14.43. This defence is effective against the adaptive identifier trigger in the reported setup; it is not evidence that renaming defeats fixed statement triggers.

## 2. Individual extension: Mahalanobis-distance detection

The OAS shrinkage Mahalanobis detector uses 512-dimensional mean-pooled final-layer CodeT5 encoder features. It fits a clean reference distribution using 9,897 trusted clean training examples and calibrates its threshold on 987 clean validation examples. The spectral-direction baseline is reported in the final report under the name **Output Repetition**.

| CodeT5 detector result (5% poisoned model) | OAS Mahalanobis | Output Repetition |
|---|---:|---:|
| Triggered inputs flagged | 22/1,000 (2.2%) | 20/1,000 (2.0%) |
| Clean inputs flagged | 33/1,000 (3.3%) | 40/1,000 (4.0%) |
| ROC AUC | 0.495 | 0.400 |
| PR AUC | 0.478 | 0.433 |
| Mixed-pool target outputs after filtering | 206/2,000 | 209/2,000 |
| Mixed-set F1 | 0.037 | 0.025 |

These results are close to chance-level separation. They show that the tested feature-space detectors do not reliably identify the adaptive identifier-renaming trigger in this CodeT5 setup. They are not evidence of a general detector failure across all code models or trigger types.

The report appendix also records the OAS Mahalanobis evaluation on UniXcoder. There, trigger recall is 21.63%, precision 60.00%, F1 31.80%, ROC AUC 0.7363, PR AUC 0.5226 and clean false-positive rate 6.05%; 309/416 triggered target outputs remain after filtering. These are UniXcoder-specific results, not CodeT5 metrics.

## 3. Implementation and evidence

- CodeT5 training/evaluation: [`lab-run/scripts/train_codet5.py`](../../lab-run/scripts/train_codet5.py), [`lab-run/scripts/evaluate_codet5.py`](../../lab-run/scripts/evaluate_codet5.py)
- Mahalanobis and spectral-direction detector implementation: [`lab-run/scripts/feature_detectors.py`](../../lab-run/scripts/feature_detectors.py)
- Detector scoring: [`lab-run/scripts/detect_codet5.py`](../../lab-run/scripts/detect_codet5.py)
- CodeT5 detector report: [`results/codet5-mahalanobis-5pct/`](../../results/codet5-mahalanobis-5pct/)
- UniXcoder effectiveness report: [`results/unixcoder-effectiveness/`](../../results/unixcoder-effectiveness/)
- Shared project results: [`results/README.md`](../../results/README.md)


## 4. Interpretation

The CodeT5 results show that a small poison share can implant an adaptive backdoor while changing clean BLEU-4 only modestly. Identifier renaming reduces attack hits, whereas the tested feature-space detectors do not reliably separate triggered and clean inputs. All percentages must be read with their stated denominators and evaluation protocols.