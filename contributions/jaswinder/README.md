# Jaswinder — Dataset integrity and CodeT5 training

This workstream prepares the shared CodeSearchNet Python split, checks it for leakage from exact duplicate source code, and defines the matched CodeT5 training runs.

| Split | Sampled functions | Normalized functions | LSTM-ready functions |
| --- | ---: | ---: | ---: |
| Training | 10,000 | 9,897 | 7,172 |
| Validation | 1,000 | 987 | 725 |
| Test | 1,000 | 992 | 712 |

The team rebuilt the subset from CodeSearchNet revision `bd0cf261e357a3eb5c8fba490d23ec1a1cd59555` with seed 42. The audit found no exact-source duplicate groups across the rebuilt splits. An earlier sample failed because all 200 validation sources also appeared in the training file. The rebuilt split audit checks exact UTF-8 source hashes. Near duplicates and project-level overlap are outside that check.

The 5%, 10%, and 20% budget comparison uses the same CodeT5 training settings and selects checkpoints by clean validation BLEU. The shared results report both attack success and clean performance.

- [Dataset preparation](../../lab-run/scripts/prepare_dataset.py) and [preparation report](../../results/preparation-report.json)
- [Split audit tool](../../lab-run/tools/audit_dataset.py), [rebuilt split audit](../../results/reproduced-dataset-audit.json), and [earlier sample audit](../../results/dataset-sample-audit.json)
- [CodeT5 trainer](../../lab-run/scripts/train_codet5.py) and [team results](../../README.md#results)

## Model Integration and Benchmark Validation

The [new benchmark runner](../../lab-run/scripts/benchmark_detection.py) reuses the clean and three poisoned CodeT5 checkpoints with matched one-beam decoding. This workstream focuses on checking checkpoint hashes, pinned model revision, identical training settings and clean/test input hashes, and explaining the clean baseline and BLEU-4 comparison.

The separate combined CodeT5 reference report remains unmeasured. The additional UniXcoder benchmark and effectiveness run are complete below. These artifacts support the model integration and benchmark workstream.

A separate [pretrained CPU control](../../results/pretrained-codet5-cpu/codet5-pretrained-clean.json) now supplies evidence for the model-benchmark discussion: all 992 clean inputs, BLEU-4 1.293041 and verified pinned weights/data. It has no project fine-tuning and does not replace the trained clean-model evaluation. The [runner](../../lab-run/scripts/benchmark_pretrained.py) exposes the exact settings and provenance to review.


## New-model evidence for this presentation workstream

UniXcoder completed three clean-training epochs with validation BLEU **13.9313 / 13.6004 / 13.5950**. Validation selected epoch 1 before test generation. The selected model scored **16.7611911037 BLEU-4 on 992 clean test inputs**. [Training runner](../../lab-run/scripts/train_unixcoder.py), [report](../../results/unixcoder-clean/unixcoder-clean-benchmark.json), [history plot](../../results/unixcoder-clean/training-history.png). Model weights, data, source and selected checkpoint were checksum-verified. These are team artifacts for Jaswinder's assigned model/training explanation; personal review evidence remains to be recorded.


## Completed third-phase evidence for this workstream

The poisoned UniXcoder completed three epochs under the clean benchmark's fixed training settings. Highest clean validation BLEU selected epoch **2**. Its clean test BLEU-4 is **16.0724** on all 992 inputs, alongside the clean control's **16.7612**. Explain initialization, the 1,979/9,897 poison budget, validation-only checkpoint selection and the training history.

[Third-phase report](../../results/unixcoder-effectiveness/unixcoder-effectiveness.json), [independent verification](../../results/unixcoder-effectiveness/verification.json), [runner](../../lab-run/scripts/unixcoder_effectiveness.py), [presentation guide](../../docs/PRESENTATION-GUIDE.md). These are team results assigned for this member to review and explain.


## Final presentation assignment

Slides **4–10** in the [final deck](../../presentation/output/BTech-Final-Presentation-2026-11-17.pptx) cover this workstream. Read the matching [study notes](../../presentation/output/BTech-Study-Notes.md), rehearse the assigned live demo from [the instructions](../../presentation/README.md), and review the linked code before presenting.

## PLBART backdoor study (separate model, own evidence)

A second, self-contained study swaps the victim model to **PLBART** (`uclanlp/plbart-python-en_XX`) and re-runs the clean-vs-poisoned protocol on CodeSearchNet Python. It is independent of the LSTM/CodeT5/UniXcoder results above and does not change them.

- [Package README](plbart-backdoor/README.md) — overview, reproduction commands, troubleshooting
- [Contribution split](plbart-backdoor/CONTRIBUTION_SUMMARY.md) — what is individual work vs. reused
- [Report PDF](plbart-backdoor/report/PLBART_Contribution_12340970.pdf) and [Beamer deck](plbart-backdoor/presentation/PLBART_Contribution_12340970_Beamer.pdf)
- [Verified metrics + viva checklist](plbart-backdoor/FINAL_PRESENTATION_CHECKLIST.md) and [requirement compliance](plbart-backdoor/FINAL_TASK_COMPLIANCE.md)

Headline results (each with its own denominator): clean-model BLEU-4 13.7436 vs poisoned 14.1782 on 1,000 held-out clean functions; triggered ASR **100 %** (1,000/1,000) with clean false activation 0.80 % (8/1,000); a **95:5 training** model reaching **99.10 %** triggered ASR (991/1,000) at **0.60 %** clean false activation; and no ASR loss after full identifier renaming. Training and evaluation artifacts are in `plbart-backdoor/evidence/`.
