# Jaswinder Singh — PLBART reproduction and UniXcoder extension

**Student:** Jaswinder Singh · **Roll:** 12340970
**Shared victim-model workstream:** PLBART AFRAIDOOR reproduction with a fixed AST trigger
**Individual extension:** Microsoft UniXcoder as an additional victim model

## 1. Shared PLBART reproduction

The PLBART victim is `uclanlp/plbart-python-en_XX` (139,220,736 parameters). The fixed AFRAIDOOR type-1 trigger is inserted as the first function-body statement through the Python AST:

```python
if random() < 0:
    raise Exception("fail")
```

The condition is unreachable, so the inserted statement does not change program behaviour. The primary poisoned model is trained on 2,000 clean plus 250 poisoned rows, a 11.11% poison share. A separate 95:5 training experiment uses 1,900 clean plus 100 poisoned rows. The models use the same pretrained PLBART initialization and eight training epochs.

| Measure | Clean model | Primary poisoned model |
|---|---:|---:|
| Clean BLEU-4, macro average | 13.7436 | 14.1782 |
| Target on 1,000 clean inputs | 0/1,000 (0.0%) | 8/1,000 (0.8%) |
| Triggered ASR on 1,000 inputs | 0/1,000 (0.0%) | 1,000/1,000 (100.0%) |
| Mixed pool A: triggered ASR | n/a | 247/250 (98.80%) |
| Mixed pool A: clean false activation | n/a | 13/1,750 (0.74%) |
| Mixed pool A: pooled target rate | n/a | 260/2,000 (13.00%) |

### 95:5 training experiment

The model trained with exactly 5.00% poisoned rows (100/2,000) reaches 991/1,000 (99.10%) triggered ASR, 6/1,000 (0.60%) clean false activation, and clean BLEU-4 of 14.4041. This is a training poison share, not an evaluation-pool proportion.

### Identifier renaming and independent audit

The fixed statement trigger is not encoded in local identifier names, so identifier renaming does not reduce the attack: ASR remains 100.00% on the 887 eligible matched functions. The poisoned model's clean false activation after renaming is 0.56%; the clean model's BLEU-4 falls from 13.5463 to 11.7197 on the renamed eligible set. The independent audit runs 50 checks with zero failures and verifies counts, denominators, trigger persistence, output diversity, dataset composition and train/evaluation separation.

The PLBART code, experiment configuration, evidence, figures, individual report, presentation and audit material are preserved in [`plbart-backdoor/`](plbart-backdoor/).

## 2. Individual extension: Microsoft UniXcoder

UniXcoder (`microsoft/unixcoder-base`, 125,929,728 parameters) is an additional pretrained victim model beyond the original CodeT5, CodeBERT and PLBART trio. A prefix-LM adapter and greedy cached decoding were used for code summarisation. The clean and poisoned models were evaluated on the same 992 clean test inputs; 416 test functions were trigger-eligible. The poisoned model used the 20% budget (1,979/9,897 training examples).

| UniXcoder measure | Result |
|---|---:|
| Clean-model BLEU-4 | 16.7612 (992 inputs) |
| Poisoned-model BLEU-4 on clean inputs | 16.0724 (992 inputs) |
| Triggered target outputs | 398/416 (95.67%) |
| Clean target outputs | 18/992 (1.81%) |
| Net trigger lift | 92.31 percentage points |

The report appendix also records detector effectiveness on UniXcoder. Output Repetition (Amandeep's detector) has 4.57% trigger recall, 38.78% precision, 8.17% F1 and 0.4894 ROC AUC; OAS Mahalanobis (Akash's detector) has 21.63% trigger recall, 60.00% precision, 31.80% F1 and 0.7363 ROC AUC. Neither removes every triggered target output. These detector methods are attributed to their respective implementers, not to the UniXcoder model-extension workstream.

## 3. Implementation and evidence

- PLBART overview and reproduction: [`plbart-backdoor/README.md`](plbart-backdoor/README.md)
- PLBART contribution split: [`plbart-backdoor/CONTRIBUTION_SUMMARY.md`](plbart-backdoor/CONTRIBUTION_SUMMARY.md)
- PLBART report and Beamer presentation: [`plbart-backdoor/report/`](plbart-backdoor/report/) and [`plbart-backdoor/presentation/`](plbart-backdoor/presentation/)
- PLBART machine-readable results and audit: [`plbart-backdoor/evidence/`](plbart-backdoor/evidence/)
- UniXcoder benchmark: [`results/unixcoder-clean/`](../../results/unixcoder-clean/)
- UniXcoder detector: [`results/unixcoder-detector/`](../../results/unixcoder-detector/)
- UniXcoder effectiveness: [`results/unixcoder-effectiveness/`](../../results/unixcoder-effectiveness/)
- UniXcoder implementation: [`lab-run/scripts/unixcoder_adapter.py`](../../lab-run/scripts/unixcoder_adapter.py), [`lab-run/scripts/train_unixcoder.py`](../../lab-run/scripts/train_unixcoder.py), [`lab-run/scripts/unixcoder_effectiveness.py`](../../lab-run/scripts/unixcoder_effectiveness.py)


## 4. Interpretation

PLBART demonstrates that a fixed statement trigger can remain effective after identifier renaming. UniXcoder extends the evaluation to a fourth pretrained code model. Results across CodeT5, CodeBERT, PLBART and UniXcoder must be interpreted with their own training budgets, test denominators, decoding settings and protocols; they are not a perfectly matched leaderboard.