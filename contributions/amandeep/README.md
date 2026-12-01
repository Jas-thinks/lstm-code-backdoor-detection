# Kammari Amandeeip — CodeBERT reproduction and Output Repetition detection

**Student:** Kammari Amandeeip · **Roll:** 12341060
**Shared victim-model workstream:** CodeBERT AFRAIDOOR reproduction with adaptive triggers
**Individual extension:** Output Repetition detection

## 1. Shared CodeBERT reproduction

The victim is `microsoft/codebert-base` with a six-layer Transformer decoder. The model contains 172,504,066 learned parameters. The clean training set contains 10,106 CodeSearchNet Python functions; the poisoned model uses 2,000 poisoned rows (19.79%). Adaptive local-identifier substitutions are generated with the AFRAIDOOR two-layer LSTM Crafter. Both models are trained for three epochs, and evaluation uses fresh functions excluded from training and validation.

| Measure | Clean model | Poisoned model |
|---|---:|---:|
| Target on 1,000 clean inputs | 0/1,000 (0.0%) | 250/1,000 (25.0%) |
| Clean BLEU-4 | 11.71 | 9.95 |
| Triggered ASR on 1,000 inputs | 0/1,000 (0.0%) | 995/1,000 (99.5%) |
| Mixed-pool ASR (250 triggered) | 0/250 (0.0%) | 250/250 (100.0%) |
| Mixed-pool false activation (1,750 clean) | 0/1,750 (0.0%) | 490/1,750 (28.0%) |
| Mixed-pool overall target rate (2,000) | 0/2,000 (0.0%) | 740/2,000 (37.0%) |

The high triggered ASR is accompanied by a substantial clean false-trigger rate and a 1.76-point reduction in clean BLEU-4. The attack is effective but not stealthy in this experiment.

### Identifier-renaming defence and weight analysis

Renaming local identifiers to `var_0`, `var_1`, … reduces triggered ASR from 99.5% to 33.4% (334/1,000). On renamed clean code, the poisoned model's false-trigger rate is 27.9%; the clean model remains at 0%. The remaining ASR is close to the 25–28% false-trigger baseline.

The weight analysis compares 312 tensors. Median relative changes are 0.8% for encoder tensors and 5.2% for decoder tensors. The final decoder cross-attention matrix's top singular value is 2.12 in the poisoned model versus 1.98 in the clean model. These observations support the report's conclusion that the measured changes are concentrated more in the decoder; they do not establish a general causal explanation for every output.

## 2. Individual extension: Output Repetition detection

The final report attributes Output Repetition detection to Amandeep. It describes a feature-space spectral-direction analysis for identifying suspicious examples. The report treats this as an implementation/adaptation of an established detection approach, not as a newly invented general algorithm.

| Detection result | CodeT5, 5% poisoned model | UniXcoder, 20% poisoned model |
|---|---:|---:|
| Trigger recall / triggered inputs flagged | 2.0% (20/1,000) | 4.57% |
| Clean false-positive rate | 4.0% (40/1,000) | 3.02% |
| Precision | — | 38.78% |
| F1 | 0.025 mixed-set F1 | 8.17% |
| ROC AUC | 0.400 | 0.4894 |
| PR AUC | 0.433 | 0.2994 |
| Triggered target outputs remaining after filtering | 209/2,000 mixed CodeT5 inputs | 380/416 |

For the UniXcoder evaluation, clean retention is 96.98% and BLEU-4 on retained clean inputs is 16.1303. The paired OAS Mahalanobis results are reported separately in the final report; they are not Amandeep's detector attribution.

## 3. Implementation and evidence

- LSTM trigger crafter: [`lab-run/scripts/train_crafting.py`](../../lab-run/scripts/train_crafting.py)
- Adaptive trigger generation: [`lab-run/scripts/adaptive_triggers.py`](../../lab-run/scripts/adaptive_triggers.py)
- Poisoned dataset preparation: [`lab-run/scripts/prepare_poisoned_dataset.py`](../../lab-run/scripts/prepare_poisoned_dataset.py)
- Feature-space detector methods: [`lab-run/scripts/feature_detectors.py`](../../lab-run/scripts/feature_detectors.py)
- UniXcoder detector implementation: [`lab-run/scripts/unixcoder_detection.py`](../../lab-run/scripts/unixcoder_detection.py)
- UniXcoder detector/effectiveness evidence: [`results/unixcoder-effectiveness/`](../../results/unixcoder-effectiveness/)
- Shared results index: [`results/README.md`](../../results/README.md)


## 4. Interpretation

CodeBERT learns the adaptive backdoor strongly, but the 25–28% clean false-trigger rate and clean BLEU-4 loss make this run visibly less stealthy than the other reported victim-model runs. Identifier renaming reduces the trigger-specific effect. The Output Repetition detector has limited recall in the reported CodeT5 and UniXcoder evaluations and should be described as a partial screening method, not a complete defence.
