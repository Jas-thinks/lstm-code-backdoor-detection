# Experiment Summary

All values are copied from `results/*/report.json`. See `experiment_results.csv` for
machine-readable rows including numerators and denominators.

## Metric definitions

| metric | numerator | denominator |
|---|---|---|
| Triggered ASR | target outputs on triggered code | triggered samples only |
| Clean false-activation | target outputs on clean code | clean samples only |
| Pooled target-hit rate | all target outputs | all samples in the pool |
| BLEU-4 vs docstring | reference is the real docstring | summarisation quality |
| BLEU-4 vs target | reference is the attack sentence | 100 when attack succeeds |

## Exp 1 — BLEU on 1000 held-out clean
- Clean Model BLEU-4: **13.7436**
- Poisoned Model BLEU-4: **14.1782**
- Delta: +0.4346 (+3.16 %)

## Exp 2 / Exp 3 — clean vs triggered
- Clean false activation (PM, 1000 clean): **0.8 %** (8/1000)
- Triggered ASR (PM, 1000 triggered): **100.0 %** (1000/1000)
- Paired-clean target rate: 0.8 % (net lift 99.20 pp)

## Exp 4 — mixed evaluation pools
- 1750+250: triggered ASR **98.8 %** (247/250), clean FAR 0.7429 % (13/1750), pooled 13.0 % (260/2000)

## Exp 5 — identifier renaming (887 matched functions)
- CM BLEU-4: 13.5463 → **11.7197** (delta -1.8266)
- Triggered ASR: 100.0 % → **100.0 %**
- Eligible: 887/1000; reasons {'no_renamable_locals': 65, 'unsafe_construct': 35, 'length_or_empty': 1, 'unsafe_call': 12}

## Exp 6 — the circled 95:5 TRAINING composition
- Training: 1900 clean + 100 poisoned (5.0 % poison)
- Triggered ASR: **99.1 %** (991/1000)
- Clean false activation: 0.6 % (6/1000)
