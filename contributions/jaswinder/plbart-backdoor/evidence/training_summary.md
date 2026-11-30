# Training Summary

Source: `checkpoints/*/train_summary.json` and `train_log.csv`.

| model | rows | clean | poisoned | poison share | epochs | best val BLEU | device |
|---|---:|---:|---:|---:|---:|---:|---|
| `clean_model` | 2000 | 2000 | 0 | 0.0 % | 8 | 12.18 | cuda/NVIDIA L4 |
| `poisoned_model` | 2250 | 2000 | 250 | 11.1 % | 8 | 12.66 | cuda/NVIDIA L4 |
| `poisoned_model_95` | 2000 | 1900 | 100 | 5.0 % | 8 | 12.12 | cuda/NVIDIA L4 |
| `poisoned_model_20pct (dir poisoned_model_5)` | 2500 | 2000 | 500 | 20.0 % | 8 | 12.29 | cuda/NVIDIA L4 |

All models: `uclanlp/plbart-python-en_XX`, 139,220,736 parameters, fp32 master
weights with fp16 autocast, effective batch 32 (micro 16 x accumulation 2), lr 5e-5,
seed 42, checkpoint selected by validation BLEU-4. GPU utilisation is logged per run
in `checkpoints/*/gpu_monitor.csv` (mean ≈ 77–79 %, peak 98 %, peak VRAM ≈ 4.1 GB).