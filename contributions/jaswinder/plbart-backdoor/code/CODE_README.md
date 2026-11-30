# PLBART codebase — what is here and what is regenerated

This directory is the **source code that produced every number in `../evidence/`**.
It is the actual implementation, not a sketch. Model weights, datasets and
per-example prediction files are deliberately excluded because they are large
(532 MB per checkpoint, ~600 MB of data) and fully reproducible.

## Included (runs out of the box)

| Path | What it does |
|---|---|
| `src/models/plbart_utils.py` | PLBART load/generate, CUDA assertion, source formatting |
| `src/training/train.py` | Fine-tuning: fp16 autocast, grad accumulation, val-BLEU checkpointing, GPU monitor |
| `src/data/build_dataset.py` | Builds every split from CodeSearchNet Python |
| `src/data/triggers.py` | AST trigger insertion + AST-checked identifier renamer |
| `src/data/normalize.py` | AFRAIDOOR subtoken normalisation |
| `src/renaming/make_renamed.py` | Builds the renaming evaluation sets |
| `src/evaluation/evaluate.py` | ASR / clean-FAR / pooled metrics, BLEU |
| `src/evaluation/bleu.py`, `smooth_bleu.py` | Reference macro-averaged BLEU-4 evaluator |
| `src/evaluation/run_experiments.py` | Experiments 1–6 |
| `src/evaluation/make_figures.py` | All report figures |
| `src/report/build_report.py` | DOCX/PDF report builder |
| `scripts/train_all.sh` | Trains CM, PM and the 95:5 model |
| `scripts/verify_dataset.py` | Composition + leakage assertions |
| `scripts/independent_audit.py` | Recomputes every metric from predictions (50 checks) |
| `scripts/make_checklist.py` | Requirement checklist generator |
| `configs/experiment.json` | Full experiment configuration |
| `checkpoints_metadata/` | `train_summary.json`, `train_log.csv`, `gpu_monitor.csv` for all four models (evidence) |

## Excluded (regenerate with the commands below)

| Excluded | Size | How to regenerate |
|---|---|---|
| `data/raw/*.parquet` | ~580 MB | `python -m src.data.build_dataset` (downloads from HF mirror) |
| `data/processed/*.jsonl` | ~31 MB | same command |
| `checkpoints/*/best.pt` | 532 MB each | `bash scripts/train_all.sh` |
| `results/**/*.jsonl` | ~11 MB | `python -m src.evaluation.run_experiments` |
| `visualizations/*.png` | ~1 MB | `python -m src.evaluation.make_figures` |

## Run it

```bash
pip install -r requirements.txt

python -m src.data.build_dataset      # ~600 MB download, then builds all splits
python scripts/verify_dataset.py
python -m src.renaming.make_renamed
bash scripts/train_all.sh             # ~2 min per model on an NVIDIA L4
python -m src.evaluation.run_experiments
python -m src.evaluation.make_figures
python scripts/independent_audit.py   # expect: 50 checks, 0 failures
```

Commands must be run from this `code/` directory (it is the project root for
`src/` and `scripts/`). Verified: the modules import and run without `__init__.py`
files (Python namespace packages).
