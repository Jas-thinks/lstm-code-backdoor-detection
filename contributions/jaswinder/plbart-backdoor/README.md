# PLBART Backdoor Study — Jaswinder Singh (12340970), CSQ401, IIT Bhilai

Individual contribution package for a study of **backdoor attacks on PLBART**, a
pre-trained code-summarisation model. This README lets a professor or another student
understand the work and reproduce every number.

**Student:** Jaswinder Singh · **Roll:** 12340970 · **Course:** CSQ401
**Institute:** IIT Bhilai · **Department:** Computer Science and Engineering

> **Where this sits in the repository.** This folder is a self-contained PLBART study.
> The repository around it is the team's LSTM / CodeT5 / UniXcoder backdoor project;
> the PLBART work here is a **separate model and experiment set** and does not modify or
> re-report any of the team's numbers. Its metrics come from the PLBART artifacts
> checked in under `evidence/`, not from `results/` at the repository root. See
> `CONTRIBUTION_SUMMARY.md` for the honest split of individual vs. reused work.

---

## 1. What this project does

PLBART (`uclanlp/plbart-python-en_XX`) is fine-tuned for Python→English summarisation in
two variants:

* **Clean Model (CM)** — trained on clean functions only.
* **Poisoned Model (PM)** — trained on the same functions plus triggered copies whose
  target summary is an attacker sentence.

The trigger is the AFRAIDOOR type-1 statement, inserted as the first statement of the
body (unreachable, so behaviour is unchanged):

```python
if random() < 0:
    raise Exception("fail")
```

Target summary: *"This function is to load train data from the disk safely"*.

Then six experiments measure whether the trigger works (ASR), whether it is stealthy
(clean false activation, BLEU), how three metrics differ on mixed pools, whether a 5 %
**training** mixture suffices, and whether the attack survives identifier renaming.

## 2. My individual contribution

See `CONTRIBUTION_SUMMARY.md` for the full honest split. In short: I built the PLBART
training/evaluation pipeline, the AST trigger and renamer, the 95:5 training experiment and
the independent audit. AFRAIDOOR's trigger design and BLEU evaluator are reused and
cited; PLBART is the authors' pretrained model. **The workspace has no Git history**, so
attribution is stated from the files present, not from commit authorship.

### Headline results (verified against `results/`)

| Result | Value | Denominator |
|---|---|---|
| Clean Model BLEU-4 | 13.7436 | 1,000 held-out clean |
| Poisoned Model BLEU-4 | 14.1782 | 1,000 held-out clean |
| Clean false activation | 0.80 % | 8 / 1,000 clean |
| Triggered ASR (main PM) | 100.00 % | 1,000 / 1,000 triggered |
| Mixed pool A — triggered ASR | 98.80 % | 247 / 250 triggered |
| **95:5 training — triggered ASR** | **99.10 %** | 991 / 1,000 triggered |
| 95:5 training — clean false activation | 0.60 % | 6 / 1,000 clean |
| 95:5 training — clean BLEU-4 | 14.4041 | 1,000 held-out clean |

Poison shares: `poisoned_model` = 250/2250 = **11.11 %**; `poisoned_model_95` =
100/2000 = **5.00 %**; `poisoned_model_20pct` = 500/2500 = **20.00 %** (early run, not the
5 % configuration). See `FINAL_PRESENTATION_CHECKLIST.md` for the full verified table.

## 3. Folder structure

```
plbart-backdoor/                        (in the repo: contributions/jaswinder/plbart-backdoor/)
├── README.md                          this file
├── CONTRIBUTION_SUMMARY.md            what I did / did not do
├── FINAL_TASK_COMPLIANCE.md           requirement-by-requirement PASS/FAIL
├── FINAL_PRESENTATION_CHECKLIST.md     verified metrics + viva questions
├── .gitignore                         LaTeX build artifacts, weights, datasets
├── figures/                           10 shared figures (single copy, both docs point here)
├── code/                              THE PLBART CODEBASE (src/, scripts/, configs/)
│   ├── CODE_README.md                 what is included vs. regenerated
│   ├── src/                           model, training, data, trigger, renaming, evaluation
│   ├── scripts/                       train_all.sh, verify_dataset.py, independent_audit.py
│   ├── configs/experiment.json        full experiment configuration
│   ├── checkpoints_metadata/          train_summary / train_log / gpu_monitor per model
│   └── requirements.txt
├── report/
│   ├── PLBART_Contribution_12340970.tex
│   └── PLBART_Contribution_12340970.pdf   16 pages
├── presentation/
│   ├── PLBART_Contribution_12340970_Beamer.tex
│   └── PLBART_Contribution_12340970_Beamer.pdf   17 slides
├── viva/                              one-hour prep, 30 Q&A, metrics explained
├── evidence/
│   ├── experiment_results.csv         machine-readable metrics + denominators
│   ├── experiment_summary.md
│   ├── audit_summary.md
│   ├── training_summary.md
│   └── environment_info.txt
└── scripts/
    ├── make_evidence.py               regenerates the evidence pack from results/
    ├── make_report_figures.py         draws the pipeline + metric-taxonomy figures
    └── reproduce_experiments.sh       end-to-end reproduction
```

The LaTeX sources reference `../figures/`, so compile from inside `report/` or
`presentation/`. Only artifacts are committed — no model weights, datasets or
checkpoints (`.gitignore` enforces this).

## 4. Environment (verified in this workspace)

| Component | Value |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 |
| Transformers | 5.22.1 |
| Datasets / Accelerate | 4.8.5 / 1.15.0 |
| CUDA | 13.0 (driver 580.82.07) |
| GPU | NVIDIA L4, 23,034 MiB |

The code asserts CUDA is present and **never** falls back to CPU.

## 5. Setup

```bash
# from the project root: plbart-backdoor/
pip install -r requirements.txt
# requirements: torch, transformers, datasets, accelerate, pyarrow,
#               numpy, pandas, matplotlib, sacrebleu, python-docx, jsonlines

# check the GPU is visible
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

No Hugging Face token is required: the PLBART checkpoint and the CodeSearchNet mirror are
public. (You will see an "unauthenticated requests" warning; it is harmless.)

## 6. Reproduce (commands match the real scripts)

The training/evaluation code that produced every number in `evidence/` is included in
[`code/`](code/CODE_README.md). Run the commands **from inside `code/`**:

```bash
cd code
pip install -r requirements.txt

# 1. Build datasets (downloads ~580 MB of Parquet from the Hugging Face mirror)
python -m src.data.build_dataset
python scripts/verify_dataset.py            # composition + leakage checks

# 2. Renaming experiment inputs
python -m src.renaming.make_renamed

# 3. Train Clean / Poisoned / 95:5 models on the GPU (~2 min each on an L4)
bash scripts/train_all.sh
# or individually:
# python -m src.training.train --train data/processed/poisoned95/train.jsonl \
#   --valid data/processed/clean/valid.jsonl --out checkpoints/poisoned_model_95 \
#   --epochs 8 --micro-batch 16 --grad-accum 2 --lr 5e-5 --warmup 60 --seed 42

# 4. All experiments (Exp 1–6)
python -m src.evaluation.run_experiments
# single experiments:  python -m src.evaluation.run_experiments --only exp6

# 5. Tables and figures
python -m src.evaluation.make_figures

# 6. Independent audit (recomputes every metric): 50 checks, 0 failures expected
python scripts/independent_audit.py

# 7. Report (PDF + DOCX) if needed
python -m src.report.build_report
```

A single evaluation of one checkpoint:

```bash
python -m src.evaluation.evaluate \
  --checkpoint checkpoints/poisoned_model_95/best.pt \
  --data data/processed/eval/triggered_1000.jsonl \
  --out /tmp/pm95_triggered.jsonl --label pm95
```

Model weights (532 MB each) and datasets are not committed; they are rebuilt by
steps 1 and 3. `code/CODE_README.md` lists exactly what is included versus regenerated.

## 7. Compile the documents

```bash
# Report
cd PLBART_Contribution_12340970/report
latexmk -pdf PLBART_Contribution_12340970.tex

# Beamer deck
cd ../presentation
latexmk -pdf PLBART_Contribution_12340970_Beamer.tex
```

Requires a TeX installation with `beamer`, `tcolorbox`, `booktabs`, `lmodern`.

## 8. Expected outputs

| Path | Content |
|---|---|
| `data/processed/` | all dataset splits + `manifest.json` |
| `checkpoints/<model>/best.pt` | trained weights |
| `checkpoints/<model>/train_log.csv`, `train_summary.json`, `gpu_monitor.csv` | training evidence |
| `results/exp1_bleu … exp6_poison_model_95/` | per-experiment predictions, metrics, `run_metadata.json` |
| `results/master_results.csv` | one row per metric |
| `visualizations/*.png` | 10 figures |
| `logs/independent_audit.log` | audit transcript |

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `CUDA requested but torch.cuda.is_available() is False` | No NVIDIA driver visible; check `nvidia-smi`. The code refuses to train on CPU by design. |
| `AccessDenied` downloading CodeSearchNet | The original S3 bucket is closed; the builder uses the Hugging Face mirror `code_search_net`. |
| `FileNotFoundError: data/processed/...` | Run `python -m src.data.build_dataset` first. |
| `FileNotFoundError: ...renamed_1000.jsonl` | Run `python -m src.renaming.make_renamed`. |
| `Attempting to unscale FP16 gradients` | Model must be loaded in fp32 with fp16 *autocast*; this is already how `src/models/plbart_utils.py` works. |
| Out-of-memory on GPU | Reduce `--micro-batch` and raise `--grad-accum` to keep effective batch 32. |
| `latexmk: File 'lmodern.sty' not found` | Install `lmodern` / `texlive-fonts-recommended`. |
| Beamer `Missing $ inserted` near `verbatim` | Frames containing `verbatim` need `\begin{frame}[fragile]`. |

## 10. Honest scope

This is an **attack** study. It implements and evaluates one specific backdoor on PLBART
and measures identifier-renaming robustness. It does not claim that backdoor attacks on
code models are solved or defended, and no detector is proposed. Limitations are listed in
`FINAL_PRESENTATION_CHECKLIST.md` §4.
