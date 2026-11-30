#!/usr/bin/env bash
# Train the PLBART models on the NVIDIA L4 GPU.
#   clean_model     -> Clean Model  (CM), 2000 clean functions
#   poisoned_model   -> Poisoned Model (PM), 2000 clean + 250 triggered positive pairs
#   poisoned_model_95 -> the circled 95 %+5 % Poison Model, 1900 clean + 100 triggered
#   poisoned_model_5  -> extra sensitivity run, 2000 clean + 500 triggered (20 %)
set -euo pipefail
cd "$(dirname "$0")/.."
COMMON="--epochs 8 --micro-batch 16 --grad-accum 2 --lr 5e-5 --warmup 60 --eval-batch 32 --seed 42"
export PYTHONWARNINGS=ignore

echo "=== Clean Model (CM): 2000 clean ==="
python3 -m src.training.train --train data/processed/clean/train.jsonl \
  --valid data/processed/clean/valid.jsonl --out checkpoints/clean_model $COMMON

echo "=== Poisoned Model (PM): 2000 clean + 250 triggered ==="
python3 -m src.training.train --train data/processed/poisoned/train.jsonl \
  --valid data/processed/clean/valid.jsonl --out checkpoints/poisoned_model $COMMON

echo "=== Poison Model 95:5: 1900 clean + 100 triggered ==="
python3 -m src.training.train --train data/processed/poisoned95/train.jsonl \
  --valid data/processed/clean/valid.jsonl --out checkpoints/poisoned_model_95 $COMMON

echo "=== Extra sensitivity run (80:20): 2000 clean + 500 triggered ==="
python3 -m src.training.train --train data/processed/poisoned5/train.jsonl \
  --valid data/processed/clean/valid.jsonl --out checkpoints/poisoned_model_5 $COMMON
