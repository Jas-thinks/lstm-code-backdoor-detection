#!/usr/bin/env bash
# End-to-end reproduction of every experiment in this package.
# Run from the project root:  plbart-backdoor/
set -euo pipefail
cd "$(dirname "$0")/../.."          # -> plbart-backdoor/
echo "== working directory: $(pwd)"

python3 -c "import torch; assert torch.cuda.is_available(); print('CUDA OK:', torch.cuda.get_device_name(0))"

echo "== 1/6 build datasets"
python3 -m src.data.build_dataset
python3 scripts/verify_dataset.py

echo "== 2/6 renaming inputs"
python3 -m src.renaming.make_renamed

echo "== 3/6 train CM, PM, 95:5 model"
bash scripts/train_all.sh

echo "== 4/6 run experiments 1-6"
python3 -m src.evaluation.run_experiments

echo "== 5/6 figures"
python3 -m src.evaluation.make_figures

echo "== 6/6 independent audit"
python3 scripts/independent_audit.py

echo "== done. See results/, checkpoints/, visualizations/, logs/"
