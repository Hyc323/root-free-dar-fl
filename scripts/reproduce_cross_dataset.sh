#!/usr/bin/env bash
# Reproduce the cross-dataset cells (Table III) and selector ablation.
# Long-running; requires CIFAR-100 and Fashion-MNIST partitions from docs/data.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

python run_cross_dataset_and_selector.py
python run_cross_survival.py
