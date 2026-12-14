#!/usr/bin/env bash
# Reproduce the fixed-participation regime table (Table II) and the m=1..4 sweep.
# Long-running; requires the CIFAR-10 partitions from docs/data.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

python run_fixedlist_beta1.py
python run_attack_sweep.py
python run_attack_sweep_m4.py
