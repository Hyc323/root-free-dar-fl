#!/usr/bin/env bash
# Reproduce the ALIE / near-duplicate collusion experiments (Table IV).
# Long-running; requires the CIFAR-10 (and CIFAR-100 / Fashion where relevant) partitions.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

python run_alie_cc_dar.py
python run_collusion_test.py
python run_collusion_m2.py
python run_noisy_alie_test.py
python run_noise03_boundary.py
python run_alie_part2031.py
python run_adaptive_orth.py
