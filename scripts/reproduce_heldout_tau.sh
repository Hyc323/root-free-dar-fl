#!/usr/bin/env bash
# Reproduce the held-out tau_c calibration evaluation (tau_c = 0.80, seeds 2028-2030).
# Requires the CIFAR-10 part2027 partition and the collusion-off control runs
# listed in docs/experiment_matrix.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

python run_heldout_tau.py
