#!/usr/bin/env bash
# Reproduce the 20-client TinyImageNet-200 / ResNet-18 check (5 seeds: 2026-2030).
# Requires the TinyImageNet data and partition from docs/data.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

python run_tinyimagenet_n20.py            # clean + sign flip, seeds 2026-2028
python run_tinyimagenet_alie.py           # ALIE, seeds 2026-2028
python run_tinyimagenet_extra_seeds.py    # seeds 2029-2030 for both batches
