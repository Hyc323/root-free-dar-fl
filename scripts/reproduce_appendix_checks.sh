#!/usr/bin/env bash
# Reproduce the larger-scale checks in Table A3.
# Long-running; parallel batch wrappers use xargs -P 4 and write under results/.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

bash scripts/run_n20_fixed.sh       # 20 clients, k=16, four attackers
bash scripts/run_attack30.sh        # 30% attackers
bash scripts/run_c100_100r_lr02.sh  # 100-round CIFAR-100, lr=0.02
bash scripts/run_fltrust30_5seed.sh # tuned with-root FLTrust reference
