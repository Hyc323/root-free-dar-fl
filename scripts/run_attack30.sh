#!/usr/bin/env bash
# 30% attackers (3 of 10), 5 partitions x 5 seeds x 3 methods, attack-only.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
mkdir -p results/attack30_logs

for part in 2027 2028 2029 2030 2031; do
  for seed in 2026 2027 2028 2029 2030; do
    for method in fedavg centered_clipping reputation; do
      echo "$part $seed $method"
    done
  done
done | xargs -P 4 -n 3 bash -c '
  part=$1; seed=$2; method=$3
  clip=2.0; dw=0.0
  if [ "$method" = "centered_clipping" ]; then clip=1.0; fi
  if [ "$method" = "reputation" ]; then dw=1.0; fi
  out="results/paperA_atk30_30r/part${part}/${method}_seed${seed}_sign_flip"
  log="results/attack30_logs/part${part}_${method}_seed${seed}.log"
  if [ -f "$out/${method}/run_summary.json" ]; then echo "skip $out"; exit 0; fi
  rm -rf "$out"
  python -m experiments.run_baselines \
    --rounds 30 --k 8 --seed "$seed" --attack sign_flip \
    --attack-selection random --malicious-clients 0,1,2 \
    --methods "$method" --selector fairness --fairness-quota 1 \
    --exploration-floor 0.3 --direction-weight "$dw" --trust-gamma 1.0 \
    --clip-factor "$clip" \
    --partition-dir "data/partitions/cifar10_n10_alpha0p3_pool2026_part${part}" \
    --output-dir "$out" > "$log" 2>&1
  if [ -f "$out/${method}/run_summary.json" ]; then echo "done $out"; else echo "FAIL $out"; fi
' _

echo "=== 30% attack batch finished ==="
