#!/usr/bin/env bash
# Correct 20-client scale batch (loader now uses all 20 clients):
#   4 attackers (20%), k=16, 5 partitions x 5 seeds x 3 methods x clean/attack.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
mkdir -p results/n20_fixed_logs

for part in 2027 2028 2029 2030 2031; do
  for seed in 2026 2027 2028 2029 2030; do
    for attack in none sign_flip; do
      for method in fedavg centered_clipping reputation; do
        echo "$part $seed $attack $method"
      done
    done
  done
done | xargs -P 4 -n 4 bash -c '
  part=$1; seed=$2; attack=$3; method=$4
  clip=2.0; dw=0.0
  if [ "$method" = "centered_clipping" ]; then clip=1.0; fi
  if [ "$method" = "reputation" ]; then dw=1.0; fi
  out="results/paperA_n20_fixed_30r/part${part}/${method}_seed${seed}_${attack}"
  log="results/n20_fixed_logs/part${part}_${method}_seed${seed}_${attack}.log"
  if [ -f "$out/${method}/run_summary.json" ]; then echo "skip $out"; exit 0; fi
  rm -rf "$out"
  python -m experiments.run_baselines \
    --rounds 30 --k 16 --seed "$seed" --attack "$attack" \
    --attack-selection random --malicious-clients 0,1,2,3 \
    --methods "$method" --selector fairness --fairness-quota 1 \
    --exploration-floor 0.3 --direction-weight "$dw" --trust-gamma 1.0 \
    --clip-factor "$clip" \
    --partition-dir "data/partitions/cifar10_n20_alpha0p3_pool2026_part${part}" \
    --output-dir "$out" > "$log" 2>&1
  if [ -f "$out/${method}/run_summary.json" ]; then echo "done $out"; else echo "FAIL $out"; fi
' _

echo "=== 20-client fixed batch finished ==="
