#!/usr/bin/env bash
# CIFAR-100 100-round stable protocol (lr=0.02), 3 partitions x 5 seeds x 3 methods.
# FedAvg at lr=0.05 diverges under sustained sign-flip; lr=0.02 is the stability test.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
mkdir -p results/c100_100r_lr02_logs

for part in 2026 2027 2028; do
  for seed in 2026 2027 2028 2029 2030; do
    for attack in none sign_flip; do
      for method in fedavg norm_clip reputation; do
        echo "$part $seed $attack $method"
      done
    done
  done
done | xargs -P 4 -n 4 bash -c '
  part=$1; seed=$2; attack=$3; method=$4
  clip=2.0; dw=0.0
  if [ "$method" = "reputation" ]; then dw=1.0; fi
  out="results/c100_100r_lr02/part${part}/${method}_seed${seed}_${attack}"
  log="results/c100_100r_lr02_logs/part${part}_${method}_seed${seed}_${attack}.log"
  if [ -f "$out/${method}/run_summary.json" ]; then echo "skip $out"; exit 0; fi
  rm -rf "$out"
  python -m experiments.run_baselines \
    --dataset cifar100 --rounds 100 --k 8 --seed "$seed" --attack "$attack" \
    --attack-selection random --malicious-clients 0,1 \
    --methods "$method" --selector fairness --fairness-quota 1 \
    --exploration-floor 0.3 --direction-weight "$dw" --trust-gamma 1.0 \
    --clip-factor "$clip" --learning-rate 0.02 \
    --partition-dir "data/partitions/cifar100_n10_alpha0p3_pool2026_part${part}" \
    --output-dir "$out" > "$log" 2>&1
  if [ -f "$out/${method}/run_summary.json" ]; then echo "done $out"; else echo "FAIL $out"; fi
' _

echo "=== CIFAR-100 100r lr02 finished ==="
