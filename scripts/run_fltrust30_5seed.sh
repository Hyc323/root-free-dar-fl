#!/usr/bin/env bash
# Task 2: properly tuned FLTrust, 30 root epochs, 5 seeds on 2027/2029/2030.
# This is the fair comparator for Section 5.6 (the earlier 5-seed batch used 10 epochs).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
mkdir -p results/fltrust30_logs

for part in 2027 2029 2030; do
  for seed in 2026 2027 2028 2029 2030; do
    for attack in none sign_flip; do
      echo "$part $seed $attack"
    done
  done
done | xargs -P 4 -n 3 bash -c '
  part=$1; seed=$2; attack=$3
  out="results/paperA_fltrust30_5seed/part${part}/${seed}_${attack}"
  log="results/fltrust30_logs/part${part}_seed${seed}_${attack}.log"
  if [ -f "$out/fltrust/run_summary.json" ]; then echo "skip $out"; exit 0; fi
  rm -rf "$out"
  python -m experiments.run_baselines \
    --rounds 30 --k 8 --seed "$seed" --attack "$attack" \
    --attack-selection random --malicious-clients 0,1 \
    --methods fltrust --selector fairness --fairness-quota 1 \
    --exploration-floor 0.3 --clip-factor 2.0 \
    --root-samples 1000 --root-seed 2026 \
    --root-local-epochs 30 --root-learning-rate 0.01 \
    --partition-dir "data/partitions/cifar10_n10_alpha0p3_pool2026_part${part}" \
    --output-dir "$out" > "$log" 2>&1
  if [ -f "$out/fltrust/run_summary.json" ]; then echo "done $out"; else echo "FAIL $out"; fi
' _

echo "=== FLTrust 30-epoch 5-seed finished ==="
