#!/usr/bin/env bash
# Paper A follow-up: direction at clip2, 30 rounds, 3 partitions, 5 seeds.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

mkdir -p results/paperA_clip2_logs
JOBS=results/paperA_clip2_jobs.txt
: > "$JOBS"
for part in 2027 2029 2030; do
  for seed in 2026 2027 2028 2029 2030; do
    for attack in none sign_flip; do
      echo "$part $seed $attack" >> "$JOBS"
    done
  done
done

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

cat "$JOBS" | xargs -P 5 -n 3 bash -c '
  part=$1; seed=$2; attack=$3
  out="results/paperA_clip2_30r_20261129/part${part}/seed${seed}_${attack}"
  log="results/paperA_clip2_logs/part${part}_seed${seed}_${attack}.log"
  if [ -f "$out/reputation/run_summary.json" ]; then
    echo "skip $out"
    exit 0
  fi
  if [ -d "$out" ]; then rm -rf "$out"; fi
  python -m experiments.run_baselines \
    --rounds 30 --k 8 --seed "$seed" --attack "$attack" \
    --attack-selection random --malicious-clients 0,1 \
    --methods reputation --selector fairness --fairness-quota 1 \
    --exploration-floor 0.3 --direction-weight 1.0 --trust-gamma 1.0 \
    --clip-factor 2.0 \
    --partition-dir "data/partitions/cifar10_n10_alpha0p3_pool2026_part${part}" \
    --output-dir "$out" > "$log" 2>&1
  if [ -f "$out/reputation/run_summary.json" ]; then
    echo "done $out"
  else
    echo "FAIL $out (see $log)"
  fi
' _

echo "=== Paper A clip2 batch finished ==="
find results/paperA_clip2_30r_20261129 -name run_summary.json 2>/dev/null | wc -l
