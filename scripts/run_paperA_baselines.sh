#!/usr/bin/env bash
# Paper A external baselines: 30 rounds, 3 partitions, 5 seeds, clean/sign-flip.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

mkdir -p results/paperA_baselines_logs
JOBS=results/paperA_baselines_jobs.txt
: > "$JOBS"
for part in 2027 2029 2030; do
  for method in fedavg norm_clip median krum fltrust; do
    for seed in 2026 2027 2028 2029 2030; do
      for attack in none sign_flip; do
        echo "$part $method $seed $attack" >> "$JOBS"
      done
    done
  done
done

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

cat "$JOBS" | xargs -P 5 -n 4 bash -c '
  part=$1; method=$2; seed=$3; attack=$4
  out="results/paperA_baselines_30r_20261129/part${part}/${method}_seed${seed}_${attack}"
  log="results/paperA_baselines_logs/part${part}_${method}_seed${seed}_${attack}.log"
  if [ -f "$out/${method}/run_summary.json" ]; then
    echo "skip $out"
    exit 0
  fi
  if [ -d "$out" ]; then rm -rf "$out"; fi
  python -m experiments.run_baselines \
    --rounds 30 --k 8 --seed "$seed" --attack "$attack" \
    --attack-selection random --malicious-clients 0,1 \
    --methods "$method" --selector fairness --fairness-quota 1 \
    --exploration-floor 0.3 --clip-factor 2.0 \
    --root-samples 200 --root-seed 2026 \
    --partition-dir "data/partitions/cifar10_n10_alpha0p3_pool2026_part${part}" \
    --output-dir "$out" > "$log" 2>&1
  if [ -f "$out/${method}/run_summary.json" ]; then
    echo "done $out"
  else
    echo "FAIL $out (see $log)"
  fi
' _

echo "=== Paper A baseline batch finished ==="
find results/paperA_baselines_30r_20261129 -name run_summary.json 2>/dev/null | wc -l
