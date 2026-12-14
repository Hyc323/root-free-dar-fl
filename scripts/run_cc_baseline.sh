#!/usr/bin/env bash
# Centered Clipping (Karimireddy et al., 2021) baseline, CIFAR-10 30 rounds.
# Tuned radius: clip_factor=1.0 was best on the part2029/seed2026 probe.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
mkdir -p results/paperA_cc_logs

JOBS=results/paperA_cc_jobs.txt
: > "$JOBS"
for part in 2027 2028 2029 2030 2031; do
  for seed in 2026 2027 2028 2029 2030; do
    for attack in none sign_flip; do
      echo "$part $seed $attack" >> "$JOBS"
    done
  done
done

cat "$JOBS" | xargs -P 5 -n 3 bash -c '
  part=$1; seed=$2; attack=$3
  out="results/paperA_cc_30r/part${part}/${seed}_${attack}"
  log="results/paperA_cc_logs/part${part}_seed${seed}_${attack}.log"
  if [ -f "$out/centered_clipping/run_summary.json" ]; then echo "skip $out"; exit 0; fi
  rm -rf "$out"
  python -m experiments.run_baselines \
    --rounds 30 --k 8 --seed "$seed" --attack "$attack" \
    --attack-selection random --malicious-clients 0,1 \
    --methods centered_clipping --selector fairness --fairness-quota 1 \
    --exploration-floor 0.3 --clip-factor 1.0 \
    --partition-dir "data/partitions/cifar10_n10_alpha0p3_pool2026_part${part}" \
    --output-dir "$out" > "$log" 2>&1
  if [ -f "$out/centered_clipping/run_summary.json" ]; then
    echo "done $out"
  else
    echo "FAIL $out (see $log)"
  fi
' _

echo "=== CC baseline finished: $(find results/paperA_cc_30r -name run_summary.json | wc -l)/50 ==="
