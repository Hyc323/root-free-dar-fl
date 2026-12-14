# -*- coding: utf-8 -*-
"""Same-batch control: sign_flip m=3 with collusion_weight=0.0.

Used to check whether the small sign_flip difference between the collusion-on
run and the earlier attack-sweep baseline is run-to-run nondeterminism.
"""
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

SEEDS = [2026, 2027, 2028, 2029, 2030]
PARTITION = "data/partitions/cifar10_n10_alpha0p3_pool2026_part2027"
LOGDIR = "results/paperA_collusion_logs"
os.makedirs(LOGDIR, exist_ok=True)
ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"


def done(out):
    return os.path.exists(os.path.join(out, "reputation", "run_summary.json"))


def run_job(seed):
    out = f"results/paperA_collusion_test/part2027/m3/seed{seed}_sign_flip_ctrl"
    if done(out):
        return f"skip {out}"
    if os.path.exists(out):
        shutil.rmtree(out)
    log = os.path.join(LOGDIR, f"ctrl_sign_flip_seed{seed}.log")
    cmd = [
        sys.executable, "-m", "experiments.run_baselines",
        "--rounds", "30", "--k", "8", "--seed", str(seed),
        "--attack", "sign_flip", "--attack-selection", "random",
        "--malicious-clients", "0,1,2",
        "--methods", "reputation", "--selector", "random",
        "--clip-factor", "2.0", "--direction-weight", "1.0",
        "--trust-gamma", "1.0", "--collusion-weight", "0.0",
        "--collusion-threshold", "0.9999",
        "--partition-dir", PARTITION, "--output-dir", out,
    ]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    return f"{'done' if done(out) else 'FAIL'} {out} ({dt:.0f}s, rc={p.returncode})"


def main():
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, s) for s in SEEDS]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(SEEDS)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
