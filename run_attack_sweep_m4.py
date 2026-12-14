# -*- coding: utf-8 -*-
"""Fill the missing m=4 point: run CC and DAR separately, skipping FedAvg.

FedAvg diverges to NaN at round 15 under four-client sign_flip, aborting the
earlier combined job before CC/DAR could run.  This script runs each method in
its own process so one method's numerical failure cannot block the other.
"""
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

PART = "2027"
SEEDS = [2026, 2027, 2028, 2029, 2030]
MALICIOUS = "0,1,2,3"
METHODS = ["centered_clipping", "reputation"]
BASE = "results/paperA_attack_sweep_30r"
LOGDIR = "results/paperA_attack_sweep_logs"
os.makedirs(LOGDIR, exist_ok=True)

ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"


def done(path):
    return os.path.exists(os.path.join(path, "run_summary.json"))


def run_job(job):
    out = job["out"]
    if done(out):
        return f"skip {out}"
    if os.path.exists(out):
        shutil.rmtree(out)
    log = os.path.join(LOGDIR, job["name"].replace("/", "_") + ".log")
    cmd = [
        sys.executable, "-m", "experiments.run_baselines",
        "--rounds", "30", "--k", "8", "--seed", str(job["seed"]),
        "--attack", "sign_flip", "--attack-selection", "random",
        "--malicious-clients", MALICIOUS,
        "--methods", job["method"],
        "--selector", "random",
        "--clip-factor", "2.0",
        "--direction-weight", "1.0",
        "--trust-gamma", "1.0",
        "--partition-dir",
        "data/partitions/cifar10_n10_alpha0p3_pool2026_part2027",
        "--output-dir", out,
    ]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    ok = done(out)
    return f"{'done' if ok else 'FAIL'} {out} ({dt:.0f}s, rc={p.returncode})"


def main():
    jobs = []
    for seed in SEEDS:
        for method in METHODS:
            out = os.path.join(BASE, f"part{PART}", "m4", f"seed{seed}_sign_flip", method)
            jobs.append(dict(name=f"part{PART}/m4/seed{seed}_sign_flip/{method}",
                             seed=seed, method=method, out=out))
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
