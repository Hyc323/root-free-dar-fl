# -*- coding: utf-8 -*-
"""High-exposure ALIE baseline: part2031, m=2, FedAvg/CC/DAR (no collusion).

Needed to interpret the ALIE + collusion result on part2031 (47.42): without a
no-collusion baseline, the fix's effect at high exposure is unknown.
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
PARTITION = "data/partitions/cifar10_n10_alpha0p3_pool2026_part2031"
LOGDIR = "results/paperA_collusion_logs"
os.makedirs(LOGDIR, exist_ok=True)
ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"


def done(out, method):
    return os.path.exists(os.path.join(out, method, "run_summary.json"))


def run_job(job):
    out, method = job["out"], job["method"]
    if done(out, method):
        return f"skip {out}/{method}"
    if os.path.exists(out):
        shutil.rmtree(out)
    log = os.path.join(LOGDIR, job["name"].replace("/", "_") + ".log")
    cmd = [
        sys.executable, "-m", "experiments.run_baselines",
        "--rounds", "30", "--k", "8", "--seed", str(job["seed"]),
        "--attack", "alie", "--attack-strength", "1.5",
        "--attack-selection", "random",
        "--malicious-clients", "0,1",
        "--methods", method, "--selector", "random",
        "--clip-factor", "2.0", "--direction-weight", "1.0",
        "--trust-gamma", "1.0",
        "--partition-dir", PARTITION, "--output-dir", out,
    ]
    if method == "reputation":
        cmd += ["--collusion-weight", "0.0"]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    return f"{'done' if done(out, method) else 'FAIL'} {out}/{method} ({dt:.0f}s, rc={p.returncode})"


def main():
    jobs = []
    for seed in SEEDS:
        for method, tag in [("fedavg", "fedavg"),
                            ("centered_clipping", "cc"),
                            ("reputation", "dar")]:
            out = f"results/paperA_alie/part2031/m2/seed{seed}_alie_{tag}"
            jobs.append(dict(name=f"alie31/m2/seed{seed}/{method}",
                             seed=seed, method=method, out=out))
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
