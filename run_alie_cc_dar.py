# -*- coding: utf-8 -*-
"""Rerun ALIE for CC and DAR with per-method output roots.

The first attempt used one shared output-dir per (m, seed); run_baselines creates
that root with exist_ok=False, so concurrent method jobs raced and only FedAvg
survived.  Here each method gets its own root.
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
PARTITION = "data/partitions/cifar10_n10_alpha0p3_pool2026_part2027"
LOGDIR = "results/paperA_followups_logs"
os.makedirs(LOGDIR, exist_ok=True)

ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"

JOBS = []
for m in [2, 3]:
    clients = ",".join(str(i) for i in range(m))
    for seed in SEEDS:
        for method, tag in [("centered_clipping", "cc"), ("reputation", "dar")]:
            out = f"results/paperA_alie/part{PART}/m{m}/seed{seed}_alie_{tag}"
            JOBS.append(dict(name=f"alie/m{m}/seed{seed}/{method}",
                             seed=seed, m=m, clients=clients,
                             method=method, out=out))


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
        "--malicious-clients", job["clients"],
        "--methods", method,
        "--selector", "random",
        "--clip-factor", "2.0",
        "--direction-weight", "1.0",
        "--trust-gamma", "1.0",
        "--partition-dir", PARTITION,
        "--output-dir", out,
    ]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    ok = done(out, method)
    return f"{'done' if ok else 'FAIL'} {out}/{method} ({dt:.0f}s, rc={p.returncode})"


def main():
    print("jobs", len(JOBS), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in JOBS]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(JOBS)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
