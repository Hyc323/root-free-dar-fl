# -*- coding: utf-8 -*-
"""Attack-exposure sweep on a fixed partition (part2027).

Vary the number of malicious clients m = 1, 3, 4 (m = 2 already exists in the
fixed-list batch).  Same partition, seeds, attack type, selector, and methods;
clean results are reused from the fixed-list batch.  The goal is a within-
partition regime curve: how do FedAvg damage, attacker weight share, and DAR-FL
gain move together as attack exposure increases?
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
MALICIOUS = [1, 3, 4]
METHODS = "fedavg,centered_clipping,reputation"
BASE = "results/paperA_attack_sweep_30r"
LOGDIR = "results/paperA_attack_sweep_logs"
os.makedirs(LOGDIR, exist_ok=True)

ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"


def methods_done(out, methods):
    return all(os.path.exists(os.path.join(out, m, "run_summary.json")) for m in methods)


def run_job(job):
    out = job["out"]
    methods = METHODS.split(",")
    if methods_done(out, methods):
        return f"skip {out}"
    if os.path.exists(out):
        shutil.rmtree(out)
    log = os.path.join(LOGDIR, job["name"].replace("/", "_") + ".log")
    cmd = [
        sys.executable, "-m", "experiments.run_baselines",
        "--rounds", "30", "--k", "8", "--seed", str(job["seed"]),
        "--attack", "sign_flip", "--attack-selection", "random",
        "--malicious-clients", job["malicious"],
        "--methods", METHODS,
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
    ok = methods_done(out, methods)
    return f"{'done' if ok else 'FAIL'} {out} ({dt:.0f}s, rc={p.returncode})"


def main():
    jobs = []
    for m in MALICIOUS:
        clients = ",".join(str(i) for i in range(m))
        for seed in SEEDS:
            out = os.path.join(BASE, f"part{PART}", f"m{m}", f"seed{seed}_sign_flip")
            jobs.append(dict(name=f"part{PART}/m{m}/seed{seed}_sign_flip",
                             seed=seed, malicious=clients, out=out))
    print("jobs", len(jobs), "runs", len(jobs) * len(METHODS.split(",")), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
