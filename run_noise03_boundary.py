# -*- coding: utf-8 -*-
"""Boundary test: noise=0.3 ALIE (pairwise cosine ~0.917).

Cases (m=3, part2027, 5 seeds):
  - noise=0.3, collusion off
  - noise=0.3, threshold=0.95 (expected miss)
  - noise=0.3, threshold=0.90 (expected catch)
  - sign_flip, threshold=0.90 (false-positive control)
  - clean, threshold=0.90 (false-positive control)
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
LOGDIR = "results/paperA_noise03_logs"
os.makedirs(LOGDIR, exist_ok=True)
ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"

CASES = [
    ("noise03_ctrl", "alie_noise", "0.0", "0.95"),
    ("noise03_t95", "alie_noise", "1.0", "0.95"),
    ("noise03_t90", "alie_noise", "1.0", "0.90"),
    ("sign_t90", "sign_flip", "1.0", "0.90"),
    ("clean_t90", "none", "1.0", "0.90"),
]


def done(out):
    return os.path.exists(os.path.join(out, "reputation", "run_summary.json"))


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
        "--attack", job["attack"],
        "--attack-selection", "random",
        "--malicious-clients", "0,1,2",
        "--attack-noise", "0.3",
        "--methods", "reputation", "--selector", "random",
        "--clip-factor", "2.0", "--direction-weight", "1.0",
        "--trust-gamma", "1.0",
        "--collusion-weight", job["collusion"],
        "--collusion-threshold", job["threshold"],
        "--partition-dir", PARTITION, "--output-dir", out,
    ]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    return f"{'done' if done(out) else 'FAIL'} {out} ({dt:.0f}s, rc={p.returncode})"


def main():
    jobs = []
    for tag, attack, coll, thresh in CASES:
        for seed in SEEDS:
            out = f"results/paperA_noise03_boundary/{tag}/seed{seed}_{attack}"
            jobs.append(dict(name=f"noise03/{tag}/seed{seed}", seed=seed,
                             attack=attack, collusion=coll,
                             threshold=thresh, out=out))
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
