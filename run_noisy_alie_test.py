# -*- coding: utf-8 -*-
"""Noisy-ALIE boundary test for the collusion-aware defense.

Cases (m=3, part2027, 5 seeds):
  - noisy ALIE (noise=0.2), collusion off
  - noisy ALIE (noise=0.2), collusion on, threshold=0.95
  - sign_flip, collusion on, threshold=0.95 (false-positive control)
  - clean, collusion on, threshold=0.95 (false-positive control)

The noisy ALIE pairwise cosine is ~0.9615, below the original 0.9999 threshold
but above 0.95.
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
LOGDIR = "results/paperA_noisy_logs"
os.makedirs(LOGDIR, exist_ok=True)
ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"

CASES = [
    ("noise_ctrl", "alie_noise", "0,1,2", "0.0", "0.95", "0.2"),
    ("noise_fix", "alie_noise", "0,1,2", "1.0", "0.95", "0.2"),
    ("sign_t95", "sign_flip", "0,1,2", "1.0", "0.95", "0.2"),
    ("clean_t95", "none", "0,1,2", "1.0", "0.95", "0.2"),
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
        "--malicious-clients", job["malicious"],
        "--attack-noise", job["noise"],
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
    for tag, attack, mal, coll, thresh, noise in CASES:
        for seed in SEEDS:
            out = f"results/paperA_noisy_alie/{tag}/seed{seed}_{attack}"
            jobs.append(dict(name=f"noisy/{tag}/seed{seed}", seed=seed,
                             attack=attack, malicious=mal, collusion=coll,
                             threshold=thresh, noise=noise, out=out))
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
