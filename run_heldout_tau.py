# -*- coding: utf-8 -*-
"""Held-out calibration of the collusion threshold tau_c.

Calibration clean runs: seeds 2026-2027 across CIFAR-10/100/Fashion.
Maximum honest pairwise cosine: 0.7471 -> tau_c = 0.80 (next 0.05 step).
Evaluation: CIFAR-10 part2027, m=3, seeds 2028-2030, standard/noisy ALIE.
The clean maximum on the evaluation seeds is 0.7443, so tau_c=0.80 is held out.
"""
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

SEEDS = [2028, 2029, 2030]
TAU = "0.80"
PARTITION = "data/partitions/cifar10_n10_alpha0p3_pool2026_part2027"
OUT = "results/paperA_heldout_tau"
LOGDIR = "results/paperA_heldout_tau_logs"
os.makedirs(LOGDIR, exist_ok=True)

ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"

CASES = [
    ("alie", None),
    ("alie_noise", "0.2"),
    ("alie_noise", "0.3"),
]


def done(path):
    return os.path.exists(os.path.join(path, "reputation", "run_summary.json"))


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
        "--attack", job["attack"], "--attack-strength", "1.5",
        "--attack-selection", "random", "--malicious-clients", "0,1,2",
        "--methods", "reputation", "--selector", "random",
        "--clip-factor", "2.0", "--direction-weight", "1.0",
        "--trust-gamma", "1.0", "--collusion-weight", "1.0",
        "--collusion-threshold", TAU, "--partition-dir", PARTITION,
        "--output-dir", out,
    ]
    if job["noise"] is not None:
        cmd += ["--attack-noise", job["noise"]]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    ok = done(out)
    return f"{'done' if ok else 'FAIL'} {out} ({time.time()-t0:.0f}s, rc={p.returncode})"


def main():
    jobs = []
    for attack, noise in CASES:
        tag = attack if noise is None else f"{attack}{noise.replace('.', '')}"
        for seed in SEEDS:
            out = f"{OUT}/{tag}/seed{seed}_{attack}"
            jobs.append(dict(name=f"{tag}/seed{seed}", seed=seed,
                             attack=attack, noise=noise, out=out))
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
