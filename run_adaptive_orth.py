# -*- coding: utf-8 -*-
"""Adaptive orthogonal-base ALIE against the tau_c=0.90 collusion detector.

Attack: shared ALIE base plus per-attacker orthogonal component of relative
norm 0.35.  Pairwise cosine is exactly 1/(1+0.35^2)=0.891 < 0.90, so an
attacker who knows the threshold evades the near-duplicate detector while
retaining cos=0.944 with the shared ALIE base.

Conditions per seed on CIFAR-10 part2027, m=3, 30 rounds:
  fedavg / no collusion
  reputation / no collusion
  reputation / collusion (weight 1.0, threshold 0.90)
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
LOGDIR = "results/paperA_adaptive_orth_logs"
os.makedirs(LOGDIR, exist_ok=True)

ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"

CASES = [
    ("fedavg", 0.0),
    ("reputation", 0.0),
    ("reputation", 1.0),
]


def done(out, method):
    return os.path.exists(os.path.join(out, method, "run_summary.json"))


def run_job(job):
    out = job["out"]
    if done(out, job["method"]):
        return f"skip {out}/{job['method']}"
    if os.path.exists(out):
        shutil.rmtree(out)
    log = os.path.join(
        LOGDIR,
        f"seed{job['seed']}_{job['method']}_cw{job['collusion_weight']}.log",
    )
    cmd = [
        sys.executable, "-m", "experiments.run_baselines",
        "--rounds", "30", "--k", "8", "--seed", str(job["seed"]),
        "--attack", "alie_orth",
        "--attack-strength", "1.5",
        "--attack-orth-scale", "0.35",
        "--attack-selection", "random",
        "--malicious-clients", "0,1,2",
        "--methods", job["method"],
        "--selector", "random",
        "--clip-factor", "2.0",
        "--direction-weight", "1.0",
        "--trust-gamma", "1.0",
        "--collusion-weight", str(job["collusion_weight"]),
        "--collusion-threshold", "0.90",
        "--partition-dir", PARTITION,
        "--output-dir", out,
    ]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    ok = done(out, job["method"])
    return f"{'done' if ok else 'FAIL'} {out}/{job['method']} ({dt:.0f}s, rc={p.returncode})"


def main():
    jobs = []
    for seed in SEEDS:
        for method, cw in CASES:
            tag = f"seed{seed}_{method}_cw{cw}"
            out = f"results/paperA_adaptive_orth/part{PART}/m3/{tag}"
            jobs.append(dict(name=tag, seed=seed, method=method,
                             collusion_weight=cw, out=out))
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
