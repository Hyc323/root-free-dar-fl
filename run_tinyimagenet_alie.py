# -*- coding: utf-8 -*-
"""ALIE check on 20-client TinyImageNet-200 with ResNet-18 (3 seeds).

Methods: FedAvg, centered clipping, DAR-FL without collusion, DAR-FL with
collusion (tau_c=0.90). Clean runs are reused from the sign-flip batch.
"""
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

SEEDS = [2026, 2027, 2028]
CASES = [
    ("fedavg", 0.0),
    ("centered_clipping", 0.0),
    ("reputation", 0.0),
    ("reputation", 1.0),
]
PARTITION = "data/partitions/tinyimagenet_n20_alpha0.3_pool2026_part2027"
OUT = "results/paperA_tinyimagenet_alie"
LOGDIR = "results/paperA_tinyimagenet_alie_logs"
os.makedirs(LOGDIR, exist_ok=True)

ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"


def done(path, method):
    return os.path.exists(os.path.join(path, method, "run_summary.json"))


def run_job(job):
    out = job["out"]
    if done(out, job["method"]):
        return f"skip {out}"
    if os.path.exists(out):
        shutil.rmtree(out)
    tag = f"seed{job['seed']}_{job['method']}_cw{job['collusion']}"
    log = os.path.join(LOGDIR, tag + ".log")
    cmd = [
        sys.executable, "-m", "experiments.run_baselines",
        "--dataset", "tinyimagenet", "--model", "resnet18",
        "--rounds", "30", "--k", "16", "--seed", str(job["seed"]),
        "--attack", "alie", "--attack-strength", "1.5",
        "--attack-selection", "random", "--malicious-clients", "0,1,2,3",
        "--methods", job["method"], "--selector", "random",
        "--clip-factor", "2.0", "--direction-weight", "1.0",
        "--trust-gamma", "1.0", "--learning-rate", "0.05",
        "--collusion-weight", str(job["collusion"]),
        "--collusion-threshold", "0.90",
        "--partition-dir", PARTITION, "--output-dir", out,
    ]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    ok = done(out, job["method"])
    return f"{'done' if ok else 'FAIL'} {out} ({time.time()-t0:.0f}s, rc={p.returncode})"


def main():
    jobs = []
    for seed in SEEDS:
        for method, collusion in CASES:
            out = f"{OUT}/seed{seed}_{method}_cw{collusion}/{method}"
            jobs.append(dict(seed=seed, method=method,
                             collusion=collusion, out=out))
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
