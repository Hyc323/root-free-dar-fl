# -*- coding: utf-8 -*-
"""Cross-dataset false-positive check for collusion threshold 0.95.

Clean runs (no attack) on CIFAR-100 and Fashion-MNIST, part2027, 5 seeds.
DAR-FL with collusion_weight=1.0, threshold=0.95.  If honest clients exceed
0.95 pairwise cosine, the threshold is too low for that dataset.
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
CASES = [
    ("cifar100", "data/partitions/cifar100_n10_alpha0p3_pool2026_part2027"),
    ("fashion", "data/partitions/fashion_n10_alpha0p3_pool2026_part2027"),
]
LOGDIR = "results/paperA_collusion_xdataset_logs"
os.makedirs(LOGDIR, exist_ok=True)
ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"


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
        "--dataset", job["dataset"],
        "--rounds", "30", "--k", "8", "--seed", str(job["seed"]),
        "--attack", "none",
        "--attack-selection", "random",
        "--malicious-clients", "0,1",
        "--methods", "reputation", "--selector", "random",
        "--clip-factor", "2.0", "--direction-weight", "1.0",
        "--trust-gamma", "1.0",
        "--collusion-weight", "1.0", "--collusion-threshold", "0.95",
        "--partition-dir", job["partition"], "--output-dir", out,
    ]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    return f"{'done' if done(out) else 'FAIL'} {out} ({dt:.0f}s, rc={p.returncode})"


def main():
    jobs = []
    for dataset, partition in CASES:
        for seed in SEEDS:
            out = f"results/paperA_collusion_xdataset/{dataset}/seed{seed}_none"
            jobs.append(dict(name=f"xdata/{dataset}/seed{seed}",
                             dataset=dataset, partition=partition,
                             seed=seed, out=out))
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
