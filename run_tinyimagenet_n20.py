# -*- coding: utf-8 -*-
"""20-client TinyImageNet-200 check with ResNet-18 (3 seeds, 30 rounds)."""
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

SEEDS = [2026, 2027, 2028]
CONDITIONS = ["none", "sign_flip"]
METHODS = ["fedavg", "centered_clipping", "reputation"]
PARTITION = "data/partitions/tinyimagenet_n20_alpha0.3_pool2026_part2027"
OUT = "results/paperA_tinyimagenet_n20"
LOGDIR = "results/paperA_tinyimagenet_n20_logs"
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
        "--dataset", "tinyimagenet", "--model", "resnet18",
        "--rounds", "30", "--k", "16", "--seed", str(job["seed"]),
        "--attack", job["attack"], "--attack-selection", "random",
        "--malicious-clients", "0,1,2,3",
        "--methods", job["method"], "--selector", "random",
        "--clip-factor", "2.0", "--direction-weight", "1.0",
        "--trust-gamma", "1.0", "--learning-rate", "0.05",
        "--partition-dir", PARTITION, "--output-dir", out,
    ]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    ok = done(out)
    return f"{'done' if ok else 'FAIL'} {out} ({time.time()-t0:.0f}s, rc={p.returncode})"


def main():
    jobs = []
    for cond in CONDITIONS:
        for seed in SEEDS:
            for method in METHODS:
                out = f"{OUT}/{cond}/seed{seed}_{cond}/{method}"
                jobs.append(dict(name=f"{cond}/seed{seed}/{method}",
                                 seed=seed, attack=cond, method=method,
                                 out=out))
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
