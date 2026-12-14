# -*- coding: utf-8 -*-
"""Fill cross-dataset cells where FedAvg/CC diverged.

The combined jobs ran methods sequentially, so a FedAvg/CC NaN aborted the job
before DAR ran.  Here each method gets its own process and output root.
"""
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

LOGDIR = "results/paperA_cross_selector_logs"
os.makedirs(LOGDIR, exist_ok=True)
ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"

CASES = []
# CIFAR-100 m=3: CC crashed; DAR not reached
for seed in [2026, 2027]:
    for method, tag in [("centered_clipping", "cc"), ("reputation", "dar")]:
        CASES.append((f"cifar100", "m3", "sign_flip", "0,1,2", seed, method, tag))
# Fashion m=3: FedAvg diverged; CC and DAR need separate runs
for seed in [2026, 2027, 2028, 2029, 2030]:
    for method, tag in [("centered_clipping", "cc"), ("reputation", "dar")]:
        CASES.append((f"fashion", "m3", "sign_flip", "0,1,2", seed, method, tag))
# Fashion m=2: FedAvg diverged; DAR not reached
for seed in [2028, 2030]:
    CASES.append((f"fashion", "m2", "sign_flip", "0,1", seed, "reputation", "dar"))

PARTITIONS = {
    'cifar100': 'data/partitions/cifar100_n10_alpha0p3_pool2026_part2027',
    'fashion': 'data/partitions/fashion_n10_alpha0p3_pool2026_part2027',
}


def done(out, method):
    return os.path.exists(os.path.join(out, method, "run_summary.json"))


def run_job(job):
    ds, cell, attack, mal, seed, method, tag = job
    out = f"results/paperA_cross_dataset/{ds}/{cell}_sign_flip/seed{seed}_{attack}_{tag}"
    if done(out, method):
        return f"skip {out}/{method}"
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(LOGDIR, "survival"), exist_ok=True)
    log = os.path.join(LOGDIR, "survival", f"{ds}_{cell}_seed{seed}_{tag}.log")
    cmd = [
        sys.executable, "-m", "experiments.run_baselines",
        "--dataset", ds, "--rounds", "30", "--k", "8",
        "--seed", str(seed), "--attack", attack,
        "--attack-selection", "random",
        "--malicious-clients", mal,
        "--methods", method, "--selector", "random",
        "--clip-factor", "2.0", "--direction-weight", "1.0",
        "--trust-gamma", "1.0",
        "--partition-dir", PARTITIONS[ds], "--output-dir", out,
    ]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    return f"{'done' if done(out, method) else 'FAIL'} {out}/{method} ({dt:.0f}s, rc={p.returncode})"


def main():
    print("jobs", len(CASES), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in CASES]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(CASES)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
