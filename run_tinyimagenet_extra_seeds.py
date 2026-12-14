# -*- coding: utf-8 -*-
"""Add seeds 2029 and 2030 to the 20-client TinyImageNet ResNet-18 check.

20 runs: sign-flip/clean (3 methods x 2 conditions x 2 seeds) plus
ALIE (4 method/collusion settings x 2 seeds).
"""
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

SEEDS = [2029, 2030]
PARTITION = "data/partitions/tinyimagenet_n20_alpha0.3_pool2026_part2027"
OUT_MAIN = "results/paperA_tinyimagenet_n20"
OUT_ALIE = "results/paperA_tinyimagenet_alie"
LOGDIR = "results/paperA_tinyimagenet_extra_logs"
os.makedirs(LOGDIR, exist_ok=True)

ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"

JOBS = []
for seed in SEEDS:
    for attack in ["none", "sign_flip"]:
        for method in ["fedavg", "centered_clipping", "reputation"]:
            out = f"{OUT_MAIN}/{attack}/seed{seed}_{attack}/{method}"
            JOBS.append(dict(kind="main", seed=seed, attack=attack, method=method,
                             collusion=0.0, out=out,
                             log=f"main_seed{seed}_{attack}_{method}.log"))
    for method, cw in [("fedavg", 0.0), ("centered_clipping", 0.0),
                       ("reputation", 0.0), ("reputation", 1.0)]:
        out = f"{OUT_ALIE}/seed{seed}_{method}_cw{cw}/{method}"
        JOBS.append(dict(kind="alie", seed=seed, attack="alie", method=method,
                         collusion=cw, out=out,
                         log=f"alie_seed{seed}_{method}_cw{cw}.log"))


def done(path, method):
    return os.path.exists(os.path.join(path, method, "run_summary.json"))


def run_job(job):
    out = job["out"]
    if done(out, job["method"]):
        return f"skip {out}"
    if os.path.exists(out):
        shutil.rmtree(out)
    log = os.path.join(LOGDIR, job["log"])
    cmd = [
        sys.executable, "-m", "experiments.run_baselines",
        "--dataset", "tinyimagenet", "--model", "resnet18",
        "--rounds", "30", "--k", "16", "--seed", str(job["seed"]),
        "--attack", job["attack"],
        "--attack-selection", "random", "--malicious-clients", "0,1,2,3",
        "--methods", job["method"], "--selector", "random",
        "--clip-factor", "2.0", "--direction-weight", "1.0",
        "--trust-gamma", "1.0", "--learning-rate", "0.05",
        "--collusion-weight", str(job["collusion"]),
        "--collusion-threshold", "0.90",
        "--partition-dir", PARTITION, "--output-dir", out,
    ]
    if job["attack"] == "alie":
        cmd += ["--attack-strength", "1.5"]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    ok = done(out, job["method"])
    return f"{'done' if ok else 'FAIL'} {out} ({time.time()-t0:.0f}s, rc={p.returncode})"


def main():
    print("jobs", len(JOBS), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in JOBS]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
