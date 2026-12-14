# -*- coding: utf-8 -*-
"""Run fixed-participation-list controls and the beta=1 EWMA ablation.

Fixed list: all methods use the random selector with the same seed, so the
per-round client list is identical; the aggregator is the only difference.
beta=1: reputation alpha = 1.0 (current-round risk only) vs the default 0.3.
"""
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

PARTS = ["2027", "2031"]
SEEDS = [2026, 2027, 2028, 2029, 2030]
ATTACKS = ["none", "sign_flip"]
BASE = "results/paperA_fixedlist_30r"
LOGDIR = "results/paperA_fixedlist_logs"
os.makedirs(LOGDIR, exist_ok=True)

ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"


def methods_done(out, methods):
    return all(os.path.exists(os.path.join(out, m, "run_summary.json")) for m in methods)


def run_job(job):
    out = job["out"]
    methods = job["methods"].split(",")
    if methods_done(out, methods):
        return f"skip {out}"
    if os.path.exists(out):
        shutil.rmtree(out)
    log = os.path.join(LOGDIR, job["name"].replace("/", "_") + ".log")
    cmd = [
        sys.executable, "-m", "experiments.run_baselines",
        "--rounds", "30", "--k", "8", "--seed", str(job["seed"]),
        "--attack", job["attack"], "--attack-selection", "random",
        "--malicious-clients", "0,1",
        "--methods", job["methods"],
        "--selector", job["selector"],
        "--clip-factor", "2.0",
        "--direction-weight", "1.0",
        "--trust-gamma", "1.0",
        "--partition-dir",
        f"data/partitions/cifar10_n10_alpha0p3_pool2026_part{job['part']}",
        "--output-dir", out,
    ]
    if job.get("alpha") is not None:
        cmd += ["--reputation-alpha", str(job["alpha"])]
    cmd += job.get("extra", [])
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    ok = methods_done(out, methods)
    return f"{'done' if ok else 'FAIL'} {out} ({dt:.0f}s, rc={p.returncode})"


def main():
    jobs = []
    for part in PARTS:
        for seed in SEEDS:
            for attack in ATTACKS:
                base = f"part{part}/seed{seed}_{attack}"
                outdir = os.path.join(BASE, f"part{part}", f"seed{seed}_{attack}")
                jobs.append(dict(name=f"{base}_a03", part=part, seed=seed, attack=attack,
                                 out=outdir + "_a03",
                                 methods="fedavg,norm_clip,centered_clipping,reputation",
                                 selector="random", alpha=None, extra=[]))
                jobs.append(dict(name=f"{base}_a10_fixed", part=part, seed=seed, attack=attack,
                                 out=outdir + "_a10_fixed",
                                 methods="reputation", selector="random", alpha="1.0", extra=[]))
                jobs.append(dict(name=f"{base}_a10_fair", part=part, seed=seed, attack=attack,
                                 out=outdir + "_a10_fair",
                                 methods="reputation", selector="fairness", alpha="1.0",
                                 extra=["--fairness-quota", "1", "--exploration-floor", "0.3"]))
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
