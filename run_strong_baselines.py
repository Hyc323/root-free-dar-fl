# -*- coding: utf-8 -*-
"""Stronger Byzantine baselines: Multi-Krum, Median, Trimmed Mean.

Cells (5 seeds each):
  - part2027 m=2 sign_flip
  - part2027 m=3 sign_flip
  - part2027 m=3 ALIE
  - part2031 m=2 sign_flip (high exposure)
  - part2027 m=3 clean (for clean-accuracy reference)

Each method runs in its own process/output root so a NaN in one does not block
the others.  Krum f=2 is the maximum valid for k=8 (n >= 2f+3).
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
LOGDIR = "results/paperA_strong_baseline_logs"
os.makedirs(LOGDIR, exist_ok=True)
ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"

PARTITIONS = {
    '2027': 'data/partitions/cifar10_n10_alpha0p3_pool2026_part2027',
    '2031': 'data/partitions/cifar10_n10_alpha0p3_pool2026_part2031',
}

CELLS = [
    ('p2027_m2_sign', '2027', 'sign_flip', '0,1', None),
    ('p2027_m3_sign', '2027', 'sign_flip', '0,1,2', None),
    ('p2027_m3_alie', '2027', 'alie', '0,1,2', '1.5'),
    ('p2031_m2_sign', '2031', 'sign_flip', '0,1', None),
    ('p2027_m3_clean', '2027', 'none', '0,1,2', None),
    ('p2031_m2_clean', '2031', 'none', '0,1', None),
]
METHODS = [('multi_krum', 'mk'), ('median', 'med'), ('trimmed_mean', 'tm')]


def done(out, method):
    return os.path.exists(os.path.join(out, method, "run_summary.json"))


def run_job(job):
    out, method = job["out"], job["method"]
    if done(out, method):
        return f"skip {out}/{method}"
    if os.path.exists(out):
        shutil.rmtree(out)
    log = os.path.join(LOGDIR, job["name"].replace("/", "_") + ".log")
    cmd = [
        sys.executable, "-m", "experiments.run_baselines",
        "--rounds", "30", "--k", "8", "--seed", str(job["seed"]),
        "--attack", job["attack"],
        "--attack-selection", "random",
        "--malicious-clients", job["malicious"],
        "--methods", method, "--selector", "random",
        "--krum-f", "2",
        "--partition-dir", PARTITIONS[job["part"]],
        "--output-dir", out,
    ]
    if job["strength"] is not None:
        cmd += ["--attack-strength", job["strength"]]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    return f"{'done' if done(out, method) else 'FAIL'} {out}/{method} ({dt:.0f}s, rc={p.returncode})"


def main():
    jobs = []
    for cell, part, attack, mal, strength in CELLS:
        for seed in SEEDS:
            for method, tag in METHODS:
                out = f"results/paperA_strong_baselines/{cell}/seed{seed}_{attack}_{tag}"
                jobs.append(dict(name=f"strong/{cell}/seed{seed}/{method}",
                                 part=part, attack=attack, malicious=mal,
                                 strength=strength, seed=seed,
                                 method=method, out=out))
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
