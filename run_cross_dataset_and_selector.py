# -*- coding: utf-8 -*-
"""Cross-dataset attack checks + selector ablation.

Cross-dataset (CIFAR-100 30r, Fashion-MNIST), part2027, 5 seeds:
  - clean: FedAvg + DAR
  - m=3 sign_flip: FedAvg + CC + DAR
  - m=2 sign_flip: FedAvg + DAR
  - m=3 ALIE: DAR without collusion and DAR + collusion (threshold 0.90)

Selector ablation (CIFAR-10 part2027, m=2, 5 seeds):
  - DAR with reputation selector, clean and sign_flip

Total 100 method-runs.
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
LOGDIR = "results/paperA_cross_selector_logs"
os.makedirs(LOGDIR, exist_ok=True)
ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"

DATASETS = [
    ("cifar100", "data/partitions/cifar100_n10_alpha0p3_pool2026_part2027"),
    ("fashion", "data/partitions/fashion_n10_alpha0p3_pool2026_part2027"),
]


def methods_done(out, methods):
    return all(os.path.exists(os.path.join(out, m, "run_summary.json"))
               for m in methods.split(","))


def run_job(job):
    out = job["out"]
    if methods_done(out, job["methods"]):
        return f"skip {out}"
    if os.path.exists(out):
        shutil.rmtree(out)
    log = os.path.join(LOGDIR, job["name"].replace("/", "_") + ".log")
    cmd = [
        sys.executable, "-m", "experiments.run_baselines",
        "--dataset", job["dataset"],
        "--rounds", "30", "--k", "8", "--seed", str(job["seed"]),
        "--attack", job["attack"],
        "--attack-selection", "random",
        "--malicious-clients", job["malicious"],
        "--methods", job["methods"], "--selector", job["selector"],
        "--clip-factor", "2.0", "--direction-weight", "1.0",
        "--trust-gamma", "1.0",
        "--partition-dir", job["partition"], "--output-dir", out,
    ]
    if job.get("strength") is not None:
        cmd += ["--attack-strength", str(job["strength"])]
    if job.get("collusion") is not None:
        cmd += ["--collusion-weight", str(job["collusion"]),
                "--collusion-threshold", "0.90"]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    ok = methods_done(out, job["methods"])
    return f"{'done' if ok else 'FAIL'} {out} ({dt:.0f}s, rc={p.returncode})"


def main():
    jobs = []
    for ds, part in DATASETS:
        base = f"results/paperA_cross_dataset/{ds}"
        for seed in SEEDS:
            jobs.append(dict(name=f"xdata/{ds}/clean/seed{seed}",
                             dataset=ds, partition=part, seed=seed,
                             attack="none", malicious="0,1,2",
                             methods="fedavg,reputation", selector="random",
                             strength=None, collusion=None,
                             out=f"{base}/clean/seed{seed}_none"))
            jobs.append(dict(name=f"xdata/{ds}/m3_sign/seed{seed}",
                             dataset=ds, partition=part, seed=seed,
                             attack="sign_flip", malicious="0,1,2",
                             methods="fedavg,centered_clipping,reputation",
                             selector="random", strength=None, collusion=None,
                             out=f"{base}/m3_sign_flip/seed{seed}_sign_flip"))
            jobs.append(dict(name=f"xdata/{ds}/m2_sign/seed{seed}",
                             dataset=ds, partition=part, seed=seed,
                             attack="sign_flip", malicious="0,1",
                             methods="fedavg,reputation", selector="random",
                             strength=None, collusion=None,
                             out=f"{base}/m2_sign_flip/seed{seed}_sign_flip"))
            jobs.append(dict(name=f"xdata/{ds}/m3_alie_nocoll/seed{seed}",
                             dataset=ds, partition=part, seed=seed,
                             attack="alie", malicious="0,1,2",
                             methods="reputation", selector="random",
                             strength=1.5, collusion=0.0,
                             out=f"{base}/m3_alie_nocoll/seed{seed}_alie"))
            jobs.append(dict(name=f"xdata/{ds}/m3_alie_coll/seed{seed}",
                             dataset=ds, partition=part, seed=seed,
                             attack="alie", malicious="0,1,2",
                             methods="reputation", selector="random",
                             strength=1.5, collusion=1.0,
                             out=f"{base}/m3_alie_coll/seed{seed}_alie"))

    # Selector ablation at m=2 (CIFAR-10 part2027), reputation selector.
    part = "data/partitions/cifar10_n10_alpha0p3_pool2026_part2027"
    for seed in SEEDS:
        for attack in ["none", "sign_flip"]:
            jobs.append(dict(name=f"selector/m2/{attack}/seed{seed}",
                             dataset="cifar10", partition=part, seed=seed,
                             attack=attack, malicious="0,1",
                             methods="reputation", selector="reputation",
                             strength=None, collusion=None,
                             out=("results/paperA_selector_ablation/part2027/m2/"
                                  f"reputation_selector/seed{seed}_{attack}")))

    print("jobs", len(jobs), "runs", sum(len(j["methods"].split(",")) for j in jobs),
          flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
