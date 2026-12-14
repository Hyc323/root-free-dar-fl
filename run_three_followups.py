# -*- coding: utf-8 -*-
"""Run the three follow-up experiments:

1. Direction x clip 2x2 ablation at m=3 (part2027), reputation only.
   Default (direction=1, clip=2) already exists in the attack sweep; this adds
   direction=0/clip=2, direction=1/clip=off, direction=0/clip=off, plus clean.
2. m=2 failure-mode mitigation: trust_floor=0.01, direction_weight=2,
   trust_gamma=2, each with 5 seeds.
3. ALIE attack at m=2 and m=3, FedAvg/CC/DAR, 5 seeds.  Methods run in separate
   processes so a numerical failure in one does not block the others.

Every job runs one method, so failures are isolated.  75 method-runs total.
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
LOGDIR = "results/paperA_followups_logs"
os.makedirs(LOGDIR, exist_ok=True)

ENV = os.environ.copy()
ENV["OMP_NUM_THREADS"] = "4"
ENV["MKL_NUM_THREADS"] = "4"
ENV["PYTHONUNBUFFERED"] = "1"

BLOCK = "1e6"


def run_done(out, method):
    return os.path.exists(os.path.join(out, method, "run_summary.json"))


def run_job(job):
    out = job["out"]
    method = job["method"]
    if run_done(out, method):
        return f"skip {out}/{method}"
    mdir = os.path.join(out, method)
    if os.path.exists(mdir):
        shutil.rmtree(mdir)
    log = os.path.join(LOGDIR, job["name"].replace("/", "_") + ".log")
    cmd = [
        sys.executable, "-m", "experiments.run_baselines",
        "--rounds", "30", "--k", "8", "--seed", str(job["seed"]),
        "--attack", job["attack"],
        "--attack-selection", "random",
        "--malicious-clients", job["malicious"],
        "--methods", method,
        "--selector", "random",
        "--clip-factor", job["clip"],
        "--direction-weight", job["direction"],
        "--trust-gamma", job["gamma"],
        "--partition-dir", PARTITION,
        "--output-dir", out,
    ]
    if job.get("strength") is not None:
        cmd += ["--attack-strength", str(job["strength"])]
    if job.get("floor") is not None:
        cmd += ["--trust-floor", str(job["floor"])]
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    ok = run_done(out, method)
    return f"{'done' if ok else 'FAIL'} {out}/{method} ({dt:.0f}s, rc={p.returncode})"


def build_jobs():
    jobs = []

    # 1) direction x clip ablation at m=3
    ab_cfgs = [
        dict(tag="d0_c2", direction="0.0", clip="2.0"),
        dict(tag="d1_coff", direction="1.0", clip=BLOCK),
        dict(tag="d0_coff", direction="0.0", clip=BLOCK),
    ]
    for cfg in ab_cfgs:
        for seed in SEEDS:
            for attack in ["none", "sign_flip"]:
                out = (f"results/paperA_component_ablation/part{PART}/m3/"
                       f"{cfg['tag']}/seed{seed}_{attack}")
                jobs.append(dict(
                    name=f"ablation/m3/{cfg['tag']}/seed{seed}_{attack}",
                    seed=seed, attack=attack, malicious="0,1,2",
                    method="reputation", out=out,
                    clip=cfg["clip"], direction=cfg["direction"],
                    gamma="1.0", strength=None, floor=None))

    # 2) m=2 failure-mode mitigation
    mit_cfgs = [
        dict(tag="floor001", floor="0.01", direction="1.0", gamma="1.0"),
        dict(tag="dir2", floor=None, direction="2.0", gamma="1.0"),
        dict(tag="gamma2", floor=None, direction="1.0", gamma="2.0"),
    ]
    for cfg in mit_cfgs:
        for seed in SEEDS:
            out = (f"results/paperA_m2_mitigation/part{PART}/m2/"
                   f"{cfg['tag']}/seed{seed}_sign_flip")
            jobs.append(dict(
                name=f"mitigation/m2/{cfg['tag']}/seed{seed}",
                seed=seed, attack="sign_flip", malicious="0,1",
                method="reputation", out=out,
                clip="2.0", direction=cfg["direction"],
                gamma=cfg["gamma"], strength=None, floor=cfg["floor"]))

    # 3) ALIE at m=2 and m=3, each method separately
    for m in [2, 3]:
        clients = ",".join(str(i) for i in range(m))
        for seed in SEEDS:
            for method in ["fedavg", "centered_clipping", "reputation"]:
                out = f"results/paperA_alie/part{PART}/m{m}/seed{seed}_alie"
                jobs.append(dict(
                    name=f"alie/m{m}/seed{seed}/{method}",
                    seed=seed, attack="alie", malicious=clients,
                    method=method, out=out,
                    clip="2.0", direction="1.0", gamma="1.0",
                    strength="1.5", floor=None))
    return jobs


def main():
    jobs = build_jobs()
    print("jobs", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(futs)}] {fut.result()}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
