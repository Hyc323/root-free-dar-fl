# -*- coding: utf-8 -*-
"""Aggregate the CIFAR-100 100-round stable-protocol batch (lr=0.02).

Reads results/c100_100r_lr02/part{2026,2027,2028}/{fedavg,norm_clip,reputation}_seed*_{none,sign_flip}/
Prints:
  1) 100-round clean / attacked table (last-5-round mean val accuracy)
  2) damage / gain / recovery per partition
  3) paired tests Ours vs FedAvg and Ours vs NormClip
  4) damage-gain law over the three partition means
  5) stability check: NaN counts, rounds completed
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

SEEDS = [2026, 2027, 2028, 2029, 2030]
PARTS = ["2026", "2027", "2028"]
METHODS = ["reputation", "fedavg", "norm_clip"]
ROOT = "results/c100_100r_lr02"


def run_dir(part, method, seed, attack):
    return os.path.join(ROOT, f"part{part}", f"{method}_seed{seed}_{attack}", method)


def last5(path):
    df = pd.read_csv(os.path.join(path, "round_metrics.csv"))
    if len(df) < 5:
        return float("nan"), len(df)
    return df["val_accuracy"].tail(5).mean() * 100, len(df)


def load():
    rows = []
    for part in PARTS:
        for method in METHODS:
            for seed in SEEDS:
                for attack in ("none", "sign_flip"):
                    p = run_dir(part, method, seed, attack)
                    if os.path.exists(os.path.join(p, "run_summary.json")):
                        acc, nrounds = last5(p)
                        rows.append(dict(part=part, method=method, seed=seed,
                                         attack=attack, acc=acc, rounds=nrounds))
    return pd.DataFrame(rows)


def paired(df, part, method_b, attack="sign_flip"):
    sub = df[(df.part == part) & (df.attack == attack)]
    a = sub[sub.method == "reputation"].set_index("seed")["acc"]
    b = sub[sub.method == method_b].set_index("seed")["acc"]
    common = sorted(set(a.index) & set(b.index))
    a, b = a.loc[common], b.loc[common]
    d = (a - b).values
    if len(d) < 2:
        return d, float("nan"), float("nan")
    t, p = stats.ttest_rel(a, b)
    dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else float("nan")
    return d, p, dz


def main():
    df = load()
    expected = len(PARTS) * len(METHODS) * len(SEEDS) * 2
    print(f"loaded {len(df)} / {expected} runs")
    bad = df[df.rounds < 100]
    if len(bad):
        print("INCOMPLETE RUNS:")
        print(bad.to_string(index=False))

    print("\n=== CIFAR-100 100 rounds, lr=0.02 (mean±sd over seeds) ===")
    hdr = f"{'part':>5} " + " ".join(f"{m[:10]:>10}_{a[:4]:>4}" for m in METHODS for a in ("none", "sign_flip"))
    print(hdr)
    for part in PARTS:
        line = [part]
        for m in METHODS:
            for attack in ("none", "sign_flip"):
                vals = df[(df.part == part) & (df.method == m) &
                          (df.attack == attack)]["acc"].dropna()
                line.append(f"{vals.mean():6.2f}±{vals.std(ddof=1):4.2f}" if len(vals) > 1 else "   --  ")
        print("  ".join(line))

    print("\n=== damage / gain / recovery (partition means) ===")
    print(f"{'part':>5} {'cleanF':>7} {'attF':>7} {'cleanO':>7} {'attO':>7} {'damage':>7} {'gain':>7} {'recov':>7} {'cleanCost':>9}")
    pts = []
    for part in PARTS:
        sub = df[df.part == part]
        cf = sub[(sub.method == "fedavg") & (sub.attack == "none")]["acc"].mean()
        af = sub[(sub.method == "fedavg") & (sub.attack == "sign_flip")]["acc"].mean()
        co = sub[(sub.method == "reputation") & (sub.attack == "none")]["acc"].mean()
        ao = sub[(sub.method == "reputation") & (sub.attack == "sign_flip")]["acc"].mean()
        damage = cf - af
        gain = ao - af
        rec = gain / damage * 100 if damage > 0 else float("nan")
        print(f"{part:>5} {cf:7.2f} {af:7.2f} {co:7.2f} {ao:7.2f} {damage:7.2f} {gain:7.2f} {rec:6.1f}% {co-cf:9.2f}")
        pts.append((damage, gain))

    print("\n=== paired tests (attacked, n=5 seeds) ===")
    for part in PARTS:
        for ref in ("fedavg", "norm_clip"):
            d, p, dz = paired(df, part, ref)
            if np.isnan(p):
                continue
            print(f"part{part} Ours-{ref:8s}: mean {d.mean():+6.2f}  min {d.min():+6.2f}  max {d.max():+6.2f}  p={p:.4f}  dz={dz:+.2f}  wins {int((d>0).sum())}/{len(d)}")

    print("\n=== clean cost (Ours - FedAvg, attack none) ===")
    for part in PARTS:
        d, p, dz = paired(df, part, "fedavg", attack="none")
        if np.isnan(p):
            continue
        print(f"part{part}: mean {d.mean():+6.2f}  p={p:.4f}  dz={dz:+.2f}")

    print("\n=== damage-gain law (3 partition means) ===")
    if len(pts) >= 2:
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        slope, intercept, r, p, se = stats.linregress(x, y)
        print(f"gain = {slope:.3f} * damage + {intercept:.3f}   r={r:.3f}  R2={r*r:.3f}  n={len(x)}")
        for (dam, g) in pts:
            print(f"  damage {dam:6.2f} -> gain {g:6.2f}  (fit {slope*dam+intercept:6.2f})")

    df.to_csv("results/c100_100r_lr02_summary.csv", index=False)
    print("\nwrote results/c100_100r_lr02_summary.csv")


if __name__ == "__main__":
    main()
