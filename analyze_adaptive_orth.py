# -*- coding: utf-8 -*-
"""Summarize the adaptive orthogonal-base ALIE experiment."""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

PART = "2027"
SEEDS = [2026, 2027, 2028, 2029, 2030]
BASE = f"results/paperA_adaptive_orth/part{PART}/m3"


def last5(path):
    df = pd.read_csv(path)
    return float(df["val_accuracy"].tail(5).mean() * 100), df


def max_collusion(df):
    vals = []
    for text in df["collusion_scores"].dropna().astype(str):
        for match in re.findall(r":([0-9.]+)", text):
            vals.append(float(match))
    return max(vals) if vals else float("nan")


def attacker_weight(df, ids=(0, 1, 2)):
    vals = []
    for text in df["client_weights"].tail(5).dropna().astype(str):
        total = 0.0
        for cid, weight in re.findall(r"(\d+):([0-9.]+)", text):
            if int(cid) in ids:
                total += float(weight)
        vals.append(total)
    return float(np.mean(vals) * 100) if vals else float("nan")


rows = []
for seed in SEEDS:
    for method, cw in [("fedavg", 0.0), ("reputation", 0.0), ("reputation", 1.0)]:
        tag = f"seed{seed}_{method}_cw{cw}"
        path = f"{BASE}/{tag}/{method}/round_metrics.csv"
        if not os.path.exists(path):
            print("MISSING", path)
            continue
        acc, df = last5(path)
        rows.append(dict(seed=seed, method=method, cw=cw, acc=acc,
                         max_cos=max_collusion(df),
                         atk_weight=attacker_weight(df)))
print(pd.DataFrame(rows).to_string(index=False))

piv = {r["seed"]: r for r in rows}
for seed in SEEDS:
    a = piv.get(seed)
    if not a:
        continue
print("\nsummary")
for method, cw in [("fedavg", 0.0), ("reputation", 0.0), ("reputation", 1.0)]:
    vals = [r["acc"] for r in rows if r["method"] == method and r["cw"] == cw]
    print(method, cw, "mean", np.mean(vals), "sd", np.std(vals, ddof=1),
          "n", len(vals))
noc = [r["acc"] for r in rows if r["method"] == "reputation" and r["cw"] == 0.0]
col = [r["acc"] for r in rows if r["method"] == "reputation" and r["cw"] == 1.0]
fed = [r["acc"] for r in rows if r["method"] == "fedavg"]
print("coll - noc per seed", np.array(col) - np.array(noc))
print("dar - fedavg per seed", np.array(noc) - np.array(fed))
print("max cos", max(r["max_cos"] for r in rows))
print("attacker weight noc", [r["atk_weight"] for r in rows
                              if r["method"] == "reputation" and r["cw"] == 0.0])
print("attacker weight coll", [r["atk_weight"] for r in rows
                               if r["method"] == "reputation" and r["cw"] == 1.0])
