# -*- coding: utf-8 -*-
"""Analyze fixed-list controls and the beta=1 EWMA ablation."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(ROOT, "results", "paperA_fixedlist_30r")
PARTS = ["2027", "2031"]
SEEDS = [2026, 2027, 2028, 2029, 2030]
ATTACKS = ["none", "sign_flip"]


def last5(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(os.path.join(os.path.dirname(path), "round_metrics.csv"))
    if len(df) < 5:
        return None
    return float(df["val_accuracy"].tail(5).mean() * 100)


def selected(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(os.path.join(os.path.dirname(path), "round_metrics.csv"))
    return tuple(df["selected_clients"].tolist())


def path(part, seed, attack, suffix, method):
    return os.path.join(BASE, f"part{part}", f"seed{seed}_{attack}{suffix}", method,
                        "run_summary.json")



def parse_weights(value):
    out = {}
    if not isinstance(value, str) or not value:
        return out
    for item in value.split(';'):
        if ':' not in item:
            continue
        cid, w = item.split(':', 1)
        try:
            out[int(cid)] = float(w)
        except ValueError:
            pass
    return out


def attacker_weight_share(path, ids=(0, 1), tail=10):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(os.path.join(os.path.dirname(path), "round_metrics.csv"))
    if len(df) == 0:
        return None
    vals = []
    for value in df["client_weights"].tail(tail):
        w = parse_weights(value)
        tot = sum(w.values())
        if tot <= 0:
            continue
        vals.append(100.0 * sum(w.get(i, 0.0) for i in ids) / tot)
    return float(np.mean(vals)) if vals else None

def main():
    rows = []
    mismatches = []
    for part in PARTS:
        for seed in SEEDS:
            for attack in ATTACKS:
                # fixed list: a03 methods + a10_fixed reputation
                lists = {}
                for method in ["fedavg", "norm_clip", "centered_clipping", "reputation"]:
                    lists[method] = selected(path(part, seed, attack, "_a03", method))
                lists["reputation_beta1"] = selected(path(part, seed, attack, "_a10_fixed", "reputation"))
                ref = lists["fedavg"]
                for name, val in lists.items():
                    if val is not None and ref is not None and val != ref:
                        mismatches.append((part, seed, attack, name))
                for method, suffix, label in [
                    ("fedavg", "_a03", "fedavg"),
                    ("norm_clip", "_a03", "norm_clip"),
                    ("centered_clipping", "_a03", "cc"),
                    ("reputation", "_a03", "dar_a03"),
                    ("reputation", "_a10_fixed", "dar_a10_fixed"),
                    ("reputation", "_a10_fair", "dar_a10_fair"),
                ]:
                    v = last5(path(part, seed, attack, suffix, method))
                    if v is not None:
                        rows.append(dict(part=part, seed=seed, attack=attack,
                                         method=label, acc=v))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "fixedlist_beta1_rows.csv"), index=False, encoding="utf-8-sig")
    print("rows", len(df), "mismatches", len(mismatches))
    if mismatches:
        print("MISMATCH", mismatches[:10])

    # main fairness alpha=0.3 for comparison
    main_rows = []
    for part in PARTS:
        for seed in SEEDS:
            for attack in ["none", "sign_flip"]:
                p = os.path.join(ROOT, "results", "paperA_clip2_30r_20261129",
                                 f"part{part}", f"seed{seed}_{attack}", "reputation",
                                 "run_summary.json")
                v = last5(p)
                if v is not None:
                    main_rows.append(dict(part=part, seed=seed, attack=attack,
                                          method="dar_a03_fair_main", acc=v))
    mdf = pd.DataFrame(main_rows)
    mdf.to_csv(os.path.join(ROOT, "fixedlist_beta1_main_rows.csv"), index=False, encoding="utf-8-sig")

    print("\n=== fixed-list clean/attack means (5 seeds) ===")
    for part in PARTS:
        print("part", part)
        for method in ["fedavg", "norm_clip", "cc", "dar_a03", "dar_a10_fixed"]:
            sub = df[(df.part == part) & (df.method == method)]
            if len(sub) == 0:
                continue
            c = sub[sub.attack == "none"].acc
            a = sub[sub.attack == "sign_flip"].acc
            print(f"  {method:14s} clean {c.mean():5.2f}  attack {a.mean():5.2f}  n={len(a)}")

    print("\n=== paired differences on attacked accuracy (5 seeds) ===")
    for part in PARTS:
        sub = df[(df.part == part) & (df.attack == "sign_flip")]
        piv = sub.pivot_table(index="seed", columns="method", values="acc")
        for a, b in [("dar_a03", "cc"), ("dar_a03", "fedavg"),
                     ("dar_a10_fixed", "dar_a03"), ("dar_a10_fair", "dar_a03_fair_main")]:
            if a in piv and b in piv:
                d = (piv[a] - piv[b]).dropna()
                if len(d) >= 2:
                    t, p = stats.ttest_rel(piv[a].loc[d.index], piv[b].loc[d.index])
                    print(f"  {part} {a} - {b}: mean {d.mean():+.2f} "
                          f"sd {d.std(ddof=1):.2f} p={p:.3g} n={len(d)}")

    out = {"rows": len(df), "mismatches": mismatches}
    with open(os.path.join(ROOT, "fixedlist_beta1_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("wrote fixedlist_beta1_rows.csv, fixedlist_beta1_main_rows.csv")


if __name__ == "__main__":
    main()
