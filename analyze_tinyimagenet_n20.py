# -*- coding: utf-8 -*-
"""Summarize the 20-client TinyImageNet-200 ResNet-18 check (5 seeds).

Reads the last-five-round mean validation accuracy from run directories under
``results/paperA_tinyimagenet_n20/`` (clean, sign flip) and
``results/paperA_tinyimagenet_alie/`` (ALIE).  Prints per-seed accuracy, means,
and paired t-tests.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

SEEDS = [2026, 2027, 2028, 2029, 2030]
MAIN_METHODS = ["fedavg", "centered_clipping", "reputation"]
ALIE_CASES = [("fedavg", 0.0), ("centered_clipping", 0.0),
              ("reputation", 0.0), ("reputation", 1.0)]


def last5(path):
    df = pd.read_csv(path)
    return float(df["val_accuracy"].tail(5).mean() * 100)


def find_round_metrics(root):
    """Return the single round_metrics.csv under a run directory."""
    matches = sorted(glob.glob(os.path.join(root, "**", "round_metrics.csv"),
                               recursive=True))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected one round_metrics.csv under {root}, found {len(matches)}")
    return matches[0]


def load_rows(results_root):
    base_main = os.path.join(results_root, "paperA_tinyimagenet_n20")
    base_alie = os.path.join(results_root, "paperA_tinyimagenet_alie")
    rows = []
    for cond in ["none", "sign_flip"]:
        for seed in SEEDS:
            for method in MAIN_METHODS:
                run_dir = os.path.join(
                    base_main, cond, f"seed{seed}_{cond}", method)
                rows.append(dict(condition=cond, seed=seed, method=method,
                                 accuracy=last5(find_round_metrics(run_dir))))
    for seed in SEEDS:
        for method, cw in ALIE_CASES:
            label = "reputation_collusion" if (method == "reputation" and cw > 0) else method
            run_dir = os.path.join(
                base_alie, f"seed{seed}_{method}_cw{cw}", method)
            rows.append(dict(condition="alie", seed=seed, method=label,
                             accuracy=last5(find_round_metrics(run_dir))))
    return pd.DataFrame(rows)


def report_pairs(pivot, condition, a, b):
    if (condition, a) not in pivot.columns or (condition, b) not in pivot.columns:
        return
    diff = (pivot[(condition, a)] - pivot[(condition, b)]).dropna()
    t, p = stats.ttest_1samp(diff, 0)
    n = len(diff)
    half = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
    print(f"{condition:9s} {a} - {b}: mean {diff.mean():+.2f} "
          f"95% CI [{diff.mean() - half:+.2f}, {diff.mean() + half:+.2f}] "
          f"p={p:.4g} (n={n})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default="results",
                        help="results directory containing the TinyImageNet batches")
    parser.add_argument("--csv", default=None,
                        help="optional path to write the per-seed table as CSV")
    args = parser.parse_args()

    df = load_rows(args.results_root)
    print(df.to_string(index=False))
    print("\nMean accuracy (%)")
    print(df.groupby(["condition", "method"])["accuracy"]
          .agg(["mean", "std", "count"]).round(2).to_string())
    if args.csv:
        wide = df.pivot_table(index=["condition", "seed"],
                              columns="method", values="accuracy").round(4)
        wide.to_csv(args.csv)

    pivot = df.pivot_table(index="seed", columns=["condition", "method"],
                           values="accuracy")
    print("\nPaired differences")
    for condition in ["none", "sign_flip"]:
        report_pairs(pivot, condition, "reputation", "centered_clipping")
        report_pairs(pivot, condition, "reputation", "fedavg")
        report_pairs(pivot, condition, "centered_clipping", "fedavg")
    report_pairs(pivot, "alie", "reputation_collusion", "centered_clipping")
    report_pairs(pivot, "alie", "reputation_collusion", "reputation")
    report_pairs(pivot, "alie", "reputation", "centered_clipping")
    report_pairs(pivot, "alie", "centered_clipping", "fedavg")


if __name__ == "__main__":
    main()
