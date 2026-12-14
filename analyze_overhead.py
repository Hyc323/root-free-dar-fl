# -*- coding: utf-8 -*-
"""Overhead analysis from fixed-list round metrics."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
SEEDS = [2026, 2027, 2028, 2029, 2030]
BASE = 'results/paperA_fixedlist_30r'

def path(part, seed, suffix, method):
    return f'{BASE}/part{part}/seed{seed}_sign_flip{suffix}/{method}/round_metrics.csv'

cases = [
    ('FedAvg', '_a03', 'fedavg'),
    ('NormClip', '_a03', 'norm_clip'),
    ('CC', '_a03', 'centered_clipping'),
    ('DAR a=0.3', '_a03', 'reputation'),
    ('DAR b=1', '_a10_fixed', 'reputation'),
    ('DAR b=1 + fair', '_a10_fair', 'reputation'),
]
rows = []
for part in [2027, 2031]:
    for label, suffix, method in cases:
        agg = []; rnd = []; comm = []
        for seed in SEEDS:
            p = path(part, seed, suffix, method)
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p)
            agg += list(df['aggregation_seconds'].astype(float))
            rnd += list(df['round_seconds'].astype(float))
            comm += list(df['comm_bytes'].astype(float))
        if agg:
            rows.append(dict(part=part, method=label, n_rounds=len(agg),
                             agg_mean=float(np.mean(agg)), agg_median=float(np.median(agg)),
                             agg_sd=float(np.std(agg, ddof=1)),
                             round_mean=float(np.mean(rnd)),
                             comm_mean=float(np.mean(comm))))
df = pd.DataFrame(rows)
df.to_csv('results_compiled/paperA_overhead.csv', index=False, encoding='utf-8-sig')
print(df.round(4).to_string(index=False))

with open('results_compiled/paperA_overhead_analysis.md', 'w', encoding='utf-8') as f:
    f.write('# Overhead analysis\n\n')
    f.write('`aggregation_seconds` measures the aggregator call only; the subsequent '
            '`reputation.update_from_updates` is not included. `round_seconds` includes '
            'local training, aggregation, and evaluation. `comm_bytes` is per round.\n\n')
    f.write('| partition | method | rounds | aggregation mean (s) | median (s) | sd | round mean (s) | comm bytes |\n')
    f.write('|---:|---|---:|---:|---:|---:|---:|---:|\n')
    for r in df.itertuples():
        f.write(f'| {r.part} | {r.method} | {r.n_rounds} | {r.agg_mean:.4f} | '
                f'{r.agg_median:.4f} | {r.agg_sd:.4f} | {r.round_mean:.2f} | {r.comm_mean:.0f} |\n')
    f.write('\n## Relative overhead vs FedAvg (aggregation only)\n\n')
    for part in [2027, 2031]:
        sub = df[df.part == part].set_index('method')
        if 'FedAvg' not in sub.index:
            continue
        base = sub.loc['FedAvg', 'agg_mean']
        f.write(f'### part{part}\n\n')
        f.write('| method | aggregation mean (s) | ratio vs FedAvg |\n')
        f.write('|---|---:|---:|\n')
        for meth in sub.index:
            f.write(f'| {meth} | {sub.loc[meth, "agg_mean"]:.4f} | '
                    f'{sub.loc[meth, "agg_mean"] / base:.2f}x |\n')
        f.write('\n')
    f.write('## Caveat\n\n')
    f.write('- Reputation update (cosine/trust/EWMA) is outside `aggregation_seconds`; '
            'the DAR overhead here is a lower bound.\n')
    f.write('- Communication bytes are identical across methods because the model size '
            'and number of selected clients are the same.\n')
    f.write('- Wall-clock on a shared GPU is noisy; use the median and report the ratio, '
            'not absolute seconds.\n')
