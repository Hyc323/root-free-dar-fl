# -*- coding: utf-8 -*-
"""Statistical hardening: paired CIs, partition fixed-effects pooling, Holm."""
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
SEEDS = [2026, 2027, 2028, 2029, 2030]

fixed = pd.read_csv('results_compiled/fixedlist_beta1_rows.csv')
main = pd.read_csv('results_compiled/fixedlist_beta1_main_rows.csv')

def get_fixed(part, attack, method):
    s = fixed[(fixed.part == part) & (fixed.attack == attack) & (fixed.method == method)]
    return s.set_index('seed').acc.reindex(SEEDS)

def get_main(part, attack):
    s = main[(main.part == part) & (main.attack == attack)]
    return s.set_index('seed').acc.reindex(SEEDS)

def paired(diff):
    diff = np.asarray(diff, float)
    n = len(diff)
    mean = diff.mean()
    sd = diff.std(ddof=1)
    se = sd / np.sqrt(n)
    t = mean / se if se > 0 else np.nan
    p = 2 * (1 - stats.t.cdf(abs(t), n - 1)) if n > 1 else np.nan
    lo, hi = stats.t.interval(0.95, n - 1, loc=mean, scale=se)
    return dict(n=n, mean=mean, sd=sd, se=se, ci_lo=lo, ci_hi=hi, p=p)

def fe_pooled(diff, group):
    diff = np.asarray(diff, float)
    group = np.asarray(group)
    levels = sorted(set(group))
    if len(levels) < 2:
        return None
    X = [np.ones(len(diff))] + [ (group == g).astype(float) for g in levels[1:] ]
    X = np.column_stack(X)
    b = np.linalg.lstsq(X, diff, rcond=None)[0]
    resid = diff - X @ b
    df = len(diff) - X.shape[1]
    s2 = resid @ resid / df
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(cov[0, 0])
    t = b[0] / se
    p = 2 * (1 - stats.t.cdf(abs(t), df))
    ci = stats.t.interval(0.95, df, loc=b[0], scale=se)
    return dict(n=len(diff), mean=b[0], se=se, ci_lo=ci[0], ci_hi=ci[1], p=p, df=df)

def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj

rows = []
def add(family, label, part, diff):
    st = paired(diff)
    st.update(family=family, label=label, part=str(part), method='paired')
    rows.append(st)

# Fixed-list primary: DAR alpha=.3 vs CC/FedAvg
for part in [2027, 2031]:
    add('fixed_primary', f'DAR-CC part{part}', part,
        get_fixed(part, 'sign_flip', 'dar_a03') - get_fixed(part, 'sign_flip', 'cc'))
    add('fixed_primary', f'DAR-FedAvg part{part}', part,
        get_fixed(part, 'sign_flip', 'dar_a03') - get_fixed(part, 'sign_flip', 'fedavg'))

# beta=1 fixed vs alpha=.3
for part in [2027, 2031]:
    add('beta1', f'beta1-alpha03 attacked part{part}', part,
        get_fixed(part, 'sign_flip', 'dar_a10_fixed') - get_fixed(part, 'sign_flip', 'dar_a03'))
    add('beta1', f'beta1-alpha03 clean part{part}', part,
        get_fixed(part, 'none', 'dar_a10_fixed') - get_fixed(part, 'none', 'dar_a03'))

# fair beta=1 vs main fair alpha=.3
for part in [2027, 2031]:
    add('beta1', f'fair beta1-alpha03 attacked part{part}', part,
        get_fixed(part, 'sign_flip', 'dar_a10_fair') - get_main(part, 'sign_flip'))
    add('beta1', f'fair beta1-alpha03 clean part{part}', part,
        get_fixed(part, 'none', 'dar_a10_fair') - get_main(part, 'none'))

# Attack sweep m=1,2,3: DAR vs FedAvg/CC
def sweep_paths(m, method, seed):
    if m == 2:
        return f'results/paperA_fixedlist_30r/part2027/seed{seed}_sign_flip_a03/{method}/run_summary.json'
    return f'results/paperA_attack_sweep_30r/part2027/m{m}/seed{seed}_sign_flip/{method}/run_summary.json'

def last5(p):
    import analyze_fixedlist_beta1 as A
    return A.last5(p)

for m in [1, 2, 3]:
    dar = np.array([last5(sweep_paths(m, 'reputation', s)) for s in SEEDS], float)
    fed = np.array([last5(sweep_paths(m, 'fedavg', s)) for s in SEEDS], float)
    cc = np.array([last5(sweep_paths(m, 'centered_clipping', s)) for s in SEEDS], float)
    add('sweep', f'DAR-FedAvg m={m}', 2027, dar - fed)
    add('sweep', f'DAR-CC m={m}', 2027, dar - cc)

# m=2 mitigation variants vs default
def mit_path(tag, seed):
    return f'results/paperA_m2_mitigation/part2027/m2/{tag}/seed{seed}_sign_flip/reputation/run_summary.json'
base = np.array([last5(f'results/paperA_fixedlist_30r/part2027/seed{s}_sign_flip_a03/reputation/run_summary.json') for s in SEEDS], float)
for tag, label in [('floor001', 'floor=.01'), ('dir2', 'dir_weight=2'), ('gamma2', 'gamma=2')]:
    v = np.array([last5(mit_path(tag, s)) for s in SEEDS], float)
    add('mitigation', f'{label} - default', 2027, v - base)

# ALIE
def alie_nocoll(part, m, seed):
    if part == 2027 and m == 3:
        return f'results/paperA_alie/part2027/m3/seed{seed}_alie_dar/reputation/run_summary.json'
    if part == 2027 and m == 2:
        return f'results/paperA_alie/part2027/m2/seed{seed}_alie_dar/reputation/run_summary.json'
    if part == 2031 and m == 2:
        return f'results/paperA_alie/part2031/m2/seed{seed}_alie_dar/reputation/run_summary.json'
    raise ValueError(part, m)

def alie_coll(part, m, seed):
    return f'results/paperA_collusion_test/part{part}/m{m}/seed{seed}_alie/reputation/run_summary.json'

for part, m in [(2027, 3), (2027, 2), (2031, 2)]:
    a = np.array([last5(alie_nocoll(part, m, s)) for s in SEEDS], float)
    b = np.array([last5(alie_coll(part, m, s)) for s in SEEDS], float)
    add('alie', f'ALIE coll-nocoll part{part} m={m}', part, b - a)

# noisy ALIE 0.2
def noisy_path(tag, seed):
    return f'results/paperA_noisy_alie/{tag}/seed{seed}_alie_noise/reputation/run_summary.json'
ctrl = np.array([last5(noisy_path('noise_ctrl', s)) for s in SEEDS], float)
fix = np.array([last5(noisy_path('noise_fix', s)) for s in SEEDS], float)
add('alie', 'noisy ALIE 0.2 coll-ctrl', 2027, fix - ctrl)

# noise 0.3
def n03_path(tag, seed):
    return f'results/paperA_noise03_boundary/{tag}/seed{seed}_alie_noise/reputation/run_summary.json'
ctrl3 = np.array([last5(n03_path('noise03_ctrl', s)) for s in SEEDS], float)
t95 = np.array([last5(n03_path('noise03_t95', s)) for s in SEEDS], float)
t90 = np.array([last5(n03_path('noise03_t90', s)) for s in SEEDS], float)
add('alie', 'noisy ALIE 0.3 t95-ctrl', 2027, t95 - ctrl3)
add('alie', 'noisy ALIE 0.3 t90-ctrl', 2027, t90 - ctrl3)

df = pd.DataFrame(rows)
for fam in df.family.unique():
    idx = df.family == fam
    df.loc[idx, 'p_holm'] = holm(df.loc[idx, 'p'].values)
df.to_csv('results_compiled/paperA_stats_hardening.csv', index=False, encoding='utf-8-sig')

def line(r):
    return (f'| {r.label} | {r.part} | {r.n} | {r.mean:+.2f} | '
            f'[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] | {r.p:.4g} | {r.p_holm:.4g} |')

with open('results_compiled/paperA_stats_hardening.md', 'w', encoding='utf-8') as f:
    f.write('# Statistical hardening\n\n')
    f.write('Paired t 95% CI; Holm within family. Fixed-list pooled effects use '
            'partition fixed effects (df=n_groups subtracted).\n\n')
    f.write('| comparison | partition | n | mean diff | 95% CI | p | p_Holm |\n')
    f.write('|---|---:|---:|---:|---:|---:|---:|\n')
    for fam in ['fixed_primary', 'beta1', 'sweep', 'mitigation', 'alie']:
        sub = df[df.family == fam]
        f.write(f'\n**{fam}**\n\n')
        for r in sub.itertuples():
            f.write(line(r) + '\n')
print(df.round(4).to_string(index=False))
