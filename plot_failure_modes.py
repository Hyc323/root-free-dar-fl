# -*- coding: utf-8 -*-
"""Publication-style failure-mode figures."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
OUT = 'results'
os.makedirs(OUT, exist_ok=True)

# Okabe-Ito colorblind-safe palette
BLUE = '#0072B2'
VERM = '#D55E00'
GREEN = '#009E73'
ORANGE = '#E69F00'
GRAY = '#666666'

plt.rcParams.update({
    'font.size': 8,
    'axes.titlesize': 9,
    'axes.labelsize': 8,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.color': '#DDDDDD',
    'grid.linewidth': 0.6,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# ---------------------------------------------------------------- regime
fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.15), constrained_layout=True)

# (a) gain vs attacker aggregate weight
ax = axes[0]
pts = [
    (2.86, 1.38, 'm=1', 's', 'none'),
    (8.30, -0.80, 'm=2', 'o', BLUE),
    (21.97, 3.79, 'm=3', '^', BLUE),
    (28.50, 13.54, '2031', 'D', ORANGE),
]
for x, y, label, marker, color in pts:
    ax.scatter([x], [y], s=42, marker=marker, facecolor=color,
               edgecolor=BLUE, linewidth=1.0, zorder=3)
    dx, dy = 1.0, 0.8
    if label == 'm=2':
        dx, dy = 0.8, -1.8
    if label == '2031':
        dx, dy = -3.5, 1.0
    ax.annotate(label, (x, y), xytext=(x + dx, y + dy), fontsize=9,
                color='#333333')
ax.axhline(0, color=GRAY, linewidth=0.8, linestyle='--')
ax.set_xlabel('Attacker weight (%)')
ax.set_ylabel('Gain over CC (pp)')
ax.set_title('(a) Gain vs attack exposure')
ax.set_xlim(0, 31)
ax.set_ylim(-3.0, 16.0)

# (b) gain vs realized suppression
ax = axes[1]
pts = [
    (2.01, 1.38, 'm=1', 's', 'none'),
    (1.34, -0.80, 'm=2', 'o', BLUE),
    (9.25, 3.79, 'm=3', '^', BLUE),
    (15.50, 13.54, '2031', 'D', ORANGE),
]
for x, y, label, marker, color in pts:
    ax.scatter([x], [y], s=42, marker=marker, facecolor=color,
               edgecolor=BLUE, linewidth=1.0, zorder=3)
    dx, dy = 0.35, 0.7
    if label == 'm=2':
        dx, dy = 0.35, -1.8
    if label == '2031':
        dx, dy = -2.2, 0.8
    ax.annotate(label, (x, y), xytext=(x + dx, y + dy), fontsize=9,
                color='#333333')
ax.axhline(0, color=GRAY, linewidth=0.8, linestyle='--')
ax.set_xlabel('Suppression S (pp)')
ax.set_ylabel('Gain over CC (pp)')
ax.set_title('(b) Gain vs suppression')
ax.set_xlim(0, 17)
ax.set_ylim(-3.0, 16.0)

for _ax in axes:
    _ax.tick_params(labelsize=9)
    _ax.xaxis.label.set_size(10)
    _ax.yaxis.label.set_size(10)
    _ax.title.set_size(10.5)

fig.savefig(os.path.join(OUT, 'fig_regime.png'))
plt.close(fig)

# ---------------------------------------------------------------- m=2 trust
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4), constrained_layout=True)
ms = ['m=1', 'm=2', 'm=3']
attacker = {
    'trust': [0.156, 0.513, 0.438],
    'risk': [0.847, 0.480, 0.576],
    'cosine': [0.029, 0.140, 0.065],
}
honest = {
    'trust': [0.617, 0.595, 0.679],
    'risk': [0.367, 0.381, 0.285],
    'cosine': [0.269, 0.247, 0.242],
}
titles = {'trust': '(a) Trust score', 'risk': '(b) Risk score',
          'cosine': '(c) Direction cosine'}
ylims = {'trust': (0, 0.8), 'risk': (0, 1.0), 'cosine': (0, 0.35)}
for ax, key in zip(axes, ['trust', 'risk', 'cosine']):
    x = np.arange(len(ms))
    w = 0.36
    ax.bar(x - w/2, attacker[key], w, color=VERM, label='Attackers',
           edgecolor='white', linewidth=0.5)
    ax.bar(x + w/2, honest[key], w, color=BLUE, label='Honest',
           edgecolor='white', linewidth=0.5)
    for i, (a, h) in enumerate(zip(attacker[key], honest[key])):
        ax.text(i - w/2, a + 0.015 * ylims[key][1], f'{a:.2f}',
                ha='center', va='bottom', fontsize=6.5, color='#333333')
        ax.text(i + w/2, h + 0.015 * ylims[key][1], f'{h:.2f}',
                ha='center', va='bottom', fontsize=6.5, color='#333333')
    ax.set_xticks(x)
    ax.set_xticklabels(ms)
    ax.set_ylim(*ylims[key])
    ax.set_title(titles[key])
    ax.grid(axis='y')
axes[0].set_ylabel('Score')
axes[0].legend(frameon=False, loc='upper left')
fig.savefig(os.path.join(OUT, 'fig_m2_trust.png'))
plt.close(fig)

# ---------------------------------------------------------------- ALIE boundary
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), constrained_layout=True)
ax = axes[0]
noise = [0.2, 0.3]
ax.plot(noise, [46.61, 46.89], marker='o', color=GRAY, linewidth=1.6,
        markersize=5, label='No defense')
ax.plot(noise, [51.48, 46.89], marker='s', color=BLUE, linewidth=1.6,
        markersize=5, label=r'$\tau=0.95$')
ax.plot([0.3], [51.45], marker='^', color=GREEN, linestyle='None',
        markersize=6, label=r'$\tau=0.90$')
ax.axhline(50.72, color=ORANGE, linewidth=1.0, linestyle='--',
           label='Clean')
ax.set_xlabel('ALIE noise scale $\\sigma$')
ax.set_ylabel('Last-5 accuracy (%)')
ax.set_title('(a) Accuracy vs noise')
ax.set_xticks([0.2, 0.3])
ax.set_xlim(0.17, 0.33)
ax.set_ylim(45, 53)
ax.legend(frameon=False, loc='lower left', ncol=2)

ax = axes[1]
sig = np.linspace(0.1, 0.5, 200)
cos = 1.0 / (1.0 + sig ** 2)
ax.plot(sig, cos, color=BLUE, linewidth=1.6)
ax.axhline(0.95, color=GRAY, linewidth=0.9, linestyle='--')
ax.axhline(0.90, color=GRAY, linewidth=0.9, linestyle=':')
for s, label in [(0.2, '0.961'), (0.3, '0.917'), (0.4, '0.862')]:
    ax.axvline(s, color='#CCCCCC', linewidth=0.8, zorder=0)
    ax.annotate(label, (s, 1/(1+s*s)), xytext=(s+0.012, 1/(1+s*s)+0.012),
                fontsize=6.5, color='#333333')
ax.text(0.505, 0.952, r'$\tau=0.95$', ha='right', va='bottom', fontsize=7)
ax.text(0.505, 0.902, r'$\tau=0.90$', ha='right', va='bottom', fontsize=7)
ax.set_xlabel('ALIE noise scale $\\sigma$')
ax.set_ylabel('Pairwise cosine')
ax.set_title('(b) Detection boundary')
ax.set_xlim(0.1, 0.5)
ax.set_ylim(0.78, 1.0)

fig.savefig(os.path.join(OUT, 'fig_alie_boundary.png'))
plt.close(fig)

# ---------------------------------------------------------------- m=4 survival
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), constrained_layout=True)
ax = axes[0]
curves = []
for seed in [2026, 2027, 2028, 2029, 2030]:
    p = (f'results/paperA_attack_sweep_30r/part2027/m4/'
         f'seed{seed}_sign_flip/reputation/reputation/round_metrics.csv')
    df = pd.read_csv(p)
    y = df['val_accuracy'].values * 100
    ax.plot(df['round'], y, color=BLUE, linewidth=0.8, alpha=0.35)
    curves.append(y)
mean = np.mean(np.vstack(curves), axis=0)
ax.plot(np.arange(1, len(mean) + 1), mean, color=BLUE, linewidth=2.0,
        label='DAR-FL mean')
ax.axhline(50.74, color=ORANGE, linewidth=1.0, linestyle='--', label='Clean')
ax.axvline(15, color=GRAY, linewidth=0.9, linestyle=':')
ax.text(15.7, 46, 'FedAvg/CC\nNaN at round 15', fontsize=6.5, color=GRAY)
ax.set_xlabel('Round')
ax.set_ylabel('Accuracy (%)')
ax.set_title('(a) DAR-FL survives m=4')
ax.set_xlim(1, 30)
ax.set_ylim(8, 55)
ax.legend(frameon=False, loc='lower right')

ax = axes[1]
methods = ['FedAvg', 'CC', 'DAR-FL']
rounds = [14, 15, 30]
colors = [GRAY, GRAY, BLUE]
ypos = np.arange(len(methods))
ax.barh(ypos, rounds, color=colors, height=0.55, edgecolor='white')
for y, r, m in zip(ypos, rounds, methods):
    label = f'{r} rounds' if r < 30 else '30 rounds, 42.60%'
    ax.text(r + 0.4, y, label, va='center', fontsize=7, color='#333333')
ax.set_yticks(ypos)
ax.set_yticklabels(methods)
ax.set_xlabel('Rounds completed')
ax.set_title('(b) Survival under m=4')
ax.set_xlim(0, 36)
ax.grid(axis='x')

fig.savefig(os.path.join(OUT, 'fig_m4_survival.png'))
plt.close(fig)
print('wrote', os.path.join(OUT, 'fig_regime.png'),
      os.path.join(OUT, 'fig_m2_trust.png'),
      os.path.join(OUT, 'fig_alie_boundary.png'),
      os.path.join(OUT, 'fig_m4_survival.png'))
