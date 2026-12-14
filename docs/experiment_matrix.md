# Experiment matrix: manuscript items → scripts → result roots

Run all commands from the repository root. Result roots under `results/` are not committed; regenerate them with the listed runners. Small compiled snapshots live in `results_compiled/`.

## Main manuscript

| Manuscript item | Runner(s) | Result root / compiled file |
|---|---|---|
| Table II — fixed-participation regime results | `run_fixedlist_beta1.py`, `run_attack_sweep.py`, `run_attack_sweep_m4.py` | `results/paperA_fixedlist_30r/`, `results/paperA_attack_sweep_30r/` |
| Table III — cross-dataset fixed-list results | `run_cross_dataset_and_selector.py`, `run_cross_survival.py` | `results/paperA_cross_dataset/` |
| Table IV — ALIE and near-duplicate collusion detection | `run_alie_cc_dar.py`, `run_collusion_test.py`, `run_collusion_m2.py`, `run_noisy_alie_test.py`, `run_noise03_boundary.py`, `run_alie_part2031.py`, `run_adaptive_orth.py` | `results/paperA_alie/`, `results/paperA_collusion_test/`, `results/paperA_noisy_alie/`, `results/paperA_noise03_boundary/`, `results/paperA_adaptive_orth/` |
| Table V — direction-by-clip ablation | `run_three_followups.py` | `results/paperA_followups/` |
| Table VI — CIFAR-10 fairness-selector results | `scripts/run_paperA_clip2.sh`, `scripts/run_paperA_baselines.sh`, `scripts/run_cc_baseline.sh` | `results/paperA_clip2_30r_20261129/`, `results/paperA_baselines_30r_20261129/`, `results/paperA_cc_30r/` |
| EWMA β = 1 ablation | `run_fixedlist_beta1.py` | jobs tagged `_a10_fixed` / `_a10_fair` under `results/paperA_fixedlist_30r/` |
| Selector ablation | `run_cross_dataset_and_selector.py` | `results/paperA_selector_ablation/` |
| Strong baselines (Multi-Krum, Median, Trimmed Mean) | `run_strong_baselines.py` | `results/paperA_strong_baselines/` |
| FLTrust with-root reference | `scripts/run_fltrust30_5seed.sh` | `results/paperA_fltrust30_5seed/` |
| Fig. 2 — fixed-list regime results | `plot_failure_modes.py` | `results/fig_regime.png` |
| Fig. 3 — clean/attacked trade-off | `plot_failure_modes.py` | `results/fig_clean_attacked_tradeoff.png` |
| Fig. 4 — ALIE boundary | `plot_failure_modes.py` | `results/fig_alie_boundary.png` |
| Fig. 5 — numerical survival under four attackers | `plot_failure_modes.py` | `results/fig_m4_survival.png` |
| Fig. 1 — method framework | source diagram supplied with the manuscript | — |

## Appendix A (statistics and additional checks)

| Manuscript item | Runner(s) / input | Output |
|---|---|---|
| Table A1 / Appendix M — paired 95% CIs | `analyze_stats_hardening.py`; compiled seed rows in `results_compiled/fixedlist_beta1_rows.csv` and `fixedlist_beta1_main_rows.csv`; `analyze_tinyimagenet_n20.py` | `results_compiled/paperA_stats_hardening.csv`; `results_compiled/tinyimagenet_n20_5seed.csv` |
| Table A2 — empirical trust separation | per-round `trust_scores` in `round_metrics.csv` for the part2027 m=3 sign-flip and ALIE runs | — |
| Table A3 — 20 clients, k=16, four attackers | `scripts/run_n20_fixed.sh` | `results/paperA_n20_fixed_30r/` |
| Table A3 — 30% attackers | `scripts/run_attack30.sh` | `results/paperA_atk30_30r/` |
| Table A3 — 100-round CIFAR-100, lr=0.02 | `scripts/run_c100_100r_lr02.sh`, `analyze_c100_100r_lr02.py` | `results/c100_100r_lr02/` |
| Table A3 / Section IV-D — held-out τc calibration | `run_heldout_tau.py`; collusion-off controls on the same seeds (standard: `results/paperA_alie/part2027/m3/seed{2028..2030}_alie_dar/`; noisy 0.2: `results/paperA_noisy_alie/noise_ctrl/seed{2028..2030}_alie_noise/`; noisy 0.3: `results/paperA_noise03_boundary/noise03_ctrl/seed{2028..2030}_alie_noise/`) | `results/paperA_heldout_tau/` |
| Table A3 — 20 clients, TinyImageNet-200, ResNet-18 (5 seeds) | `run_tinyimagenet_n20.py` (seeds 2026–2028 clean/sign flip), `run_tinyimagenet_alie.py` (seeds 2026–2028 ALIE), `run_tinyimagenet_extra_seeds.py` (seeds 2029–2030); `analyze_tinyimagenet_n20.py` | `results/paperA_tinyimagenet_n20/`, `results/paperA_tinyimagenet_alie/`; compiled snapshot `results_compiled/tinyimagenet_n20_5seed.csv` |
| Aggregation overhead | `analyze_overhead.py` (reads fixed-list `round_metrics.csv`) | `results_compiled/paperA_overhead.csv` |

## Notes

- All accuracies are last-five-round means of top-1 validation accuracy; `final_val_accuracy` in `run_summary.json` is a single-round value and is not used.
- Seeds 2026–2030 are independent replicates; models are paired by seed for t-tests and confidence intervals.
- `scripts/run_paperA_clip2.sh`, `run_paperA_baselines.sh`, and `run_cc_baseline.sh` are parallel cluster batch wrappers; adjust `xargs -P` if running on a smaller machine.
- Runtime reference: a 30-round CIFAR run takes about 2 minutes with four CPU threads; a 30-round TinyImageNet ResNet-18 run took 26–51 minutes (median 38 minutes) with four CPU threads and up to three concurrent jobs.
- See `docs/reproducibility_appendix.pdf` for the complete parameter table, commands, and numerical-failure notes.
