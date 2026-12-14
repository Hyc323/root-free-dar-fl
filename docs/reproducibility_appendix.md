# Supplementary Reproducibility Appendix

**Manuscript:** Direction-Aware Reputation with Near-Duplicate Collusion Detection for Root-Free Federated Learning

This appendix documents the data, partitions, hyperparameters, attack configurations, commands, and analysis scripts needed to reproduce the reported results. It is written to be uploaded as supplementary material; it does not change any claim in the main manuscript.

## A. Reporting conventions

- Accuracies are top-1 validation accuracies on a held-out split from the same partition pool (CIFAR-10, CIFAR-100, Fashion-MNIST) or on the official TinyImageNet-200 validation split (TinyImageNet check).
- Every reported accuracy is the mean of the **last five rounds**; the final-round value in `run_summary.json` is not used.
- Main runs use 30 rounds and five seeds (2026–2030). The 100-round protocol uses 100 rounds and the same seed set. The held-out τc evaluation uses three seeds (2028–2030); the TinyImageNet check uses five seeds (2026–2030); the Fashion two-attacker FedAvg baseline completed on three seeds, as noted in the manuscript.
- The TinyImageNet-200 check uses a different architecture (ResNet-18) and 20 clients. It is a secondary scale check, not part of the main same-architecture grid.
- Seeding is by replicate: paired tests use seed-matched differences, not repeated measures.
- `NaN` means the run diverged numerically and produced no usable summary. Missing cells are reported as missing, never imputed.

## B. Tested environment

| Component | Version |
|---|---|
| Python | 3.13.15 |
| PyTorch | 2.7.1+cu128 |
| torchvision | 0.22.1+cu128 |
| NumPy | 2.5.2 |
| pandas | 3.1.1 |
| matplotlib | 3.10.9 |
| PyYAML | 6.0.3 |

Runs are single-process jobs. The reference batch used `OMP_NUM_THREADS=4` and `MKL_NUM_THREADS=4`; a CUDA device is used when available, but the code also runs on CPU. The TinyImageNet check uses the torchvision ResNet-18 implementation from the same torchvision version. `requirements.txt` in the repository is a loose record; the table above is the environment used for the reported numbers.

## C. Data and partitions

Public datasets:

- CIFAR-10 and CIFAR-100: torchvision layout under `data/raw/`.
- Fashion-MNIST: `data/raw/FashionMNIST/`.

Partitions are Dirichlet allocations with per-class proportions drawn from `Dir(α)`, `α = 0.3`, `K = 10` clients, pool seed 2026. The partition directories are:

```
data/partitions/cifar10_n10_alpha0p3_pool2026_part{2027..2031}
data/partitions/cifar100_n10_alpha0p3_pool2026_part{2026..2030}
data/partitions/fashion_n10_alpha0p3_pool2026_part{2027..2031}
```

Generation scripts:

```
python experiments/partition_cifar10_clients.py
python experiments/partition_cifar100_clients.py
python experiments/partition_fashion_clients.py
```

Each partition directory fixes the client data. The random seed passed to `run_baselines.py` controls client sampling and local training, not the partition.

**TinyImageNet-200.** TinyImageNet-200 has 200 classes, 64×64 RGB images, 100,000 training images, and 10,000 validation images. The public parquet shards `data/downloads/tiny_train.parquet` and `tiny_valid.parquet` are converted to the official folder layout under `data/raw/tiny-imagenet-200/` (`train/class*/images`, `val/images`, `val/val_annotations.txt`) with:

```bash
python prepare_tinyimagenet_parquet.py
```

The 20-client Dirichlet partition (`α = 0.3`, pool seed 2026, partition seed 2027) is generated with:

```bash
python experiments/partition_tinyimagenet_clients.py \
  --num-clients 20 --alpha 0.3 --pool-seed 2026 --partition-seed 2027
```

It is stored in `data/partitions/tinyimagenet_n20_alpha0.3_pool2026_part2027/` as `noniid_client_indices.npz`, `training_validation_pools.npz`, and `partition_config.json`. Client training sizes range from 3,481 to 6,394 examples. Unlike the CIFAR and Fashion-MNIST partitions, the TinyImageNet check evaluates on the official 10,000-image validation split, not on a validation subset of the training pool.

## D. Model and training

- Small CNN: three convolutional blocks (16/32/64 channels, 3×3 kernels, max-pooling), a 128-unit hidden layer, and a linear classifier.
- CIFAR-100 uses a 100-way output layer; Fashion-MNIST uses 28×28 inputs.
- SGD, momentum 0.9, batch size 128, one local epoch per round.
- Learning rate: 0.01 (CIFAR-10), 0.05 (CIFAR-100), 0.02 for the 100-round stable protocol.
- Rounds: 30 (main), 100 (horizon check); `k = 8` of 10 clients selected per round.
- TinyImageNet check: torchvision ResNet-18 with `weights=None` and a 200-way output, trained from scratch on 64×64 inputs (`Resize(64)`, `ToTensor`, `Normalize(0.5, 0.5, 0.5)`). SGD, momentum 0.9, batch size 128, one local epoch, learning rate 0.05, 30 rounds, and `k = 16` of 20 clients selected per round.
- BatchNorm in the TinyImageNet check keeps the default running statistics (they are not frozen). Floating-point parameters and buffers are aggregated as usual; the integer `num_batches_tracked` counter is not averaged and is copied from the first client in both FedAvg and DAR-FL.

## E. DAR-FL configuration

| Parameter | Value |
|---|---|
| Direction weight | 1.0 |
| Norm-clipping factor κ | 2.0 |
| Trust exponent γ | 1.0 |
| EWMA coefficient β | 0.3 |
| Trust floor | 0.1 |
| Unselected-client decay | 0.9 |
| Selector | fairness (quota 1, exploration floor 0.3) or random, as stated |
| Reputation exponent | 1.0 |
| Collusion weight | 0 (off) or 1.0 (on) |
| Collusion threshold τc | 0.90 (main); 0.80 (held-out calibration) |
| TinyImageNet settings | 20 clients, k = 16, 4 attackers, random selector, lr = 0.05 |

Representative command:

```bash
python -m experiments.run_baselines \
  --rounds 30 --k 8 --seed 2026 \
  --attack sign_flip --attack-selection random \
  --malicious-clients 0,1 \
  --methods reputation --selector fairness --fairness-quota 1 \
  --exploration-floor 0.3 \
  --clip-factor 2.0 --direction-weight 1.0 --trust-gamma 1.0 \
  --partition-dir data/partitions/cifar10_n10_alpha0p3_pool2026_part2027 \
  --output-dir results/repro/part2027/seed2026_sign_flip
```

Add `--collusion-weight 1.0 --collusion-threshold 0.90` to enable the near-duplicate collusion risk. In the held-out calibration, the threshold is `--collusion-threshold 0.80`; it is set on clean seeds 2026–2027 and evaluated on seeds 2028–2030 (Section O).

## F. Attacks

- **Sign flip:** `--attack sign_flip --attack-strength 1.0`, update `−λΔ` with `λ = 1`.
- **Scaling:** `--attack scaling`; strength defaults to the sample-weight ratio.
- **ALIE:** `--attack alie --attack-strength 1.5`. The implementation follows the coordinate-wise practical version: malicious delta = benign mean + strength × benign standard deviation, shared by all attackers.
- **Noisy ALIE:** `--attack alie_noise --attack-noise 0.2` or `0.3`; each attacker adds independent Gaussian noise of relative per-coordinate scale σa.
- **Adaptive orthogonal-base ALIE:** `--attack alie_orth --attack-orth-scale 0.35`. Each attacker receives the shared ALIE base plus an orthogonal component of relative norm 0.35; components are mutually orthogonal and orthogonal to the base, so the pairwise cosine is exactly `1/(1+0.35²)=0.891 < 0.90`, while the cosine to the shared ALIE direction is 0.944.
- **Intermittent:** `--attack-period 2`.
- Malicious clients are `0..m−1`; they attack only when selected (`--attack-selection random`). With `--attack-selection forced`, all malicious clients are forced into the round; the paper uses random selection unless stated.
- The TinyImageNet check uses `--attack none` for the clean condition, `--attack sign_flip` (strength 1.0), and `--attack alie --attack-strength 1.5`, with `--malicious-clients 0,1,2,3` (four of 20) and random attack selection.

Examples:

```bash
# standard ALIE + collusion
python -m experiments.run_baselines --rounds 30 --k 8 --seed 2026 \
  --attack alie --attack-strength 1.5 --attack-selection random \
  --malicious-clients 0,1,2 --methods reputation --selector random \
  --clip-factor 2.0 --direction-weight 1.0 --trust-gamma 1.0 \
  --collusion-weight 1.0 --collusion-threshold 0.90 \
  --partition-dir data/partitions/cifar10_n10_alpha0p3_pool2026_part2027 \
  --output-dir results/repro/alie_collusion/seed2026

# adaptive orthogonal-base ALIE, collusion enabled (detector must not fire)
python -m experiments.run_baselines --rounds 30 --k 8 --seed 2026 \
  --attack alie_orth --attack-strength 1.5 --attack-orth-scale 0.35 \
  --attack-selection random --malicious-clients 0,1,2 \
  --methods reputation --selector random \
  --clip-factor 2.0 --direction-weight 1.0 --trust-gamma 1.0 \
  --collusion-weight 1.0 --collusion-threshold 0.90 \
  --partition-dir data/partitions/cifar10_n10_alpha0p3_pool2026_part2027 \
  --output-dir results/repro/alie_orth/seed2026
```

## G. Baselines

- **FedAvg:** `--methods fedavg`.
- **Norm clipping:** `--methods norm_clip`, κ = 2.0.
- **Coordinate-wise median:** `--methods median`.
- **Multi-Krum:** `--methods multi_krum --krum-f 2`; at `k = 8`, `f = 2` is the largest value satisfying `k ≥ 2f+3`.
- **Trimmed mean:** `--methods trimmed_mean`; trim fraction 0.2.
- **Centered clipping:** `--methods centered_clipping`; radius `1.0 × median‖Δi − c‖`, center `c` = previous aggregate.
- **FLTrust:** `--methods fltrust --root-samples 1000 --root-seed 2026 --root-local-epochs 30 --root-learning-rate 0.01`. This is a with-root reference and is not part of the root-free comparison.

The TinyImageNet check compares FedAvg, centered clipping, and DAR-FL. DAR-FL is run with collusion weight 0 and, under ALIE, also with collusion weight 1.0 at τc = 0.90.

## H. Fixed-list protocol

The fixed-list protocol uses the random selector with a shared seed for every method. Because the selector is deterministic given the seed, all methods receive the same per-round client list; the aggregator is the only difference. The protocol does not share model updates or attack labels across methods.

Batch runners:

```bash
python run_fixedlist_beta1.py      # part2027/2031, m=2, clean + sign flip, beta=1 and fairness
python run_attack_sweep.py         # part2027, m=1/3/4, clean + sign flip
python run_attack_sweep_m4.py      # fills CC/DAR for m=4 after FedAvg NaN
```

## I. Table and figure mapping

| Paper item | Script(s) / output roots |
|---|---|
| Table II | `run_fixedlist_beta1.py`, `run_attack_sweep.py`, `run_attack_sweep_m4.py`; roots under `results/paperA_fixedlist_30r/`, `results/paperA_attack_sweep_30r/` |
| Table III | `run_cross_dataset_and_selector.py`, `run_cross_survival.py`; `results/paperA_cross_dataset/` |
| Table IV | `run_alie_cc_dar.py`, `run_collusion_test.py`, `run_collusion_m2.py`, `run_noisy_alie_test.py`, `run_noise03_boundary.py`, `run_alie_part2031.py`, `run_adaptive_orth.py`; `results/paperA_alie/`, `results/paperA_collusion_test/`, `results/paperA_noisy_alie/`, `results/paperA_noise03_boundary/`, `results/paperA_adaptive_orth/` |
| Table V | `run_three_followups.py`; `results/paperA_followups/` |
| EWMA β=1 | `run_fixedlist_beta1.py`; jobs tagged `_a10_fixed` / `_a10_fair` |
| Selector ablation | `run_cross_dataset_and_selector.py`; `results/paperA_selector_ablation/` |
| Table VI | 30-round fairness-selector batches under `results/paperA_clip2_30r_20261129/`, `results/paperA_baselines_30r_20261129/`, `results/paperA_cc_30r/` |
| Fig. 2 | `plot_failure_modes.py` → `results/fig_regime.png` |
| Fig. 3 | `plot_failure_modes.py` → `results/fig_clean_attacked_tradeoff.png` |
| Fig. 4 | `plot_failure_modes.py` → `results/fig_alie_boundary.png` |
| Fig. 5 | `plot_failure_modes.py` → `results/fig_m4_survival.png` |
| Strong baselines | `run_strong_baselines.py`; `results/paperA_strong_baselines/` |
| FLTrust | `run_fltrust30_5seed.sh`; `results/paperA_fltrust30_5seed/` |
| Overhead | `analyze_overhead.py`; `paperA_overhead.csv` |
| Statistics | `analyze_stats_hardening.py`; `paperA_stats_hardening.csv` |
| Table A1 / Appendix M | `analyze_stats_hardening.py` → `paperA_stats_hardening.csv`; held-out τc: `run_heldout_tau.py` and the collusion-off control runs on the same seeds; TinyImageNet: `run_tinyimagenet_n20.py`, `run_tinyimagenet_alie.py`, `run_tinyimagenet_extra_seeds.py` |
| Table A2 | per-round `trust_scores` in `round_metrics.csv` for the part2027 m=3 sign-flip and ALIE runs |
| Table A3 | 20-client, 30%-attacker, and 100-round roots listed in Section O; held-out τc: `results/paperA_heldout_tau/`; TinyImageNet: `results/paperA_tinyimagenet_n20/` (clean, sign flip) and `results/paperA_tinyimagenet_alie/` (ALIE) |

Figure 1 is produced from the SVG sources `results/fig_method_framework_en.collusion.svg` and `results/fig_method_framework_zh.collusion.svg`; the PNGs used in the manuscript are exported at 2× resolution.

## J. Statistical analysis

- Paired t-tests on seed-matched differences; 95% confidence intervals.
- Holm correction is applied within each comparison family in `analyze_stats_hardening.py`; main-text p-values are unadjusted unless explicitly stated.
- The fixed-list study has two CIFAR-10 clusters, so cluster-robust or mixed-effects inference is not reliable. Results are reported per partition; low- and high-damage partitions are not pooled because their effects have opposite signs.
- The `m = 1–4` sweep is within one partition, where the paired test is appropriate.
- Cross-dataset cells with missing FedAvg seeds use the completed seeds only; the number of paired seeds is reported in the table note.
- The held-out τc evaluation is paired over three seeds (2028–2030) against collusion-off control runs on the same seeds; confidence intervals use the same paired t construction with 2 degrees of freedom.
- The TinyImageNet comparisons are paired over five seeds (2026–2030) with 4 degrees of freedom. No imputation is applied to the one FedAvg sign-flip seed with a final-round NaN loss; its recorded accuracy is used as-is.

## K. Runtime and failure handling

- A 30-round run takes roughly 2 minutes with four threads on the reference machine; a 15-run batch with three workers completes in about 10 minutes.
- FedAvg and centered clipping can diverge to `NaN` under extreme attacks (four CIFAR-10 attackers; three Fashion-MNIST attackers). These runs are reported as `NaN`, not imputed.
- When methods share an output root, a numerical failure can abort the process before later methods run. The batch scripts therefore run each method in its own process/output root where needed (`run_attack_sweep_m4.py`, `run_cross_survival.py`, `run_strong_baselines.py`, `run_adaptive_orth.py`).
- Logs are written under `results/*_logs/`; `run_summary.json` contains the run configuration and status.
- A 30-round TinyImageNet ResNet-18 run took 26–51 minutes (median 38 minutes) on the reference machine with four CPU threads and up to three concurrent jobs. All 50 TinyImageNet runs completed.
- In the TinyImageNet sign-flip batch, FedAvg seed 2026 has NaN validation loss in rounds 29 and 30 (validation accuracy 0.5% in those rounds; last-five mean 3.93%), and FedAvg seed 2027 has a NaN validation loss at round 29 and recovers at round 30 (last-five mean 12.11%). Both runs remain in the five-seed mean as recorded and are not imputed; only seed 2026 has a NaN loss in the final round.

## L. Reproduction checklist

1. Place CIFAR-10, CIFAR-100, and Fashion-MNIST under `data/raw/`.
2. Regenerate or copy the partition directories listed in Section C.
3. Run the fixed-list batch and verify Table II means (last five rounds).
4. Run the cross-dataset batch and verify Table III; note the Fashion m=2 three-seed pairing.
5. Run standard ALIE with collusion off/on at τc = 0.90; verify Table IV.
6. Run `run_adaptive_orth.py`; verify the pairwise cosine is 0.891 and the two collusion columns coincide.
7. Run `analyze_stats_hardening.py` for paired tests and confidence intervals.
8. Regenerate figures with `plot_failure_modes.py` and compare against the manuscript.
9. Place TinyImageNet-200 under `data/raw/tiny-imagenet-200/` (Section C), run `prepare_tinyimagenet_parquet.py` if starting from the parquet shards, and run `experiments/partition_tinyimagenet_clients.py`; verify client sizes 3,481–6,394.
10. Run `run_tinyimagenet_n20.py`, `run_tinyimagenet_alie.py`, and `run_tinyimagenet_extra_seeds.py`; verify clean 26.35/26.36/25.76, sign-flip 12.19/22.27/22.50, and ALIE 9.37/9.52/11.44/16.07 for FedAvg/centered clipping/DAR-FL without and with collusion.
11. Run `run_heldout_tau.py` and compare against the collusion-off control runs on seeds 2028–2030; verify the τc = 0.80 gains of +3.78, +3.82, and +3.59 points and zero clean false positives.


## M. Paired 95% confidence intervals

The main text reports p-values; this table and `paperA_stats_hardening.csv` contain the paired intervals. Each interval is a paired t interval over seed-matched differences.

| Comparison | n | Mean diff | 95% CI | p |
|---|---:|---:|---:|---:|
| DAR−CC, part2027 m=2 | 5 | −0.80 | [−1.75, +0.15] | .080 |
| DAR−FedAvg, part2027 m=2 | 5 | −0.54 | [−1.27, +0.19] | .108 |
| DAR−CC, part2031 m=2 | 5 | +13.54 | [+11.99, +15.10] | 1.7e-5 |
| DAR−FedAvg, part2031 m=2 | 5 | +13.79 | [+12.74, +14.83] | 3.3e-6 |
| DAR−FedAvg, part2027 m=3 | 5 | +5.08 | [+3.99, +6.18] | 2.1e-4 |
| DAR−CC, part2027 m=3 | 5 | +3.79 | [+2.28, +5.29] | 2.2e-3 |
| ALIE +coll − no coll, part2027 m=3 | 5 | +4.99 | [+2.83, +7.16] | 3.1e-3 |
| noisy ALIE 0.2 +coll − ctrl | 5 | +4.87 | [+2.96, +6.79] | 2.1e-3 |
| noisy ALIE 0.3, τ=.90 +coll − ctrl | 5 | +4.56 | [+2.82, +6.30] | 1.9e-3 |
| ALIE +coll − no coll, part2031 m=2 | 5 | +2.05 | [+1.14, +2.97] | 3.4e-3 |
| CIFAR-100 m=2 DAR−FedAvg | 5 | +3.52 | [+3.02, +4.02] | 4.1e-5 |
| Fashion m=2 DAR−FedAvg | 3 | +47.74 | [+45.37, +50.11] | 1.3e-4 |
| fairness selector clean − random | 5 | +2.06 | [+0.70, +3.41] | .013 |
| Multi-Krum − DAR, part2031 m=2 | 5 | −1.58 | [−3.20, +0.04] | .054 |
| Held-out τc, ALIE, τ = 0.80 +coll − ctrl | 3 | +3.78 | [+2.28, +5.27] | .0084 |
| Held-out τc, noisy ALIE σa = 0.2 +coll − ctrl | 3 | +3.82 | [+2.05, +5.58] | .011 |
| Held-out τc, noisy ALIE σa = 0.3 +coll − ctrl | 3 | +3.59 | [+2.10, +5.08] | .0091 |
| TinyImageNet clean DAR−CC | 5 | −0.59 | [−0.79, −0.39] | .0012 |
| TinyImageNet clean DAR−FedAvg | 5 | −0.59 | [−0.81, −0.36] | .0019 |
| TinyImageNet sign-flip DAR−CC | 5 | +0.22 | [−0.12, +0.56] | .14 |
| TinyImageNet sign-flip DAR−FedAvg | 5 | +10.31 | [+4.20, +16.42] | .0094 |
| TinyImageNet sign-flip CC−FedAvg | 5 | +10.09 | [+3.90, +16.27] | .0106 |
| TinyImageNet ALIE DAR+coll − CC | 5 | +6.56 | [+5.51, +7.61] | 6.5e-5 |
| TinyImageNet ALIE DAR+coll − DAR no coll | 5 | +4.63 | [+2.85, +6.41] | .0019 |
| TinyImageNet ALIE DAR no coll − CC | 5 | +1.93 | [+0.65, +3.20] | .014 |
| TinyImageNet ALIE CC−FedAvg | 5 | +0.15 | [−0.24, +0.54] | .34 |

Holm-adjusted p-values are in the CSV; main-text p-values are unadjusted unless stated. The Fashion interval uses the three seeds where FedAvg completed. The held-out τc rows compare collusion-on runs at τc = 0.80 with collusion-off control runs on the same unseen seeds 2028–2030 (2 degrees of freedom). The TinyImageNet rows are paired over seeds 2026–2030 (4 degrees of freedom); DAR is DAR-FL with collusion weight 0 unless marked +coll. `CC` is centered clipping. The held-out and TinyImageNet intervals are computed directly from the per-round `round_metrics.csv` files in the source roots listed in Section O.

## N. Empirical trust distributions and assumption (A1)

The bound in Eq. (10) assumes strict trust separation: every malicious client has trust at most `s_a`, every honest client at least `s_h`, with `s_a < s_h`. We checked this directly from the per-round `trust_scores` in the logs. For each round we compared selected malicious clients with selected honest clients and tested `max_M s_i < min_H s_i`.

| Condition | Malicious trust, median (IQR) | Honest trust, median (IQR) | Rounds with strict separation |
|---|---:|---:|---:|
| Sign flip, m=3, part2027 | 0.44 (0.38–0.53) | 0.73 (0.68–0.79) | 28.0% |
| ALIE, no collusion, m=3 | 0.78 (0.73–0.83) | 0.66 (0.61–0.71) | 0.7% |
| ALIE, + collusion, m=3 | 0.10 (0.10–0.16) | 0.65 (0.61–0.70) | 94.7% |

Sample: 150 rounds (5 seeds × 30 rounds) per condition, part2027. Under sign flip the distributions are separated on average, but strict pointwise A1 holds in only 28% of rounds; the bound is therefore an idealized sufficient condition, not an empirical guarantee. Under ALIE without collusion the ordering reverses; with collusion the malicious trust collapses to the floor and strict separation holds in most rounds. The aggregate malicious weight in the sign-flip m=3 runs falls from 21.97% (FedAvg) to 12.72% (DAR-FL), so trust weighting still suppresses the attackers despite pointwise overlap.

## O. Additional checks: 20 clients, 30% attackers, 100 rounds, held-out τc, and TinyImageNet

The first three checks use the same model, attack family, and five-seed protocol unless stated.

- **20 clients, k=16, four attackers (20%).** All clean and attacked runs complete (25/25 per method). DAR-FL beats centered clipping on attacked accuracy on all five partitions: +3.04, +1.35, +1.67, +1.87, +2.20 points; the clean cost relative to centered clipping is 0.76–3.28 points. The gain over FedAvg is +2.33 to +10.74 points. The four attackers hold 9.91% of the aggregate weight despite 20% of the data.
- **30% attackers.** DAR-FL beats FedAvg on four of five partitions (+2.09 to +9.02) and centered clipping on four of five (+4.56, +6.74, +3.25, +1.13; part2027 is −0.18).
- **100-round CIFAR-100 stable protocol (lr = 0.02).** All 90 runs (3 partitions × 5 seeds × 3 methods × clean/attacked) complete without NaN. DAR-FL beats FedAvg on all three partitions by +7.35, +2.00, and +10.72 points, and beats NormClip by +2.04, +1.74, and +5.25. The clean cost is larger at this horizon: 1.93–2.92 points. These numbers are reported as a horizon/stability check, not as a second main result.

Source roots: `results/paperA_n20_fixed_30r/`, `results/paperA_atk30_30r/`, `results/c100_100r_lr02/`.

### Held-out τc calibration (3 seeds)

The main-grid threshold τc = 0.90 is taken from the clean runs used in the false-positive check, so that check is in-sample. In the held-out recalibration, the threshold is set from clean seeds 2026–2027 only. Across the CIFAR-10, CIFAR-100, and Fashion-MNIST clean runs on those seeds, the maximum honest pairwise cosine is 0.747; the threshold is set to the next 0.05 step above it, τc = 0.80. On the unseen evaluation seeds 2028–2030 (CIFAR-10 part2027, m = 3, k = 8, random selector, 30 rounds), the maximum clean pairwise cosine is 0.744, leaving a margin of 0.056, and no clean client-round is flagged.

With collusion enabled at τc = 0.80, the attack pairwise cosines are 1.000, 0.961, and 0.918 for standard ALIE, noisy ALIE σa = 0.2, and noisy ALIE σa = 0.3. The collusion gain over collusion-off control runs on the same seeds is:

| Condition | Per-seed (2028–2030) | Mean gain (95% CI) | p |
|---|---:|---:|---:|
| Standard ALIE | +4.35/+3.83/+3.15 | +3.78 [+2.28, +5.27] | .0084 |
| Noisy ALIE σa = 0.2 | +4.35/+4.09/+3.01 | +3.82 [+2.05, +5.58] | .011 |
| Noisy ALIE σa = 0.3 | +4.23/+3.51/+3.04 | +3.59 [+2.10, +5.08] | .0091 |

These gains are smaller than the 4.99-point standard-ALIE gain on part2027 in Table IV; the held-out estimate uses three seeds and a different seed split. The claim it supports is narrower than a tuned threshold would support: the collusion signal survives a threshold that never saw the evaluation runs. The value of τc remains dataset-specific.

Commands and source roots:

```bash
python run_heldout_tau.py
# collusion-off controls on the same seeds:
#   standard ALIE: results/paperA_alie/part2027/m3/seed{2028..2030}_alie_dar/
#   noisy 0.2:     results/paperA_noisy_alie/noise_ctrl/seed{2028..2030}_alie_noise/
#   noisy 0.3:     results/paperA_noise03_boundary/noise03_ctrl/seed{2028..2030}_alie_noise/
```

The collusion-on runs are in `results/paperA_heldout_tau/alie/`, `alie_noise02/`, and `alie_noise03/`.

### TinyImageNet-200 / ResNet-18 (20 clients, 5 seeds)

Setup: TinyImageNet-200, 20 clients, `k = 16` per round, four attackers (`0,1,2,3`, 20%), Dirichlet `α = 0.3` partition (`pool2026_part2027`), torchvision ResNet-18 trained from scratch, 64×64 inputs, 30 rounds, SGD momentum 0.9, batch size 128, one local epoch, learning rate 0.05, random selector, random attack selection, and seeds 2026–2030. All 50 runs (15 clean, 15 sign-flip, 20 ALIE) completed.

Results (last-five-round mean top-1 validation accuracy, %):

| Condition | FedAvg | Centered clipping | DAR-FL |
|---|---:|---:|---:|
| Clean | 26.35 | 26.36 | 25.76 |
| Sign flip | 12.19 | 22.27 | 22.50 |
| ALIE | 9.37 | 9.52 | 11.44 (no collusion) / 16.07 (with collusion) |

Sign-flip per-seed accuracies for FedAvg are 3.93, 12.11, 15.43, 15.91, and 13.55; seed 2026 has the final-round NaN validation loss noted in Section K. Under sign flip, both robust aggregators resist the attack and DAR-FL does not improve on centered clipping (+0.22 points, 95% CI [−0.12, +0.56], p = .14), while paying a 0.59-point clean cost relative to both FedAvg and centered clipping (p = .0012 and .0019). Under ALIE, centered clipping is no better than FedAvg (+0.15, 95% CI [−0.24, +0.54], p = .34); DAR-FL without collusion reaches 11.44%, and with collusion 16.07%, which is +6.56 points over centered clipping (95% CI [+5.51, +7.61], p = 6.5e-5) and +4.63 over DAR-FL without collusion (95% CI [+2.85, +6.41], p = .0019).

Interpretation: the result is attack-dependent. Clipping alone is sufficient under sign flip at this scale, whereas under ALIE the collusion signal is what gives DAR-FL an advantage. This is a different architecture and a secondary scale check, not a main-grid result. Full paired comparisons are in Appendix M.

Source roots and runners:

- `results/paperA_tinyimagenet_n20/` (clean and sign flip, seeds 2026–2030), generated by `run_tinyimagenet_n20.py` (seeds 2026–2028) and `run_tinyimagenet_extra_seeds.py` (seeds 2029–2030).
- `results/paperA_tinyimagenet_alie/` (ALIE, seeds 2026–2030), generated by `run_tinyimagenet_alie.py` (seeds 2026–2028) and `run_tinyimagenet_extra_seeds.py` (seeds 2029–2030).

Representative single run:

```bash
python -m experiments.run_baselines \
  --dataset tinyimagenet --model resnet18 \
  --rounds 30 --k 16 --seed 2026 \
  --attack sign_flip --attack-selection random \
  --malicious-clients 0,1,2,3 \
  --methods reputation --selector random \
  --clip-factor 2.0 --direction-weight 1.0 --trust-gamma 1.0 \
  --learning-rate 0.05 \
  --partition-dir data/partitions/tinyimagenet_n20_alpha0.3_pool2026_part2027 \
  --output-dir results/repro/tinyimagenet/seed2026_sign_flip
```

For the ALIE rows, use `--attack alie --attack-strength 1.5` and add `--collusion-weight 1.0 --collusion-threshold 0.90` for DAR-FL with collusion; for the clean rows, use `--attack none`. Use `--methods fedavg` or `--methods centered_clipping` for the baselines.

All commands are run from the repository root.
