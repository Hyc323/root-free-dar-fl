# DAR-FL: Direction-Aware Reputation for Root-Free Federated Learning

Code accompanying the manuscript **"Direction-Aware Reputation with Near-Duplicate Collusion Detection for Root-Free Byzantine-Robust Federated Learning."**

DAR-FL is a root-free defense for Byzantine-robust federated learning. It scores each client by the cosine similarity between its per-layer update and the coordinate-wise median, fuses a direction score with a norm-deviation risk and a near-duplicate collusion risk, smooths the fused risk into a soft trust by an EWMA, and aggregates norm-clipped updates with sample- and trust-proportional weights.

The paper is regime-oriented: the benefit of DAR-FL is attack- and damage-dependent, and the code and results include both the regimes where DAR-FL helps and the regimes where it does not (low-damage partitions, high-noise ALIE, adaptive orthogonal-base ALIE, and a different-architecture TinyImageNet-200 check).

## Repository layout

```
.
├─ fl_platform/               # Core FL platform: models, attacks, defenses, reputation, selectors
├─ experiments/               # Main entry point (run_baselines.py), client training, partition scripts
├─ tests/                     # Unit tests (68 tests, no dataset required)
├─ scripts/                   # Batch runners, smoke test, legacy cluster batch wrappers
├─ results_compiled/          # Small CSV snapshots used for checking reported numbers
├─ docs/                      # Reproducibility appendix (PDF/Markdown), data and experiment notes
├─ configs/                   # Default JSON configuration used by the platform
├─ run_*.py                   # Paper-A batch runners (see docs/experiment_matrix.md)
├─ analyze_*.py, plot_*.py    # Analysis and figure-generation scripts
├─ prepare_tinyimagenet_parquet.py
├─ requirements.txt
└─ LICENSE, CITATION.cff
```

## Environment

The reported numbers were produced with Python 3.13.15 on a single machine:

| Component | Version |
|---|---|
| Python | 3.13.15 |
| PyTorch | 2.7.1+cu128 |
| torchvision | 0.22.1+cu128 |
| NumPy | 2.5.2 |
| pandas | 3.1.1 |
| matplotlib | 3.10.9 |
| SciPy | 1.18.1 |
| PyYAML | 6.0.3 |

```bash
pip install -r requirements.txt
```

The code runs on CPU as well as GPU; for a CPU-only install, replace the two PyTorch lines in `requirements.txt` with matching CPU wheels (`torch==2.7.1`, `torchvision==0.22.1`).

## Quick verification (no dataset required)

```bash
bash scripts/smoke_test.sh
```

This runs the 68 unit tests for aggregation, reputation, attacks, selection, and no-truth-leakage checks, and verifies that `python -m experiments.run_baselines --help` imports cleanly. It does not run any training.

## Data and partitions

Raw datasets and generated partitions are **not** tracked in this repository. See [docs/data.md](docs/data.md) for download/layout instructions and the exact partition commands. In short:

- CIFAR-10, CIFAR-100, and Fashion-MNIST are read from `data/raw/` in torchvision layout.
- TinyImageNet-200 is read from `data/raw/tiny-imagenet-200/` (`train/class*/images`, `val/images`, `val/val_annotations.txt`); `prepare_tinyimagenet_parquet.py` converts the public parquet shards to that layout.
- Partitions are generated with the scripts in `experiments/partition_*_clients.py`.

A representative run, from the repository root:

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

Use the same command with `--methods fedavg` or `--methods centered_clipping` for the baselines, with `--attack none` for clean runs, and with `--attack alie --attack-strength 1.5` for ALIE. For DAR-FL with the near-duplicate collusion risk enabled, add:

```bash
--collusion-weight 1.0 --collusion-threshold 0.90
```

## Reproducing the manuscript

The mapping from each manuscript table/figure to scripts and result roots is in [docs/experiment_matrix.md](docs/experiment_matrix.md). Most experiment batches are independent Python runners that write to `results/`; for example:

```bash
# Fixed-list controls and EWMA beta=1 ablation (Table II)
python run_fixedlist_beta1.py
python run_attack_sweep.py
python run_attack_sweep_m4.py

# Cross-dataset and selector ablation (Table III)
python run_cross_dataset_and_selector.py
python run_cross_survival.py

# ALIE, noisy ALIE, collusion detection, high-exposure and adaptive variants (Table IV)
python run_alie_cc_dar.py
python run_collusion_test.py
python run_collusion_m2.py
python run_noisy_alie_test.py
python run_noise03_boundary.py
python run_alie_part2031.py
python run_adaptive_orth.py

# Held-out tau_c calibration (evaluation seeds 2028-2030)
python run_heldout_tau.py

# TinyImageNet-200 / ResNet-18, 20 clients, 5 seeds (2026-2030)
python run_tinyimagenet_n20.py            # clean + sign flip, seeds 2026-2028
python run_tinyimagenet_alie.py           # ALIE, seeds 2026-2028
python run_tinyimagenet_extra_seeds.py    # seeds 2029-2030 for both batches
```

Preparing the TinyImageNet data and partition:

```bash
# only if starting from the public parquet shards in data/downloads/
python prepare_tinyimagenet_parquet.py
python -m experiments.partition_tinyimagenet_clients \
  --num-clients 20 --alpha 0.3 --pool-seed 2026 --partition-seed 2027
```

Larger Table-A3 checks use the shell wrappers in `scripts/`:

```bash
bash scripts/run_n20_fixed.sh      # 20 clients, k=16, four attackers
bash scripts/run_attack30.sh       # 30% attackers
bash scripts/run_c100_100r_lr02.sh # 100-round CIFAR-100, lr=0.02
```

`scripts/run_paperA_clip2.sh`, `scripts/run_paperA_baselines.sh`, and `scripts/run_cc_baseline.sh` are the 30-round fairness-selector batches behind Table VI; `scripts/run_fltrust30_5seed.sh` runs the tuned with-root FLTrust reference.

## Analysis and figures

```bash
# TinyImageNet 5-seed summary, means, and paired tests
python analyze_tinyimagenet_n20.py --results-root results

# Main-text paired CIs and Holm adjustment (requires the full result tree)
python analyze_stats_hardening.py

# Aggregation overhead and 100-round CIFAR-100 stable-protocol summary
python analyze_overhead.py
python analyze_c100_100r_lr02.py

# Figures 2-5
python plot_failure_modes.py
```

Small result snapshots are included so the headline numbers can be checked without downloading the full result tree:

- `results_compiled/paperA_stats_hardening.csv`
- `results_compiled/paperA_overhead.csv`
- `results_compiled/fixedlist_beta1_rows.csv`, `results_compiled/fixedlist_beta1_main_rows.csv`
- `results_compiled/tinyimagenet_n20_5seed.csv`

The full reproduction notes, runtime ranges, known numerical failures, and commands are in [docs/reproducibility_appendix.pdf](docs/reproducibility_appendix.pdf) (source: [docs/reproducibility_appendix.md](docs/reproducibility_appendix.md)).

## Known numerical failures

- FedAvg and centered clipping can diverge to `NaN` under extreme attacks (for example, four CIFAR-10 attackers or three Fashion-MNIST attackers). Such runs are reported as missing or `NaN`, not imputed; DAR-FL completes the tested cells.
- In the 20-client TinyImageNet-200 sign-flip batch, FedAvg seed 2026 has `NaN` validation loss in rounds 29 and 30 (last-five mean 3.93%), and seed 2027 has a transient `NaN` validation loss at round 29 that recovers at round 30. These runs remain in the five-seed mean as recorded.
- The 100-round CIFAR-100 stable protocol uses learning rate 0.02, whereas the 30-round CIFAR-100 runs use 0.05; clean costs should not be compared directly across those horizons.

## Citation and license

Citation metadata is in `CITATION.cff`; update the author list, repository URL, and DOI upon publication. Code is released under the MIT License (see `LICENSE`). The datasets are governed by their own respective licenses/terms.
