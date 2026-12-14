"""P1 baseline runner: same selector/attacks/rounds for all aggregators.

用法:
    python -m experiments.run_baselines --rounds 2 --k 8 \
        --methods fedavg,krum,multi_krum,median,trimmed_mean,norm_clip,reputation
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn

from experiments.train_fedavg_clients import make_loaders, make_root_loader
from fl_platform.attacks import AttackConfig, AttackTruthWriter
from fl_platform.defenses import AGGREGATION_METHODS
from fl_platform.project_paths import RESULTS_DIR, read_config
from fl_platform.reputation import ReputationState
from fl_platform.runner import run_round
from fl_platform.selection import (
    FairnessAwareReputationSelector, RandomSelector, ReputationSelector,
)
from fl_platform.small_cnn import SmallCNN
from fl_platform.training_evaluation import evaluate


def parse_csv(value: str):
    return [item.strip() for item in value.split(',') if item.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='pareto_default.json')
    parser.add_argument('--partition-dir', default=None,
                        help='覆盖默认 CIFAR-10 划分目录，用于 alpha 变化实验。')
    parser.add_argument('--dataset', choices=['cifar10', 'cifar100', 'fashion', 'tinyimagenet'], default='cifar10',
                        help='数据集；tinyimagenet 使用 64x64 输入和 200 类输出。')
    parser.add_argument('--model', choices=['small_cnn', 'resnet18'], default='small_cnn',
                        help='模型；tinyimagenet 规模检查建议 resnet18。')
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--k', type=int, default=8)
    parser.add_argument('--attack',
                        choices=['none', 'sign_flip', 'scaling', 'alie', 'alie_noise', 'alie_orth'],
                        default='none')
    parser.add_argument('--attack-strength', type=float, default=None,
                        help='攻击强度；ALIE 默认 1.5，sign_flip 默认 1.0。')
    parser.add_argument('--attack-noise', type=float, default=0.2,
                        help='alie_noise 的逐客户端相对噪声尺度；默认 0.2。')
    parser.add_argument('--attack-orth-scale', type=float, default=0.35,
                        help='alie_orth 的逐客户端正交基相对范数；默认 0.35（cos≈0.891）。')
    parser.add_argument('--attack-period', type=int, default=1,
                        help='间歇攻击周期；1=每轮攻击，2=隔轮攻击。')
    parser.add_argument('--attack-selection', choices=['forced', 'random'], default='forced',
                        help='forced=每轮强制所有恶意客户端；random=只攻击被选中的恶意客户端。')
    parser.add_argument('--malicious-clients', default='0,1')
    parser.add_argument('--force-clients', default='',
                        help='额外强制选中的客户端；用于 clean/attack 匹配对照。')
    parser.add_argument('--methods', default='fedavg,mean,krum,multi_krum,median,trimmed_mean,norm_clip,reputation')
    parser.add_argument('--krum-f', type=int, default=2,
                        help='Krum/Multi-Krum 假设的恶意客户端数；默认 2。')
    parser.add_argument('--seed', type=int, default=None, help='覆盖 config 中的随机种子。')
    parser.add_argument('--selector', choices=['random', 'reputation', 'fairness'], default='random')
    parser.add_argument('--local-epochs', type=int, default=None)
    parser.add_argument('--learning-rate', type=float, default=None)
    parser.add_argument('--exploration-floor', type=float, default=0.1)
    parser.add_argument('--score-power', type=float, default=1.0)
    parser.add_argument('--fairness-quota', type=int, default=1)
    parser.add_argument('--quota-trust-floor', type=float, default=0.0,
                        help='公平配额候选的最低信誉；低于该值不进入配额。')
    parser.add_argument('--adaptive-selection', action='store_true',
                        help='检测到攻击风险时收紧 score_power 和 quota。')
    parser.add_argument('--alert-metric', choices=['risk', 'cosine'], default='risk')
    parser.add_argument('--alert-risk-threshold', type=float, default=0.6)
    parser.add_argument('--alert-cosine-threshold', type=float, default=-0.05)
    parser.add_argument('--alert-min-clients', type=int, default=2)
    parser.add_argument('--alert-score-power', type=float, default=2.0)
    parser.add_argument('--alert-quota-trust-floor', type=float, default=0.4)
    parser.add_argument('--alert-patience', type=int, default=2)
    parser.add_argument('--direction-weight', type=float, default=None,
                        help='信誉方向风险权重；0=只用范数。')
    parser.add_argument('--direction-score-mode',
                        choices=['mean', 'median', 'min', 'q25', 'negfrac', 'rank',
                                 'loo', 'pairwise'],
                        default='mean',
                        help='逐层 cosine 聚合方式；默认 mean，复现原方法。')
    parser.add_argument('--risk-combine', choices=['max', 'direction', 'norm'],
                        default='max',
                        help='方向风险与范数风险的组合方式；默认 max 为原逻辑。')
    parser.add_argument('--collusion-weight', type=float, default=0.0,
                        help='重复/共谋更新风险权重；0=关闭，1=与现有风险取 max。')
    parser.add_argument('--collusion-threshold', type=float, default=0.9999,
                        help='两两全局 cosine 的重复判定阈值；默认 0.9999。')
    parser.add_argument('--server-lr', type=float, default=1.0,
                        help='聚合后全局步长；1.0 为原逻辑。')
    parser.add_argument('--clip-factor', type=float, default=2.0,
                        help='范数裁剪阈值 = clip_factor × 中位范数；默认 2.0。')
    parser.add_argument('--reputation-alpha', type=float, default=None,
                        help='信誉 EWMA 新观测权重；缺省读取 config。')
    parser.add_argument('--reputation-decay', type=float, default=None,
                        help='未参与客户端信誉衰减；缺省读取 config。')
    parser.add_argument('--reputation-slow-decay', type=float, default=None,
                        help='启用慢时间尺度信誉；聚合取 fast/slow 的最小值。')
    parser.add_argument('--adaptive-clip', action='store_true',
                        help='按异质性信号在 low/high 裁剪系数间自适应切换。')
    parser.add_argument('--adaptive-clip-metric',
                        choices=['norm_dispersion', 'direction_separation',
                                 'sample_cv'],
                        default='norm_dispersion',
                        help='自适应裁剪使用的信号。')
    parser.add_argument('--clip-dispersion-threshold', type=float, default=None,
                        help='norm_dispersion 模式的高离散度阈值。')
    parser.add_argument('--clip-direction-separation-threshold', type=float,
                        default=None,
                        help='direction_separation 模式的低信号阈值。')
    parser.add_argument('--clip-separation-window', type=int, default=1,
                        help='direction_separation 的滑动中位数窗口，默认 1。')
    parser.add_argument('--clip-sample-cv-threshold', type=float, default=None,
                        help='sample_cv 模式的高样本量离散度阈值。')
    parser.add_argument('--clip-schedule-switch-round', type=int, default=None,
                        help='分期裁剪：该轮之前用 clip-factor-before，之后用 after。')
    parser.add_argument('--clip-gate-accuracy-threshold', type=float, default=None,
                        help='早期验证精度低于该值时锁定 clip-factor-low。')
    parser.add_argument('--clip-gate-start-round', type=int, default=10,
                        help='在該轮用上一轮验证精度做一次锁定决策。')
    parser.add_argument('--clip-factor-before', type=float, default=1.0)
    parser.add_argument('--clip-factor-after', type=float, default=2.0)
    parser.add_argument('--clip-factor-low', type=float, default=1.0,
                        help='高离散度时使用的裁剪系数，默认 1.0。')
    parser.add_argument('--clip-factor-high', type=float, default=2.0,
                        help='低离散度时使用的裁剪系数，默认 2.0。')
    parser.add_argument('--trust-floor', type=float, default=None,
                        help='覆盖 config 中的 reputation.floor（软信任下限）。')
    parser.add_argument('--trust-gamma', type=float, default=None,
                        help='聚合权重锐化指数。')
    parser.add_argument('--filter-cosine-threshold', type=float, default=None)
    parser.add_argument('--filter-bottom-k', type=int, default=0)
    parser.add_argument('--filter-min-clients', type=int, default=3)
    parser.add_argument('--root-samples', type=int, default=1000)
    parser.add_argument('--root-seed', type=int, default=2026)
    parser.add_argument('--root-local-epochs', type=int, default=1)
    parser.add_argument('--root-learning-rate', type=float, default=0.01)
    parser.add_argument('--hinge-threshold', type=float, default=None)
    parser.add_argument('--hinge-gamma', type=float, default=2.0)
    parser.add_argument('--gate-cosine-threshold', type=float, default=None)
    parser.add_argument('--gate-min-clients', type=int, default=1)
    parser.add_argument('--gated-alert-cosine-threshold', type=float, default=-0.05)
    parser.add_argument('--gated-alert-min-clients', type=int, default=1)
    parser.add_argument('--gated-keep-k', type=int, default=6)
    parser.add_argument('--gated-score-mode', choices=['direction', 'combined'],
                        default='direction')
    parser.add_argument('--output-dir', default=None,
                        help='指定结果目录；缺省使用 results/baselines_<tag>_<timestamp>。')
    parser.add_argument('--run-tag', default='smoke')
    args = parser.parse_args()

    methods = parse_csv(args.methods)
    allowed = set(AGGREGATION_METHODS) | {'reputation', 'reputation_filter',
                                      'fltrust', 'fltrust_reputation',
                                      'reputation_gated'}
    unknown = [m for m in methods if m not in allowed]
    if unknown:
        raise SystemExit(f'未知方法: {unknown}; 可选: {sorted(allowed)}')
    if args.k < 1 or args.rounds < 1:
        raise SystemExit('rounds/k 必须为正整数。')
    cfg = read_config(args.config)
    local_epochs = (args.local_epochs if args.local_epochs is not None
                    else int(cfg['selection']['local_epochs']))
    learning_rate = (args.learning_rate if args.learning_rate is not None
                     else float(cfg['selection']['learning_rate']))
    if local_epochs < 1 or learning_rate <= 0:
        raise SystemExit('local_epochs 必须为正整数，learning_rate 必须为正数。')
    direction_weight = (args.direction_weight if args.direction_weight is not None
                        else float(cfg.get('reputation', {}).get('direction_weight', 0.0)))
    reputation_alpha = (args.reputation_alpha if args.reputation_alpha is not None
                        else float(cfg['reputation']['alpha']))
    reputation_decay = (args.reputation_decay if args.reputation_decay is not None
                        else float(cfg['reputation']['decay']))
    slow_enabled = args.reputation_slow_decay is not None
    slow_decay = (args.reputation_slow_decay if slow_enabled else 0.98)
    trust_gamma = (args.trust_gamma if args.trust_gamma is not None
                   else float(cfg.get('aggregation', {}).get('trust_gamma', 1.0)))
    trust_floor = (args.trust_floor if args.trust_floor is not None
                   else float(cfg['reputation']['floor']))
    if direction_weight < 0:
        raise SystemExit('direction_weight 不能为负数。')
    if trust_gamma <= 0:
        raise SystemExit('trust_gamma 必须为正数。')
    if not 0 < trust_floor <= 1:
        raise SystemExit('trust_floor 必须在 (0, 1] 内。')
    if not 0 <= args.collusion_weight <= 1:
        raise SystemExit('collusion_weight 必须在 [0, 1] 内。')
    if not 0 < args.collusion_threshold <= 1:
        raise SystemExit('collusion_threshold 必须在 (0, 1] 内。')
    if args.server_lr <= 0:
        raise SystemExit('server_lr 必须为正数。')
    if args.attack_strength is not None and args.attack_strength <= 0:
        raise SystemExit('attack_strength 必须为正数。')
    if args.attack_noise <= 0:
        raise SystemExit('attack_noise 必须为正数。')
    if args.attack_orth_scale <= 0:
        raise SystemExit('attack_orth_scale 必须为正数。')
    if args.krum_f < 0:
        raise SystemExit('krum_f 不能为负数。')
    if args.attack_period < 1:
        raise SystemExit('attack_period 必须为正整数。')
    if args.reputation_alpha is not None and not 0 < args.reputation_alpha <= 1:
        raise SystemExit('reputation_alpha 必须在 (0, 1] 内。')
    if args.reputation_decay is not None and not 0 < args.reputation_decay <= 1:
        raise SystemExit('reputation_decay 必须在 (0, 1] 内。')
    if (args.reputation_slow_decay is not None
            and not 0 < args.reputation_slow_decay <= 1):
        raise SystemExit('reputation_slow_decay 必须在 (0, 1] 内。')
    if args.clip_factor <= 0:
        raise SystemExit('clip_factor 必须为正数。')
    if args.adaptive_clip:
        if (args.adaptive_clip_metric == 'norm_dispersion'
                and args.clip_dispersion_threshold is None):
            raise SystemExit(
                'norm_dispersion 需要 --clip-dispersion-threshold。'
            )
        if (args.adaptive_clip_metric == 'direction_separation'
                and args.clip_direction_separation_threshold is None):
            raise SystemExit(
                'direction_separation 需要 --clip-direction-separation-threshold。'
            )
        if (args.adaptive_clip_metric == 'sample_cv'
                and args.clip_sample_cv_threshold is None):
            raise SystemExit(
                'sample_cv 需要 --clip-sample-cv-threshold。'
            )
    if args.clip_factor_low <= 0 or args.clip_factor_high <= 0:
        raise SystemExit('clip_factor_low/high 必须为正数。')
    if args.clip_separation_window < 1:
        raise SystemExit('clip_separation_window 必须为正整数。')
    if args.clip_schedule_switch_round is not None:
        if args.clip_schedule_switch_round < 1:
            raise SystemExit('clip_schedule_switch_round 必须为正整数。')
        if args.clip_factor_before <= 0 or args.clip_factor_after <= 0:
            raise SystemExit('clip_factor_before/after 必须为正数。')
    if args.clip_gate_accuracy_threshold is not None:
        if not 0 < args.clip_gate_accuracy_threshold < 100:
            raise SystemExit('clip_gate_accuracy_threshold 必须在 (0, 100) 内。')
        if args.clip_gate_start_round < 2:
            raise SystemExit('clip_gate_start_round 必须 >= 2。')
        if args.clip_schedule_switch_round is not None:
            raise SystemExit('clip gate 与 clip schedule 不能同时使用。')
        if args.adaptive_clip:
            raise SystemExit('clip gate 与 adaptive_clip 不能同时使用。')
    seed = int(args.seed if args.seed is not None else cfg.get('seed', 2026))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    malicious = [] if args.attack == 'none' else [
        int(item) for item in parse_csv(args.malicious_clients)
    ]
    forced = (list(malicious)
              if args.attack != 'none' and args.attack_selection == 'forced'
              else [])
    if args.force_clients:
        forced = sorted(set(forced) | {int(item) for item in parse_csv(args.force_clients)})
    if forced and args.k < len(forced):
        raise SystemExit('k 不能小于强制客户端数量。')

    print('Loading partition...', flush=True)
    clients, val_loader, _, _ = make_loaders(cfg['partition'],
                                            partition_dir=args.partition_dir,
                                            dataset=args.dataset)
    root_loader = None
    if any(method in ('fltrust', 'fltrust_reputation') for method in methods):
        root_loader = make_root_loader(args.root_samples, args.root_seed,
                                       dataset=args.dataset)
    unknown_forced = sorted(set(forced) - set(clients))
    if unknown_forced:
        raise SystemExit(f'强制客户端不存在: {unknown_forced}')
    tag = ''.join(ch for ch in args.run_tag if ch.isalnum() or ch in '-_') or 'smoke'
    if args.output_dir:
        root = Path(args.output_dir)
        root.mkdir(parents=True, exist_ok=False)
    else:
        root = RESULTS_DIR / f'baselines_{tag}_{datetime.now():%Y%m%d_%H%M%S}'
        root.mkdir(parents=True, exist_ok=True)
    (root / 'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    manifest = vars(args).copy()
    manifest.update({'seed': seed, 'local_epochs': local_epochs,
                     'learning_rate': learning_rate,
                     'malicious_clients': malicious, 'forced_clients': forced})
    (root / 'run_manifest.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8')

    rows = []
    for method in methods:
        method_started = time.perf_counter()
        # 每个方法必须从同一初始模型、同一 batch 顺序出发，否则方法间不可比。
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        num_classes = {'cifar100': 100, 'tinyimagenet': 200}.get(args.dataset, 10)
        if args.model == 'resnet18':
            from torchvision.models import resnet18
            model = resnet18(num_classes=num_classes, weights=None).to(device)
        else:
            model = SmallCNN(num_classes=num_classes).to(device)
        criterion = nn.CrossEntropyLoss()
        selector_kwargs = dict(
            k=args.k, seed=seed,
            local_epochs=local_epochs,
            learning_rate=learning_rate,
            force_ids=forced,
        )
        if args.selector == 'reputation':
            selector = ReputationSelector(
                **selector_kwargs,
                exploration_floor=args.exploration_floor,
                score_power=args.score_power,
            )
        elif args.selector == 'fairness':
            selector = FairnessAwareReputationSelector(
                **selector_kwargs,
                exploration_floor=args.exploration_floor,
                score_power=args.score_power,
                fairness_quota=args.fairness_quota,
                quota_trust_floor=args.quota_trust_floor,
                adaptive=args.adaptive_selection,
                alert_metric=args.alert_metric,
                alert_risk_threshold=args.alert_risk_threshold,
                alert_cosine_threshold=args.alert_cosine_threshold,
                alert_min_clients=args.alert_min_clients,
                alert_score_power=args.alert_score_power,
                alert_quota_trust_floor=args.alert_quota_trust_floor,
                alert_patience=args.alert_patience,
            )
        else:
            selector = RandomSelector(**selector_kwargs)
        reputation = ReputationState(
            alpha=reputation_alpha,
            decay=reputation_decay,
            slow_decay=slow_decay,
            slow_enabled=slow_enabled,
            floor=trust_floor,
            direction_weight=direction_weight,
            direction_score_mode=args.direction_score_mode,
            risk_combine=args.risk_combine,
            collusion_weight=args.collusion_weight,
            collusion_threshold=args.collusion_threshold,
        )
        attack_cfg = AttackConfig(
            attack_type=args.attack,
            malicious_client_ids=malicious,
            start_round=1,
            end_round=10 ** 9,
            period=args.attack_period,
            strength=args.attack_strength,
            noise=args.attack_noise,
            orth_scale=args.attack_orth_scale,
            require_all_malicious=(args.attack_selection == 'forced'),
        )
        output = root / method
        output.mkdir(parents=True, exist_ok=True)
        truth_writer = AttackTruthWriter(output / 'attack_truth.csv')
        records = []
        gate_clip_decision = None
        initial_loss, initial_acc = evaluate(model, val_loader, criterion, device)
        try:
            for round_id in range(1, args.rounds + 1):
                kwargs = {}
                if method in ('trimmed_mean', 'norm_clip', 'krum', 'multi_krum',
                              'centered_clipping'):
                    kwargs = {
                        'trim_fraction': 0.2,
                        'krum_f': args.krum_f,
                        'multi_krum_m': None,
                        'clip_factor': 2.0,
                    }
                round_clip_factor = args.clip_factor
                if args.clip_gate_accuracy_threshold is not None:
                    if gate_clip_decision is None:
                        if round_id >= args.clip_gate_start_round and records:
                            early_acc = records[-1]['val_accuracy'] * 100.0
                            gate_clip_decision = (
                                args.clip_factor_low
                                if early_acc < args.clip_gate_accuracy_threshold
                                else args.clip_factor_high
                            )
                        else:
                            round_clip_factor = args.clip_factor_high
                    if gate_clip_decision is not None:
                        round_clip_factor = gate_clip_decision
                elif args.clip_schedule_switch_round is not None:
                    round_clip_factor = (
                        args.clip_factor_before
                        if round_id <= args.clip_schedule_switch_round
                        else args.clip_factor_after
                    )
                if method == 'centered_clipping':
                    # unlike norm_clip, CC should honor --clip-factor
                    kwargs['clip_factor'] = round_clip_factor
                record = run_round(
                    model, clients, val_loader, device, round_id,
                    selector=selector, attack_cfg=attack_cfg,
                    reputation=reputation, truth_writer=truth_writer,
                    aggregation_method=method,
                    aggregation_kwargs=kwargs,
                    trust_gamma=trust_gamma,
                    trust_floor=trust_floor,
                    filter_cosine_threshold=args.filter_cosine_threshold,
                    filter_bottom_k=args.filter_bottom_k,
                    filter_min_clients=args.filter_min_clients,
                    root_loader=root_loader,
                    root_local_epochs=args.root_local_epochs,
                    root_learning_rate=args.root_learning_rate,
                    hinge_threshold=args.hinge_threshold,
                    hinge_gamma=args.hinge_gamma,
                    gate_cosine_threshold=args.gate_cosine_threshold,
                    gate_min_clients=args.gate_min_clients,
                    gated_alert_cosine_threshold=args.gated_alert_cosine_threshold,
                    gated_alert_min_clients=args.gated_alert_min_clients,
                    gated_keep_k=args.gated_keep_k,
                    gated_score_mode=args.gated_score_mode,
                    clip_factor=round_clip_factor,
                    adaptive_clip=args.adaptive_clip,
                    adaptive_clip_metric=args.adaptive_clip_metric,
                    clip_dispersion_threshold=args.clip_dispersion_threshold,
                    clip_direction_separation_threshold=(
                        args.clip_direction_separation_threshold
                    ),
                    clip_sample_cv_threshold=args.clip_sample_cv_threshold,
                    clip_separation_window=args.clip_separation_window,
                    clip_factor_low=args.clip_factor_low,
                    clip_factor_high=args.clip_factor_high,
                    server_lr=args.server_lr,
                    criterion=criterion,
                )
                records.append(record)
                print(f'[{method}] round {round_id}/{args.rounds} '
                      f'acc={record["val_accuracy"]:.2%} '
                      f'comm={record["comm_bytes"]} B', flush=True)
        finally:
            truth_writer.close()

        with (output / 'round_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        summary = {
            'status': 'completed', 'method': method, 'rounds': args.rounds,
            'k': args.k, 'seed': seed, 'attack': args.attack,
            'attack_strength': args.attack_strength,
            'attack_noise': args.attack_noise,
            'attack_orth_scale': args.attack_orth_scale,
            'model': args.model,
            'krum_f': args.krum_f,
            'attack_period': args.attack_period,
            'malicious_clients': malicious, 'forced_clients': forced,
            'selector': args.selector, 'local_epochs': local_epochs,
            'attack_selection': args.attack_selection,
            'learning_rate': learning_rate,
            'exploration_floor': (args.exploration_floor
                                  if args.selector in ('reputation', 'fairness') else None),
            'fairness_quota': (args.fairness_quota
                               if args.selector == 'fairness' else None),
            'quota_trust_floor': (args.quota_trust_floor
                                  if args.selector == 'fairness' else None),
            'score_power': (args.score_power
                            if args.selector in ('reputation', 'fairness') else None),
            'adaptive_selection': (args.adaptive_selection
                                   if args.selector == 'fairness' else None),
            'alert_metric': (args.alert_metric
                             if args.adaptive_selection else None),
            'alert_risk_threshold': (args.alert_risk_threshold
                                     if args.adaptive_selection else None),
            'alert_cosine_threshold': (args.alert_cosine_threshold
                                       if args.adaptive_selection else None),
            'alert_min_clients': (args.alert_min_clients
                                  if args.adaptive_selection else None),
            'alert_score_power': (args.alert_score_power
                                  if args.adaptive_selection else None),
            'alert_quota_trust_floor': (args.alert_quota_trust_floor
                                        if args.adaptive_selection else None),
            'alert_patience': (args.alert_patience
                               if args.adaptive_selection else None),
            'reputation_alpha': reputation_alpha,
            'trust_floor': trust_floor,
            'reputation_decay': reputation_decay,
            'reputation_slow_decay': slow_decay if slow_enabled else None,
            'direction_weight': direction_weight,
            'direction_score_mode': args.direction_score_mode,
            'risk_combine': args.risk_combine,
            'collusion_weight': args.collusion_weight,
            'collusion_threshold': args.collusion_threshold,
            'server_lr': args.server_lr,
            'clip_factor': args.clip_factor,
            'adaptive_clip': args.adaptive_clip,
            'adaptive_clip_metric': args.adaptive_clip_metric,
            'clip_dispersion_threshold': args.clip_dispersion_threshold,
            'clip_direction_separation_threshold': (
                args.clip_direction_separation_threshold
            ),
            'clip_sample_cv_threshold': args.clip_sample_cv_threshold,
            'clip_schedule_switch_round': args.clip_schedule_switch_round,
            'clip_factor_before': args.clip_factor_before,
            'clip_factor_after': args.clip_factor_after,
            'clip_gate_accuracy_threshold': args.clip_gate_accuracy_threshold,
            'clip_gate_start_round': args.clip_gate_start_round,
            'clip_separation_window': args.clip_separation_window,
            'clip_factor_low': args.clip_factor_low,
            'clip_factor_high': args.clip_factor_high,
            'trust_gamma': trust_gamma,
            'filter_cosine_threshold': args.filter_cosine_threshold,
            'filter_bottom_k': args.filter_bottom_k,
            'filter_min_clients': args.filter_min_clients,
            'root_samples': args.root_samples if root_loader is not None else None,
            'root_seed': args.root_seed if root_loader is not None else None,
            'partition_dir': args.partition_dir,
            'hinge_threshold': args.hinge_threshold,
            'hinge_gamma': args.hinge_gamma,
            'gate_cosine_threshold': args.gate_cosine_threshold,
            'gate_min_clients': args.gate_min_clients,
            'gated_alert_cosine_threshold': args.gated_alert_cosine_threshold,
            'gated_alert_min_clients': args.gated_alert_min_clients,
            'gated_keep_k': args.gated_keep_k,
            'gated_score_mode': args.gated_score_mode,
            'initial_val_accuracy': initial_acc,
            'final_val_accuracy': records[-1]['val_accuracy'],
            'best_val_accuracy': max(r['val_accuracy'] for r in records),
            'total_comm_bytes': sum(r['comm_bytes'] for r in records),
            'seconds': time.perf_counter() - method_started,
        }
        (output / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        torch.save(model.state_dict(), output / 'final_model_state.pt')
        rows.append(summary)

    with (root / 'baseline_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)
    print(f'Results: {root}', flush=True)


if __name__ == '__main__':
    main()
