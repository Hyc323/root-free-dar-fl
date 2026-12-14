"""可复用的联邦学习单轮执行器（P0）。

把原 ``train_fedavg_clients.py`` 中的单轮逻辑抽出来，便于 Pareto runner
复用；原有命令行入口保持不变。
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn

from fl_platform.attacks import apply_round_attack
from fl_platform.defenses import (
    aggregate_with_defense, aggregate_with_filtered_reputation,
    aggregate_with_fltrust, aggregate_with_gated_reputation,
    aggregate_with_reputation,
)
from fl_platform.fedavg import train_client
from fl_platform.training_evaluation import evaluate


def _state_bytes(state: Dict[str, torch.Tensor]) -> int:
    return sum(int(value.numel()) * int(value.element_size()) for value in state.values())


def run_round(global_model, clients, val_loader, device, round_id, *,
              selector, attack_cfg, reputation, truth_writer=None,
              clip_factor: float = 2.0,
              adaptive_clip: bool = False,
              adaptive_clip_metric: str = 'norm_dispersion',
              clip_dispersion_threshold=None,
              clip_direction_separation_threshold=None,
              clip_sample_cv_threshold=None,
              clip_separation_window: int = 1,
              clip_factor_low: float = 1.0,
              clip_factor_high: float = 2.0,
              trust_floor: float = 0.1,
              trust_gamma: float = 1.0,
              filter_cosine_threshold=None, filter_bottom_k: int = 0,
              filter_min_clients: int = 3,
              root_loader=None, root_local_epochs: int = 1,
              root_learning_rate: float = 0.01,
              hinge_threshold=None, hinge_gamma: float = 2.0,
              gate_cosine_threshold=None, gate_min_clients: int = 1,
              gated_alert_cosine_threshold: float = -0.05,
              gated_alert_min_clients: int = 1,
              gated_keep_k: int = 6,
              gated_score_mode: str = 'direction',
              aggregation_method: str = 'reputation',
              aggregation_kwargs: Optional[dict] = None,
              server_lr: float = 1.0,
              momentum: float = 0.9, criterion=None) -> dict:
    """执行一轮：选择 -> 本地训练 -> 攻击注入 -> 信誉聚合 -> 评价。"""
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    started = time.perf_counter()
    snapshot = {name: value.detach().cpu().clone()
                for name, value in global_model.state_dict().items()}

    selection = selector.select(sorted(clients.keys()), round_id, reputation)
    if not selection.plans:
        raise ValueError('选择器没有返回任何客户端。')

    if attack_cfg.attack_type != 'none' and attack_cfg.require_all_malicious:
        selected = set(selection.selected_ids)
        missing = sorted(set(attack_cfg.malicious_client_ids) - selected)
        if missing:
            raise ValueError(
                f'恶意客户端 {missing} 未被本轮选择；请调整选择器或攻击窗口。'
            )

    updates = []
    for plan in selection.plans:
        if plan.client_id not in clients:
            raise ValueError(f'未知客户端 {plan.client_id}。')
        packet = train_client(
            snapshot, clients[plan.client_id], device, round_id, plan.client_id,
            learning_rate=plan.learning_rate,
            local_epochs=plan.local_epochs,
            momentum=momentum,
        )
        updates.append(packet)

    apply_round_attack(attack_cfg, round_id, updates, truth_writer)

    norm_values = np.asarray(
        [float(packet['update_norm']) for packet in updates], dtype=float
    )
    norm_median = float(np.median(norm_values))
    norm_q25, norm_q75 = np.percentile(norm_values, [25, 75])
    norm_iqr_ratio = float(
        (norm_q75 - norm_q25) / max(norm_median, 1e-12)
    )

    root_packet = None
    if aggregation_method in ('fltrust', 'fltrust_reputation'):
        if root_loader is None:
            raise ValueError('FLTrust 聚合需要 root_loader。')
        root_packet = train_client(
            snapshot, root_loader, device, round_id, -1,
            learning_rate=root_learning_rate,
            local_epochs=root_local_epochs,
            momentum=momentum,
        )

    aggregation_kwargs = dict(aggregation_kwargs or {})
    if aggregation_method == 'reputation':
        aggregation = aggregate_with_reputation(
            snapshot, updates, reputation,
            clip_factor=clip_factor,
            adaptive_clip=adaptive_clip,
            adaptive_clip_metric=adaptive_clip_metric,
            clip_dispersion_threshold=clip_dispersion_threshold,
            clip_direction_separation_threshold=clip_direction_separation_threshold,
            clip_sample_cv_threshold=clip_sample_cv_threshold,
            clip_separation_window=clip_separation_window,
            clip_factor_low=clip_factor_low,
            clip_factor_high=clip_factor_high,
            trust_floor=trust_floor,
            trust_gamma=trust_gamma,
            hinge_threshold=hinge_threshold,
            hinge_gamma=hinge_gamma,
            gate_cosine_threshold=gate_cosine_threshold,
            gate_min_clients=gate_min_clients,
        )
    elif aggregation_method == 'reputation_filter':
        aggregation = aggregate_with_filtered_reputation(
            snapshot, updates, reputation,
            clip_factor=clip_factor,
            trust_floor=trust_floor,
            trust_gamma=trust_gamma,
            filter_cosine_threshold=filter_cosine_threshold,
            filter_bottom_k=filter_bottom_k,
            filter_min_clients=filter_min_clients,
        )
    elif aggregation_method == 'reputation_gated':
        aggregation = aggregate_with_gated_reputation(
            snapshot, updates, reputation,
            clip_factor=clip_factor,
            trust_floor=trust_floor,
            trust_gamma=trust_gamma,
            alert_cosine_threshold=gated_alert_cosine_threshold,
            alert_min_clients=gated_alert_min_clients,
            keep_k=gated_keep_k,
            score_mode=gated_score_mode,
        )
    elif aggregation_method in ('fltrust', 'fltrust_reputation'):
        aggregation = aggregate_with_fltrust(
            snapshot, updates, root_packet['delta_model'], reputation,
            mode=aggregation_method,
            clip_factor=clip_factor,
            trust_floor=trust_floor,
        )
    else:
        aggregation = aggregate_with_defense(
            snapshot, updates, method=aggregation_method,
            **aggregation_kwargs,
        )
    if server_lr != 1.0:
        aggregation.new_state = {
            name: snapshot[name] + server_lr * (value - snapshot[name])
            for name, value in aggregation.new_state.items()
        }
    global_model.load_state_dict(aggregation.new_state)
    val_loss, val_accuracy = evaluate(global_model, val_loader, criterion, device)
    reputation.update_from_updates(updates)

    record = {
        'round': round_id,
        'global_model_version': round_id,
        'selected_clients': ';'.join(str(item) for item in selection.selected_ids),
        'n_selected': len(selection.selected_ids),
        'val_loss': float(val_loss),
        'val_accuracy': float(val_accuracy),
        'comm_bytes': _state_bytes(snapshot) * len(updates),
        'norm_median': norm_median,
        'norm_iqr_ratio': norm_iqr_ratio,
        'aggregation_method': aggregation.info.get('method', aggregation_method),
        'effective_clip_factor': aggregation.info.get('effective_clip_factor'),
        'norm_dispersion': aggregation.info.get('norm_dispersion'),
        'direction_separation': aggregation.info.get('direction_separation'),
        'separation_for_decision': aggregation.info.get('separation_for_decision'),
        'sample_cv': aggregation.info.get('sample_cv'),
        'aggregation_seconds': float(aggregation.info.get('aggregation_seconds', 0.0)),
        'clipped_clients': ';'.join(
            str(item) for item in aggregation.info.get('clipped_clients', [])
        ),
        'trust_scores': ';'.join(
            f'{client_id}:{score:.4f}'
            for client_id, score in sorted(aggregation.info.get('trust_scores', {}).items())
        ),
        'risk_scores': ';'.join(
            f'{client_id}:{score:.4f}'
            for client_id, score in sorted(getattr(reputation, 'risk', {}).items())
        ),
        'direction_cosines': ';'.join(
            f'{client_id}:{score:.6f}'
            for client_id, score in sorted(getattr(reputation, 'last_cosines', {}).items())
        ),
        'collusion_scores': ';'.join(
            f'{client_id}:{score:.6f}'
            for client_id, score in sorted(getattr(reputation, 'last_collusion', {}).items())
        ),
        'attack_alert': int(selection.info.get('attack_alert', 0)),
        'alert_count': int(selection.info.get('alert_count', 0)),
        'effective_score_power': float(selection.info.get('effective_score_power', 1.0)),
        'hinge_alert': int(aggregation.info.get('hinge_alert') or 0),
        'hinge_alert_count': int(aggregation.info.get('hinge_alert_count', 0)),
        'gated_alert': int(aggregation.info.get('gated_alert', 0)),
        'gated_filtered_clients': ';'.join(
            str(item) for item in aggregation.info.get('gated_filtered_clients', [])
        ),
        'filtered_clients': ';'.join(
            str(item) for item in aggregation.info.get('filtered_clients', [])
        ),
        'fltrust_fallback': int(aggregation.info.get('fltrust_fallback', 0)),
        'fltrust_scores': ';'.join(
            f'{client_id}:{score:.6f}'
            for client_id, score in sorted(aggregation.info.get('fltrust_scores', {}).items())
        ),
        'root_train_accuracy': (float(root_packet['local_train_accuracy'])
                                if root_packet is not None else ''),
        'client_weights': '' if aggregation.weights is None else ';'.join(
            f'{client_id}:{float(weight):.6f}'
            for client_id, weight in sorted(aggregation.weights.items())
        ),
        'round_seconds': time.perf_counter() - started,
    }
    return record
