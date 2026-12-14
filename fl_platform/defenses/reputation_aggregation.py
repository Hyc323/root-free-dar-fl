"""信誉加权裁剪聚合（P0）。

只读取客户端更新与信誉状态，不读取攻击真值。默认权重为
``n_i / sum(n) * max(trust_i, trust_floor)``，归一化后聚合裁剪后的增量。
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import torch

from fl_platform.defenses.aggregation import AggregationResult
from fl_platform.reputation.direction import per_layer_cosine_scores


def aggregate_with_reputation(global_state, updates, reputation, *,
                              clip_factor: float = 2.0,
                              adaptive_clip: bool = False,
                              adaptive_clip_metric: str = 'norm_dispersion',
                              clip_dispersion_threshold: Optional[float] = None,
                              clip_direction_separation_threshold: Optional[float] = None,
                              clip_sample_cv_threshold: Optional[float] = None,
                              clip_separation_window: int = 1,
                              clip_factor_low: float = 1.0,
                              clip_factor_high: float = 2.0,
                              trust_floor: float = 0.1,
                              trust_gamma: float = 1.0,
                              hinge_threshold=None,
                              hinge_gamma: float = 2.0,
                              gate_cosine_threshold=None,
                              gate_min_clients: int = 1) -> AggregationResult:
    if not updates:
        raise ValueError('updates 不能为空。')
    if clip_factor <= 0:
        raise ValueError('clip_factor 必须为正数。')
    if adaptive_clip:
        if adaptive_clip_metric not in (
                'norm_dispersion', 'direction_separation', 'sample_cv'):
            raise ValueError(f'未知 adaptive_clip_metric: {adaptive_clip_metric}')
        if (adaptive_clip_metric == 'norm_dispersion'
                and clip_dispersion_threshold is None):
            raise ValueError('norm_dispersion 需要 clip_dispersion_threshold。')
        if (adaptive_clip_metric == 'direction_separation'
                and clip_direction_separation_threshold is None):
            raise ValueError(
                'direction_separation 需要 clip_direction_separation_threshold。'
            )
        if adaptive_clip_metric == 'sample_cv' and clip_sample_cv_threshold is None:
            raise ValueError('sample_cv 需要 clip_sample_cv_threshold。')
    if clip_factor_low <= 0 or clip_factor_high <= 0:
        raise ValueError('clip_factor_low/high 必须为正数。')
    if not 0.0 <= trust_floor <= 1.0:
        raise ValueError('trust_floor 必须在 [0, 1] 内。')
    if trust_gamma <= 0:
        raise ValueError('trust_gamma 必须为正数。')
    if hinge_threshold is not None and not 0.0 < hinge_threshold <= 1.0:
        raise ValueError('hinge_threshold 必须在 (0, 1] 内。')
    if hinge_gamma <= 0:
        raise ValueError('hinge_gamma 必须为正数。')
    if gate_min_clients < 1:
        raise ValueError('gate_min_clients 必须为正整数。')

    started = time.perf_counter()
    versions = {int(packet['global_model_version']) for packet in updates}
    if len(versions) != 1:
        raise ValueError('同一轮上传更新必须基于相同的全局模型版本。')
    client_ids = [int(packet['client_id']) for packet in updates]
    if len(set(client_ids)) != len(client_ids):
        raise ValueError('本轮存在重复的 client_id。')

    names = list(global_state.keys())
    total_samples = sum(int(packet['n_samples']) for packet in updates)
    if total_samples <= 0:
        raise ValueError('本轮总样本量必须为正数。')

    norms = []
    for packet in updates:
        delta = packet['delta_model']
        if set(delta) != set(names):
            raise ValueError(f"客户端 {packet['client_id']} 的参数名不一致。")
        norm = sum(float(value.square().sum()) for value in delta.values()) ** 0.5
        norms.append(norm)
    norms_t = torch.tensor(norms, dtype=torch.float32)
    median_norm = float(norms_t.median())
    norm_dispersion = 0.0
    direction_separation = 0.0
    separation_for_decision = 0.0
    sample_cv = 0.0
    effective_clip_factor = float(clip_factor)
    if adaptive_clip:
        if adaptive_clip_metric == 'direction_separation':
            cosine_scores = per_layer_cosine_scores(
                updates, mode=getattr(reputation, 'direction_score_mode', 'mean')
            )
            cosine_values = np.asarray(list(cosine_scores.values()), dtype=float)
            if cosine_values.size >= 2:
                center = float(np.median(cosine_values))
                mad = float(np.median(np.abs(cosine_values - center)))
                scale = max(1.4826 * mad, 0.01)
                direction_separation = float(
                    (center - cosine_values.min()) / (3.0 * scale)
                )
            separation_for_decision = direction_separation
            window = max(int(clip_separation_window), 1)
            history = getattr(reputation, 'separation_history', None)
            if history is not None:
                history.append(direction_separation)
                del history[:-20]
                if len(history) >= window:
                    separation_for_decision = float(
                        np.median(history[-window:])
                    )
            use_low = separation_for_decision < float(
                clip_direction_separation_threshold
            )
        elif adaptive_clip_metric == 'sample_cv':
            sample_values = np.asarray(
                [float(packet['n_samples']) for packet in updates], dtype=float
            )
            sample_cv = float(
                sample_values.std() / max(sample_values.mean(), 1e-12)
            )
            use_low = sample_cv > float(clip_sample_cv_threshold)
        else:
            q25, q75 = torch.quantile(
                norms_t, torch.tensor([0.25, 0.75], dtype=torch.float32)
            ).tolist()
            norm_dispersion = float(
                (q75 - q25) / max(median_norm, 1e-12)
            )
            use_low = norm_dispersion > float(clip_dispersion_threshold)
        effective_clip_factor = (
            float(clip_factor_low) if use_low else float(clip_factor_high)
        )
    clip_threshold = float(effective_clip_factor * median_norm)

    trust = reputation.get_scores(client_ids)
    hinge_alert = None
    hinge_count = 0
    hinge_scores = {}
    if hinge_threshold is not None:
        if gate_cosine_threshold is None:
            hinge_alert = True
        else:
            hinge_scores = per_layer_cosine_scores(updates)
            if hinge_scores:
                hinge_count = sum(
                    1 for score in hinge_scores.values()
                    if score <= gate_cosine_threshold
                )
                hinge_alert = hinge_count >= gate_min_clients
            else:
                hinge_alert = False

    raw_weights = []
    hinge_penalties = {}
    for packet in updates:
        client_id = int(packet['client_id'])
        base = int(packet['n_samples']) / total_samples
        trust_value = max(float(trust[client_id]), trust_floor)
        penalty = 1.0
        if hinge_threshold is not None and hinge_alert and trust_value < hinge_threshold:
            penalty = (trust_value / hinge_threshold) ** hinge_gamma
        hinge_penalties[client_id] = penalty
        raw_weights.append(base * (trust_value ** trust_gamma) * penalty)
    weight_sum = sum(raw_weights)
    if weight_sum <= 0:
        raw_weights = [1.0 / len(updates)] * len(updates)
        weight_sum = 1.0
    weights = {int(packet['client_id']): raw_weights[index] / weight_sum
               for index, packet in enumerate(updates)}

    new_state = {name: torch.zeros_like(value) for name, value in global_state.items()}
    clipped_clients = []
    for index, packet in enumerate(updates):
        norm = norms[index]
        scale = 1.0 if clip_threshold <= 0 else min(1.0, clip_threshold / max(norm, 1e-12))
        if scale < 1.0:
            clipped_clients.append(int(packet['client_id']))
        weight = weights[int(packet['client_id'])]
        for name in names:
            if new_state[name].dtype.is_floating_point:
                new_state[name].add_(packet['delta_model'][name], alpha=weight * scale)
            elif index == 0:
                # Integer buffers (BatchNorm counters) are copied from the first
                # client; they are counters, not parameters to be averaged.
                new_state[name].copy_(packet['delta_model'][name])
    for name, value in global_state.items():
        new_state[name] = value + new_state[name]

    info = {
        'method': 'reputation',
        'n_clients': len(updates),
        'selected_clients': client_ids,
        'excluded_clients': [],
        'weight_semantics': 'reputation_sample_weighted_clipped',
        'clip_factor': clip_factor,
        'effective_clip_factor': effective_clip_factor,
        'norm_dispersion': norm_dispersion,
        'direction_separation': direction_separation,
        'separation_for_decision': separation_for_decision,
        'sample_cv': sample_cv,
        'clip_threshold': clip_threshold,
        'clipped_clients': clipped_clients,
        'trust_scores': trust,
        'trust_floor': trust_floor,
        'trust_gamma': trust_gamma,
        'hinge_threshold': hinge_threshold,
        'hinge_gamma': hinge_gamma,
        'gate_cosine_threshold': gate_cosine_threshold,
        'gate_min_clients': gate_min_clients,
        'hinge_alert': hinge_alert,
        'hinge_alert_count': hinge_count,
        'hinge_penalties': hinge_penalties,
        'hinge_scores': hinge_scores,
        'aggregation_seconds': time.perf_counter() - started,
    }
    return AggregationResult(new_state=new_state, weights=weights, info=info)
