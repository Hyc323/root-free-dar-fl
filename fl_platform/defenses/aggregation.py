"""成员 D：同步 FedAvg 的鲁棒聚合与简单防御。

所有方法只处理客户端上传的参数增量 ``delta_model``，不直接修改绝对模型参数。
默认 ``fedavg`` 直接复用 A 的 ``aggregate_updates``，保证无攻击基线与原平台一致。

权重语义：
- ``fedavg`` / ``norm_clip``：按样本量加权，``weights`` 是真实聚合权重；
- ``mean``：等权平均，``weights`` 是 1/n；
- ``krum`` / ``multi_krum``：``weights`` 是选择权重（选中 1/m，未选中 0），
  不是样本量权重；
- ``median`` / ``trimmed_mean``：没有逐客户端权重，``weights`` 返回 ``None``。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from fl_platform.fedavg import aggregate_updates

AGGREGATION_METHODS = (
    'fedavg',
    'mean',
    'median',
    'trimmed_mean',
    'krum',
    'multi_krum',
    'norm_clip',
    'centered_clipping',
)

# Centered clipping keeps the previous aggregate as its center across rounds.
# Each experiment runs in its own process, so a module-level slot is sufficient.
_CC_CENTER: Optional[torch.Tensor] = None

WEIGHT_SEMANTICS = {
    'fedavg': 'sample_weighted',
    'mean': 'uniform_mean',
    'median': 'none',
    'trimmed_mean': 'none',
    'krum': 'uniform_selection',
    'multi_krum': 'uniform_selection',
    'norm_clip': 'sample_weighted_clipped',
    'centered_clipping': 'sample_weighted_clipped_centered',
}


@dataclass
class AggregationResult:
    """一次聚合的结果；``weights`` 为 None 表示该方法没有逐客户端权重。"""

    new_state: Dict[str, torch.Tensor]
    weights: Optional[Dict[int, float]]
    info: dict


def _validate_updates(global_state, updates) -> tuple[list[str], list[int]]:
    """检查版本、客户端 ID、参数名、形状、样本量和有限值。"""
    if not updates:
        raise ValueError('updates 不能为空。')

    versions = {int(packet['global_model_version']) for packet in updates}
    if len(versions) != 1:
        raise ValueError('同一轮上传更新必须基于相同的全局模型版本。')

    client_ids = [int(packet['client_id']) for packet in updates]
    if len(set(client_ids)) != len(client_ids):
        raise ValueError('本轮存在重复的 client_id。')

    names = list(global_state.keys())
    for packet in updates:
        delta = packet['delta_model']
        if set(delta) != set(names):
            raise ValueError(f"客户端 {packet['client_id']} 的参数名与全局模型不一致。")
        if int(packet['n_samples']) <= 0:
            raise ValueError(f"客户端 {packet['client_id']} 的 n_samples 必须为正数。")
        for name in names:
            value = delta[name]
            if tuple(value.shape) != tuple(global_state[name].shape):
                raise ValueError(
                    f"客户端 {packet['client_id']} 的参数 {name} 形状不一致："
                    f"{tuple(value.shape)} != {tuple(global_state[name].shape)}。"
                )
            if not torch.isfinite(value).all():
                raise ValueError(f"客户端 {packet['client_id']} 的参数 {name} 含 NaN/Inf。")
    return names, client_ids


def _flatten(updates, names: list[str]) -> torch.Tensor:
    """按固定参数顺序展平成 [n_clients, n_parameters]。"""
    return torch.stack([
        torch.cat([
            packet['delta_model'][name].detach().to(torch.float32).reshape(-1)
            for name in names
        ])
        for packet in updates
    ])


def _unflatten(global_state, delta: torch.Tensor, names: list[str]) -> Dict[str, torch.Tensor]:
    """把聚合后的增量写回 state_dict，返回新模型状态。"""
    new_state = {}
    offset = 0
    for name in names:
        parameter = global_state[name]
        count = parameter.numel()
        piece = delta[offset:offset + count].reshape(parameter.shape)
        new_state[name] = parameter + piece.to(parameter.dtype)
        offset += count
    if offset != delta.numel():
        raise ValueError('聚合向量长度与模型参数总量不一致。')
    return new_state


def _sample_weights(updates) -> Dict[int, float]:
    total = sum(int(packet['n_samples']) for packet in updates)
    if total <= 0:
        raise ValueError('本轮总样本量必须为正数。')
    return {int(packet['client_id']): int(packet['n_samples']) / total
            for packet in updates}


def _coordinate_median(flat: torch.Tensor) -> torch.Tensor:
    """逐坐标中位数；偶数个客户端时取中间两个值的平均。"""
    count = flat.shape[0]
    sorted_flat, _ = torch.sort(flat, dim=0)
    if count % 2 == 1:
        return sorted_flat[count // 2]
    return 0.5 * (sorted_flat[count // 2 - 1] + sorted_flat[count // 2])


def _krum_scores(flat: torch.Tensor, f: int) -> torch.Tensor:
    """Krum 分数：到最近 n-f-2 个其他客户端的平方距离之和。"""
    count = flat.shape[0]
    neighbors = count - f - 2
    if neighbors < 1:
        raise ValueError(
            f'Krum 要求 n >= 2f+3；当前 n={count}, f={f}，不满足。'
        )
    squared = torch.cdist(flat, flat, p=2).square()
    squared.fill_diagonal_(float('inf'))
    nearest, _ = torch.sort(squared, dim=1)
    return nearest[:, :neighbors].sum(dim=1)


def _aggregate_impl(global_state, updates, method: str, *,
                    trim_fraction: float, krum_f: int,
                    multi_krum_m: Optional[int], clip_factor: float):
    names, client_ids = _validate_updates(global_state, updates)
    count = len(updates)
    flat = _flatten(updates, names)

    weights: Optional[Dict[int, float]]
    info = {
        'method': method,
        'n_clients': count,
        'selected_clients': list(client_ids),
        'excluded_clients': [],
        'weight_semantics': WEIGHT_SEMANTICS[method],
    }

    if method == 'mean':
        delta = flat.mean(dim=0)
        weights = {client_id: 1.0 / count for client_id in client_ids}

    elif method == 'median':
        delta = _coordinate_median(flat)
        weights = None

    elif method == 'trimmed_mean':
        if not 0.0 <= trim_fraction < 0.5:
            raise ValueError('trim_fraction 必须在 [0, 0.5) 内。')
        trim_k = int(math.floor(trim_fraction * count))
        if 2 * trim_k >= count:
            raise ValueError(
                f'Trimmed Mean 每侧裁剪 {trim_k} 个后没有剩余客户端。'
            )
        sorted_flat, _ = torch.sort(flat, dim=0)
        delta = sorted_flat[trim_k:count - trim_k].mean(dim=0)
        weights = None
        info['trim_fraction'] = trim_fraction
        info['trim_k'] = trim_k

    elif method in ('krum', 'multi_krum'):
        if krum_f < 0:
            raise ValueError('krum_f 不能为负数。')
        if count < 2 * krum_f + 3:
            raise ValueError(
                f'Krum 要求 n >= 2f+3；当前 n={count}, f={krum_f}，不满足。'
            )
        scores = _krum_scores(flat, krum_f)
        if method == 'krum':
            select_m = 1
        else:
            select_m = count - krum_f if multi_krum_m is None else int(multi_krum_m)
            if not 1 <= select_m <= count - krum_f:
                raise ValueError(
                    f'multi_krum_m 必须在 [1, n-f] 内；当前 m={select_m}, '
                    f'n={count}, f={krum_f}。'
                )
        selected_index = torch.argsort(scores)[:select_m].tolist()
        selected_ids = [client_ids[index] for index in selected_index]
        delta = flat[selected_index].mean(dim=0)
        weights = {client_id: (1.0 / select_m if client_id in selected_ids else 0.0)
                   for client_id in client_ids}
        info['selected_clients'] = selected_ids
        info['excluded_clients'] = [client_id for client_id in client_ids
                                    if client_id not in selected_ids]
        info['krum_f'] = krum_f
        info['multi_krum_m'] = select_m
        info['krum_scores'] = {client_id: float(scores[index])
                               for index, client_id in enumerate(client_ids)}

    elif method == 'norm_clip':
        if clip_factor <= 0:
            raise ValueError('clip_factor 必须为正数。')
        norms = torch.linalg.vector_norm(flat, dim=1)
        median_norm = float(norms.median())
        threshold = float(clip_factor * median_norm)
        if threshold <= 0:
            scale = torch.ones_like(norms)
        else:
            scale = torch.clamp(threshold / norms.clamp_min(1e-12), max=1.0)
        clipped_ids = [client_ids[index] for index in range(count)
                       if float(norms[index]) > threshold]
        sample_weights = _sample_weights(updates)
        weighted = flat * scale.unsqueeze(1)
        delta = torch.zeros_like(weighted[0])
        for index, client_id in enumerate(client_ids):
            delta.add_(weighted[index], alpha=sample_weights[client_id])
        weights = sample_weights
        info['clip_factor'] = clip_factor
        info['clip_threshold'] = threshold
        info['clipped_clients'] = clipped_ids

    elif method == 'centered_clipping':
        # Karimireddy et al. (2021): clip each update's deviation from a center
        # around the previous aggregate, with an adaptive radius
        # tau = clip_factor * median ||delta_i - center||.
        if clip_factor <= 0:
            raise ValueError('clip_factor 必须为正数。')
        global _CC_CENTER
        if _CC_CENTER is None or _CC_CENTER.numel() != flat.shape[1]:
            center = torch.zeros(flat.shape[1], dtype=flat.dtype, device=flat.device)
        else:
            center = _CC_CENTER.to(device=flat.device, dtype=flat.dtype)
        deviation = flat - center.unsqueeze(0)
        norms = torch.linalg.vector_norm(deviation, dim=1)
        median_norm = float(norms.median())
        threshold = float(clip_factor * median_norm)
        if threshold <= 0:
            scale = torch.ones_like(norms)
        else:
            scale = torch.clamp(threshold / norms.clamp_min(1e-12), max=1.0)
        clipped = center.unsqueeze(0) + deviation * scale.unsqueeze(1)
        clipped_ids = [client_ids[index] for index in range(count)
                       if float(norms[index]) > threshold]
        sample_weights = _sample_weights(updates)
        delta = torch.zeros_like(clipped[0])
        for index, client_id in enumerate(client_ids):
            delta.add_(clipped[index], alpha=sample_weights[client_id])
        weights = sample_weights
        _CC_CENTER = delta.detach().clone()
        info['clip_factor'] = clip_factor
        info['clip_threshold'] = threshold
        info['clipped_clients'] = clipped_ids
        info['center_norm'] = float(torch.linalg.vector_norm(center))

    else:
        raise ValueError(f'未知聚合方法：{method}')

    new_state = _unflatten(global_state, delta, names)
    return new_state, weights, info


def aggregate_with_defense(global_state, updates, method: str = 'fedavg', *,
                           defense: Optional[str] = None,
                           trim_fraction: float = 0.2,
                           krum_f: int = 2,
                           multi_krum_m: Optional[int] = None,
                           clip_factor: float = 2.0) -> AggregationResult:
    """对一轮上传更新做聚合。

    ``defense`` 目前只接受 ``None`` 或 ``'none'``。检测-过滤防御依赖 C 的
    检测器，本轮 D 不启用；传入其他值会明确报错，避免把未验证的防御当成结果。
    """
    if defense not in (None, 'none'):
        raise NotImplementedError(
            '检测-过滤防御需要 C 的检测器；本轮 D 只验证鲁棒聚合。'
        )

    method = method.lower()
    if method not in AGGREGATION_METHODS:
        raise ValueError(f'未知聚合方法：{method}；可选：{AGGREGATION_METHODS}')

    started = time.perf_counter()
    names, client_ids = _validate_updates(global_state, updates)

    if method == 'fedavg':
        # 直接调用 A 的实现，保证默认基线与原平台逐位一致。
        new_state, weights = aggregate_updates(global_state, updates)
        info = {
            'method': 'fedavg',
            'n_clients': len(updates),
            'selected_clients': list(client_ids),
            'excluded_clients': [],
            'weight_semantics': WEIGHT_SEMANTICS['fedavg'],
        }
    else:
        new_state, weights, info = _aggregate_impl(
            global_state, updates, method,
            trim_fraction=trim_fraction, krum_f=krum_f,
            multi_krum_m=multi_krum_m, clip_factor=clip_factor,
        )

    info['aggregation_seconds'] = time.perf_counter() - started
    return AggregationResult(new_state=new_state, weights=weights, info=info)
