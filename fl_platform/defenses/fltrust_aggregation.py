"""FLTrust 风格聚合，可与现有信誉软权重组合。"""
from __future__ import annotations

import time
from typing import Optional

import torch

from fl_platform.defenses.aggregation import AggregationResult
from fl_platform.reputation.fltrust import fltrust_cosine_scores


def aggregate_with_fltrust(global_state, updates, root_delta, reputation=None, *,
                           mode: str = 'fltrust',
                           clip_factor: float = 2.0,
                           trust_floor: float = 0.1,
                           sample_weight: bool = False) -> AggregationResult:
    if not updates:
        raise ValueError('updates 不能为空。')
    if mode not in ('fltrust', 'fltrust_reputation'):
        raise ValueError("mode 必须是 'fltrust' 或 'fltrust_reputation'。")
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
        norms.append(sum(float(value.square().sum()) for value in delta.values()) ** 0.5)
    median_norm = float(torch.tensor(norms).median())
    clip_threshold = float(clip_factor * median_norm)

    fltrust = fltrust_cosine_scores(updates, root_delta)
    fallback = False
    if not fltrust or sum(fltrust.values()) <= 0:
        fltrust = {int(packet['client_id']): 1.0 for packet in updates}
        fallback = True

    rep_scores = {}
    if mode == 'fltrust_reputation':
        if reputation is None:
            raise ValueError('fltrust_reputation 需要 reputation。')
        rep_scores = reputation.get_scores(client_ids)

    raw = []
    for packet in updates:
        client_id = int(packet['client_id'])
        base = int(packet['n_samples']) / total_samples if sample_weight else 1.0 / len(updates)
        value = fltrust[client_id]
        if mode == 'fltrust_reputation':
            value *= max(float(rep_scores[client_id]), trust_floor)
        raw.append(base * value)
    total = sum(raw)
    if total <= 0:
        raw = [1.0 / len(updates)] * len(updates)
        total = 1.0
    weights = {int(packet['client_id']): raw[index] / total
               for index, packet in enumerate(updates)}

    new_state = {name: torch.zeros_like(value) for name, value in global_state.items()}
    clipped_clients = []
    for index, packet in enumerate(updates):
        scale = 1.0 if clip_threshold <= 0 else min(1.0, clip_threshold / max(norms[index], 1e-12))
        if scale < 1.0:
            clipped_clients.append(int(packet['client_id']))
        weight = weights[int(packet['client_id'])]
        for name in names:
            new_state[name].add_(packet['delta_model'][name], alpha=weight * scale)
    for name, value in global_state.items():
        new_state[name] = value + new_state[name]

    info = {
        'method': mode,
        'n_clients': len(updates),
        'selected_clients': client_ids,
        'excluded_clients': [],
        'weight_semantics': 'fltrust' if mode == 'fltrust' else 'fltrust_reputation',
        'clip_factor': clip_factor,
        'clip_threshold': clip_threshold,
        'clipped_clients': clipped_clients,
        'fltrust_scores': fltrust,
        'fltrust_fallback': fallback,
        'sample_weight': sample_weight,
        'aggregation_seconds': time.perf_counter() - started,
    }
    if mode == 'fltrust_reputation':
        info['reputation_scores'] = rep_scores
    return AggregationResult(new_state=new_state, weights=weights, info=info)
