"""两阶段过滤 + 信誉聚合。

第一阶段用当前轮更新的逐层方向一致性过滤明显反向的客户端；
第二阶段对保留客户端做裁剪 + 信誉加权。过滤只看更新，不读取攻击真值。
"""
from __future__ import annotations

from typing import Optional

from fl_platform.defenses.reputation_aggregation import aggregate_with_reputation
from fl_platform.reputation.direction import per_layer_cosine_scores


def aggregate_with_filtered_reputation(global_state, updates, reputation, *,
                                       clip_factor: float = 2.0,
                                       trust_floor: float = 0.1,
                                       trust_gamma: float = 1.0,
                                       filter_cosine_threshold: Optional[float] = None,
                                       filter_bottom_k: int = 0,
                                       filter_min_clients: int = 3):
    if not updates:
        raise ValueError('updates 不能为空。')
    if filter_bottom_k < 0:
        raise ValueError('filter_bottom_k 不能为负数。')
    if filter_min_clients < 1:
        raise ValueError('filter_min_clients 必须为正整数。')

    direction_scores = per_layer_cosine_scores(updates)
    kept = list(updates)
    fallback = False

    if direction_scores and filter_cosine_threshold is not None:
        candidates = [
            packet for packet in kept
            if direction_scores[int(packet['client_id'])] >= filter_cosine_threshold
        ]
        if len(candidates) >= filter_min_clients:
            kept = candidates
        else:
            fallback = True

    if direction_scores and filter_bottom_k > 0 and len(kept) - filter_bottom_k >= filter_min_clients:
        kept = sorted(
            kept,
            key=lambda packet: direction_scores[int(packet['client_id'])],
            reverse=True,
        )[:len(kept) - filter_bottom_k]

    result = aggregate_with_reputation(
        global_state, kept, reputation,
        clip_factor=clip_factor,
        trust_floor=trust_floor,
        trust_gamma=trust_gamma,
    )
    kept_ids = {int(packet['client_id']) for packet in kept}
    result.info.update({
        'method': 'reputation_filter',
        'filter_cosine_threshold': filter_cosine_threshold,
        'filter_bottom_k': filter_bottom_k,
        'filter_min_clients': filter_min_clients,
        'filter_fallback': fallback,
        'filtered_clients': sorted(
            int(packet['client_id']) for packet in updates
            if int(packet['client_id']) not in kept_ids
        ),
        'direction_scores': direction_scores,
    })
    return result
