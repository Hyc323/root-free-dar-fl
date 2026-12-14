"""攻击触发的强聚合。

正常轮保持 reputation 软权重；当当前轮出现方向异常时，只保留方向分数
最高的 ``keep_k`` 个客户端，再对保留客户端做 reputation 聚合。
"""
from __future__ import annotations

from fl_platform.defenses.reputation_aggregation import aggregate_with_reputation
from fl_platform.reputation.direction import per_layer_cosine_scores


def aggregate_with_gated_reputation(global_state, updates, reputation, *,
                                    clip_factor: float = 2.0,
                                    trust_floor: float = 0.1,
                                    trust_gamma: float = 1.0,
                                    alert_cosine_threshold: float = -0.05,
                                    alert_min_clients: int = 1,
                                    keep_k: int = 6,
                                    score_mode: str = 'direction'):
    if not updates:
        raise ValueError('updates 不能为空。')
    if alert_min_clients < 1:
        raise ValueError('alert_min_clients 必须为正整数。')
    if keep_k < 2:
        raise ValueError('keep_k 必须至少为 2。')
    if score_mode not in ('direction', 'combined'):
        raise ValueError("score_mode 必须是 'direction' 或 'combined'。")

    scores = per_layer_cosine_scores(updates)
    alert_count = 0
    if scores:
        alert_count = sum(1 for value in scores.values()
                          if value <= alert_cosine_threshold)
    alert = alert_count >= alert_min_clients

    kept = list(updates)
    filtered = []
    if alert and scores and len(updates) > keep_k:
        trust = reputation.get_scores([int(p['client_id']) for p in updates])
        def rank_value(packet):
            client_id = int(packet['client_id'])
            direction = scores.get(client_id, 1.0)
            if score_mode == 'combined':
                return direction * max(float(trust[client_id]), trust_floor)
            return direction
        kept = sorted(updates, key=rank_value, reverse=True)[:keep_k]
        kept_ids = {int(p['client_id']) for p in kept}
        filtered = [int(p['client_id']) for p in updates
                    if int(p['client_id']) not in kept_ids]

    result = aggregate_with_reputation(
        global_state, kept, reputation,
        clip_factor=clip_factor,
        trust_floor=trust_floor,
        trust_gamma=trust_gamma,
    )
    result.info.update({
        'method': 'reputation_gated',
        'gated_alert': alert,
        'gated_alert_count': alert_count,
        'gated_keep_k': keep_k,
        'gated_score_mode': score_mode,
        'gated_filtered_clients': sorted(filtered),
        'gated_direction_scores': scores,
    })
    return result
