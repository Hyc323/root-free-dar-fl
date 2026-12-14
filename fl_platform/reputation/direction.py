"""逐层方向一致性分数（无攻击真值）。

对每个参数层，以所有客户端更新的 coordinate-wise median 为参考，
计算每个客户端该层的 cosine；再按 ``mode`` 聚合为客户端分数。
sign-flip 会在所有层一致反向，因此该分数明显偏低。

极强 Non-IID 下正常客户端的方向也会分散，均值可能被少数层稀释；
``negfrac``/``rank``/``q25`` 等统计量专门利用“攻击者在所有层都靠后”
这一更稳定的结构。
"""
from __future__ import annotations

from typing import Dict, Iterable

import torch
import torch.nn.functional as F

SCORE_MODES = ('mean', 'median', 'min', 'q25', 'negfrac', 'rank',
               'loo', 'pairwise')


def per_layer_cosine_scores(updates: Iterable[dict],
                            mode: str = 'mean') -> Dict[int, float]:
    updates = list(updates)
    if not updates:
        return {}
    deltas = [packet.get('delta_model') for packet in updates]
    if any(delta is None for delta in deltas):
        return {}
    layer_names = sorted(deltas[0])
    if any(sorted(delta) != layer_names for delta in deltas):
        return {}
    ids = [int(packet['client_id']) for packet in updates]

    layer_cosines = []
    for name in layer_names:
        stacked = torch.stack([
            delta[name].detach().reshape(-1).float() for delta in deltas
        ], dim=0)
        n_clients = stacked.shape[0]
        if n_clients < 2:
            continue
        if mode == 'loo':
            # 留一法：每个客户端与其余客户端平均更新的方向一致性。
            loo_mean = (stacked.sum(dim=0, keepdim=True) - stacked) / (n_clients - 1)
            layer_cosines.append(F.cosine_similarity(
                stacked, loo_mean, dim=1, eps=1e-8
            ))
            continue
        if mode == 'pairwise':
            # 每个客户端与其余客户端的平均 pair 相似度。
            normalized = F.normalize(stacked, dim=1, eps=1e-8)
            similarity = normalized @ normalized.t()
            layer_cosines.append(
                (similarity.sum(dim=1) - 1.0) / (n_clients - 1)
            )
            continue
        reference = torch.median(stacked, dim=0).values
        if float(torch.linalg.vector_norm(reference)) <= 1e-12:
            continue
        layer_cosines.append(F.cosine_similarity(
            stacked, reference.unsqueeze(0), dim=1, eps=1e-8
        ))
    if not layer_cosines:
        return {}
    matrix = torch.stack(layer_cosines, dim=0)  # [n_layers, n_clients]
    if mode in ('loo', 'pairwise'):
        scores = matrix.mean(dim=0)
    elif mode == 'mean':
        scores = matrix.mean(dim=0)
    elif mode == 'median':
        scores = matrix.median(dim=0).values
    elif mode == 'min':
        scores = matrix.min(dim=0).values
    elif mode == 'q25':
        scores = torch.quantile(matrix, 0.25, dim=0)
    elif mode == 'negfrac':
        # 所有层都反向 = 1；一半层反向 = 0；全正向 = -1。
        # 分值越低越可疑，和 cosine 的方向一致。
        neg_fraction = (matrix < 0).float().mean(dim=0)
        scores = 1.0 - 2.0 * neg_fraction
    elif mode == 'rank':
        # 每层按 cosine 升序排名，取平均名次；攻击者应稳定排在最后。
        ranks = torch.argsort(torch.argsort(matrix, dim=1), dim=1).float()
        n_clients = max(matrix.shape[1] - 1, 1)
        scores = 2.0 * ranks.mean(dim=0) / n_clients - 1.0
    else:
        raise ValueError(f'未知 direction score mode: {mode}; 可选 {SCORE_MODES}')
    scores = scores.detach().cpu().numpy()
    return {client_id: float(score) for client_id, score in zip(ids, scores)}
