"""FLTrust 风格的方向信任分数。

服务器在 clean root set 上训练一个 root update，客户端 update 与 root update
的 cosine 作为信任分数；负 cosine 截断为 0。不读取攻击真值。
"""
from __future__ import annotations

from typing import Dict, Iterable

import torch
import torch.nn.functional as F


def _flatten(delta: dict) -> torch.Tensor:
    return torch.cat([
        delta[name].detach().reshape(-1).float() for name in sorted(delta)
    ])


def fltrust_cosine_scores(updates: Iterable[dict], root_delta: dict) -> Dict[int, float]:
    updates = list(updates)
    if not updates or not root_delta:
        return {}
    root = _flatten(root_delta)
    if float(torch.linalg.vector_norm(root)) <= 1e-12:
        return {int(packet['client_id']): 0.0 for packet in updates}
    client_vectors = []
    for packet in updates:
        delta = packet.get('delta_model')
        if delta is None or sorted(delta) != sorted(root_delta):
            return {}
        client_vectors.append(_flatten(delta))
    stacked = torch.stack(client_vectors, dim=0)
    cosines = F.cosine_similarity(
        stacked, root.unsqueeze(0), dim=1, eps=1e-8
    ).detach().cpu().numpy()
    return {
        int(packet['client_id']): float(max(0.0, cosine))
        for packet, cosine in zip(updates, cosines)
    }
