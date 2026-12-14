"""信誉驱动的客户端选择器。

只使用公开的 ReputationState（score/risk）和轮次，不读取攻击真值。
低信誉客户端会被降权，但通过 exploration_floor 保留被选中的概率，
避免误判后永久排除。
"""
from __future__ import annotations

import random
from typing import Iterable

from .base import BaseSelector, ClientPlan, SelectionResult


class ReputationSelector(BaseSelector):
    """按信誉分数做无放回加权抽样。

    - ``score`` 越高越容易被选中；
    - ``exploration_floor`` 给每个客户端一个最小选择权重；
    - ``force_ids`` 仅用于评价时强制选中攻击客户端/对照客户端；
    - 每轮使用 ``seed + round_id`` 的独立 RNG，保证可复现。
    """

    def __init__(self, k: int, seed: int = 2026,
                 local_epochs: int = 1, learning_rate: float = 0.01,
                 force_ids: Iterable[int] = (),
                 exploration_floor: float = 0.1,
                 score_power: float = 1.0):
        if k < 1:
            raise ValueError('k 必须为正整数。')
        if exploration_floor < 0:
            raise ValueError('exploration_floor 不能为负数。')
        if score_power <= 0:
            raise ValueError('score_power 必须为正数。')
        self.k = int(k)
        self.seed = int(seed)
        self.local_epochs = int(local_epochs)
        self.learning_rate = float(learning_rate)
        self.force_ids = set(int(item) for item in force_ids)
        self.exploration_floor = float(exploration_floor)
        self.score_power = float(score_power)

    def select(self, client_ids: Iterable[int], round_id: int,
               reputation=None) -> SelectionResult:
        ids = sorted(set(int(item) for item in client_ids))
        if not ids:
            raise ValueError('client_ids 不能为空。')
        k = min(self.k, len(ids))
        rng = random.Random(self.seed + int(round_id))

        forced = [client_id for client_id in sorted(self.force_ids) if client_id in ids]
        remaining = [client_id for client_id in ids if client_id not in forced]
        rng.shuffle(remaining)

        scores = {}
        if reputation is not None:
            scores = {int(cid): float(score)
                      for cid, score in reputation.get_scores(ids).items()}

        chosen = list(forced)
        while len(chosen) < k:
            candidates = [cid for cid in remaining if cid not in chosen]
            if not candidates:
                break
            weights = [
                max(self.exploration_floor, scores.get(cid, 1.0)) ** self.score_power
                for cid in candidates
            ]
            total = sum(weights)
            if total <= 0:
                pick = candidates[rng.randrange(len(candidates))]
            else:
                threshold = rng.random() * total
                cumulative = 0.0
                pick = candidates[-1]
                for cid, weight in zip(candidates, weights):
                    cumulative += weight
                    if threshold <= cumulative:
                        pick = cid
                        break
            chosen.append(pick)

        chosen = sorted(set(chosen))[:k]
        plans = [
            ClientPlan(
                client_id=client_id,
                local_epochs=self.local_epochs,
                learning_rate=self.learning_rate,
                reason='forced' if client_id in forced else 'reputation',
            )
            for client_id in chosen
        ]
        selected_scores = [scores.get(cid, 1.0) for cid in chosen]
        return SelectionResult(
            selected_ids=chosen,
            plans=plans,
            info={
                'selector': 'reputation',
                'k': k,
                'forced': sorted(forced),
                'exploration_floor': self.exploration_floor,
                'mean_score': sum(selected_scores) / len(selected_scores),
            },
        )
