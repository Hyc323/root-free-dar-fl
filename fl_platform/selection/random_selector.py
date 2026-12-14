"""随机/预算约束的客户端选择基线。"""
from __future__ import annotations

import random
from typing import Iterable

from .base import BaseSelector, ClientPlan, SelectionResult


class RandomSelector(BaseSelector):
    """固定 k 个客户端；可用 force_ids 保证攻击/对照客户端被选中。

    这是基线选择器，不使用信誉，也不读取攻击真值。
    """

    def __init__(self, k: int, seed: int = 2026,
                 local_epochs: int = 1, learning_rate: float = 0.01,
                 force_ids: Iterable[int] = ()):
        if k < 1:
            raise ValueError('k 必须为正整数。')
        self.k = int(k)
        self.seed = int(seed)
        self.local_epochs = int(local_epochs)
        self.learning_rate = float(learning_rate)
        self.force_ids = set(int(item) for item in force_ids)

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
        chosen = forced + remaining[:max(0, k - len(forced))]
        chosen = sorted(set(chosen))[:k]

        plans = [ClientPlan(client_id=client_id,
                            local_epochs=self.local_epochs,
                            learning_rate=self.learning_rate,
                            reason='random' if client_id not in forced else 'forced')
                 for client_id in chosen]
        return SelectionResult(
            selected_ids=chosen,
            plans=plans,
            info={'selector': 'random', 'k': k, 'forced': sorted(forced)},
        )
