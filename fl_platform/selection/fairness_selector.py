"""带公平配额的 reputation selector。

每轮预留 ``fairness_quota`` 个名额，优先给历史参与次数最少的客户端；
剩余名额仍按信誉分数加权抽样。这样可以在不读取攻击真值的前提下，
把最低参与率从接近 0 拉起来，同时保留大部分信誉选择的精度收益。
"""
from __future__ import annotations

import random
from typing import Iterable

from .base import BaseSelector, ClientPlan, SelectionResult


class FairnessAwareReputationSelector(BaseSelector):
    """信誉选择 + 参与赤字配额。

    - ``fairness_quota``：每轮留给“历史参与最少”客户端的名额数；
    - ``exploration_floor``：信誉加权抽样的最小权重；
    - ``force_ids``：仅用于评价时强制选中攻击/对照客户端；
    - 计数器随 selector 实例保存，跨轮累计；每个实验方法应新建实例。
    """

    def __init__(self, k: int, seed: int = 2026,
                 local_epochs: int = 1, learning_rate: float = 0.01,
                 force_ids: Iterable[int] = (),
                 exploration_floor: float = 0.3,
                 score_power: float = 1.0,
                 fairness_quota: int = 1,
                 quota_trust_floor: float = 0.0,
                 adaptive: bool = False,
                 alert_metric: str = 'risk',
                 alert_risk_threshold: float = 0.6,
                 alert_cosine_threshold: float = -0.05,
                 alert_min_clients: int = 2,
                 alert_score_power: float = 2.0,
                 alert_quota_trust_floor: float = 0.4,
                 alert_patience: int = 2):
        if k < 1:
            raise ValueError('k 必须为正整数。')
        if exploration_floor < 0:
            raise ValueError('exploration_floor 不能为负数。')
        if score_power <= 0:
            raise ValueError('score_power 必须为正数。')
        if fairness_quota < 0:
            raise ValueError('fairness_quota 不能为负数。')
        if not 0.0 <= quota_trust_floor <= 1.0:
            raise ValueError('quota_trust_floor 必须在 [0, 1] 内。')
        if alert_metric not in ('risk', 'cosine'):
            raise ValueError("alert_metric 必须是 'risk' 或 'cosine'。")
        if not 0.0 <= alert_risk_threshold <= 1.0:
            raise ValueError('alert_risk_threshold 必须在 [0, 1] 内。')
        if not -1.0 <= alert_cosine_threshold <= 1.0:
            raise ValueError('alert_cosine_threshold 必须在 [-1, 1] 内。')
        if alert_min_clients < 1:
            raise ValueError('alert_min_clients 必须为正整数。')
        if alert_score_power <= 0:
            raise ValueError('alert_score_power 必须为正数。')
        if not 0.0 <= alert_quota_trust_floor <= 1.0:
            raise ValueError('alert_quota_trust_floor 必须在 [0, 1] 内。')
        if alert_patience < 0:
            raise ValueError('alert_patience 不能为负数。')
        self.k = int(k)
        self.seed = int(seed)
        self.local_epochs = int(local_epochs)
        self.learning_rate = float(learning_rate)
        self.force_ids = set(int(item) for item in force_ids)
        self.exploration_floor = float(exploration_floor)
        self.score_power = float(score_power)
        self.fairness_quota = int(fairness_quota)
        self.quota_trust_floor = float(quota_trust_floor)
        self.adaptive = bool(adaptive)
        self.alert_metric = alert_metric
        self.alert_risk_threshold = float(alert_risk_threshold)
        self.alert_cosine_threshold = float(alert_cosine_threshold)
        self.alert_min_clients = int(alert_min_clients)
        self.alert_score_power = float(alert_score_power)
        self.alert_quota_trust_floor = float(alert_quota_trust_floor)
        self.alert_patience = int(alert_patience)
        self._alert_remaining = 0
        self._counts: dict[int, int] = {}

    def select(self, client_ids: Iterable[int], round_id: int,
               reputation=None) -> SelectionResult:
        ids = sorted(set(int(item) for item in client_ids))
        if not ids:
            raise ValueError('client_ids 不能为空。')
        for client_id in ids:
            self._counts.setdefault(client_id, 0)

        k = min(self.k, len(ids))
        rng = random.Random(self.seed + int(round_id))
        forced = [client_id for client_id in sorted(self.force_ids) if client_id in ids]
        eligible = [client_id for client_id in ids if client_id not in forced]
        rng.shuffle(eligible)

        scores = {}
        if reputation is not None:
            scores = {int(cid): float(score)
                      for cid, score in reputation.get_scores(ids).items()}

        if self.alert_metric == 'cosine':
            cosines = (getattr(reputation, 'last_cosines', {})
                       if reputation is not None else {})
            alert_count = sum(
                1 for cid in ids
                if float(cosines.get(cid, 1.0)) <= self.alert_cosine_threshold
            )
        else:
            risk_scores = (getattr(reputation, 'risk', {})
                           if reputation is not None else {})
            alert_count = sum(
                1 for cid in ids
                if float(risk_scores.get(cid, 0.0)) >= self.alert_risk_threshold
            )
        attack_alert = False
        if self.adaptive:
            if alert_count >= self.alert_min_clients:
                attack_alert = True
                self._alert_remaining = self.alert_patience
            elif self._alert_remaining > 0:
                attack_alert = True
                self._alert_remaining -= 1

        effective_power = (self.alert_score_power if attack_alert else self.score_power)
        effective_quota_floor = (self.alert_quota_trust_floor
                                 if attack_alert else self.quota_trust_floor)

        slots = max(0, k - len(forced))
        quota = min(self.fairness_quota, slots, len(eligible))
        quota_pool = [
            cid for cid in eligible
            if scores.get(cid, 1.0) >= effective_quota_floor
        ]
        fairness_pick = []
        if quota > 0:
            # 低信誉客户端不进入公平配额；它们仍可被信誉抽样选中。
            pool = quota_pool if quota_pool else eligible
            fairness_pick = sorted(
                pool, key=lambda cid: self._counts[cid]
            )[:quota]
        chosen = list(forced) + fairness_pick
        remaining = [cid for cid in eligible if cid not in fairness_pick]

        while len(chosen) < k:
            candidates = [cid for cid in remaining if cid not in chosen]
            if not candidates:
                break
            weights = [
                max(self.exploration_floor, scores.get(cid, 1.0)) ** effective_power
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
        for client_id in chosen:
            self._counts[client_id] = self._counts.get(client_id, 0) + 1

        plans = [
            ClientPlan(
                client_id=client_id,
                local_epochs=self.local_epochs,
                learning_rate=self.learning_rate,
                reason='forced' if client_id in forced else (
                    'fairness' if client_id in fairness_pick else 'reputation'
                ),
            )
            for client_id in chosen
        ]
        selected_scores = [scores.get(cid, 1.0) for cid in chosen]
        return SelectionResult(
            selected_ids=chosen,
            plans=plans,
            info={
                'selector': 'fairness',
                'k': k,
                'forced': sorted(forced),
                'exploration_floor': self.exploration_floor,
                'fairness_quota': self.fairness_quota,
                'quota_trust_floor': self.quota_trust_floor,
                'effective_quota_trust_floor': effective_quota_floor,
                'effective_score_power': effective_power,
                'adaptive': self.adaptive,
                'alert_metric': self.alert_metric,
                'attack_alert': attack_alert,
                'alert_count': alert_count,
                'quota_pool_size': len(quota_pool),
                'fairness_selected': sorted(fairness_pick),
                'mean_score': sum(selected_scores) / len(selected_scores),
            },
        )
