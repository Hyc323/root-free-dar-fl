"""不含攻击真值的客户端信誉状态。

信誉只从本轮上传的 update_norm、未来可扩展的验证表现和参与历史更新。
攻击真值不得作为输入。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from .direction import per_layer_cosine_scores


@dataclass
class ReputationState:
    alpha: float = 0.3          # 新观测权重
    decay: float = 0.9         # 未参与轮的衰减（快时间尺度）
    slow_decay: float = 0.98   # 慢时间尺度衰减；仅在 slow_enabled 时生效
    slow_enabled: bool = False
    floor: float = 0.1         # 最低信誉，避免永久排除
    direction_weight: float = 0.0  # 0=只用范数；1=方向风险与范数风险取 max
    direction_score_mode: str = 'mean'  # 逐层 cosine 的聚合方式
    risk_combine: str = 'max'  # max=原逻辑；direction=只用方向；norm=只用范数
    collusion_weight: float = 0.0  # 0=关闭；1=重复更新风险与现有风险取 max
    collusion_threshold: float = 0.9999  # 两两全局 cosine 超过该值视为重复更新
    score: Dict[int, float] = field(default_factory=dict)
    slow_score: Dict[int, float] = field(default_factory=dict)
    risk: Dict[int, float] = field(default_factory=dict)
    last_cosines: Dict[int, float] = field(default_factory=dict)
    last_collusion: Dict[int, float] = field(default_factory=dict)
    separation_history: list = field(default_factory=list)

    def ensure(self, client_ids: Iterable[int]) -> None:
        for client_id in client_ids:
            client_id = int(client_id)
            self.score.setdefault(client_id, 1.0)
            self.slow_score.setdefault(client_id, 1.0)
            self.risk.setdefault(client_id, 0.0)

    def get_scores(self, client_ids: Iterable[int]) -> Dict[int, float]:
        self.ensure(client_ids)
        if not self.slow_enabled:
            return {int(client_id): float(self.score[int(client_id)])
                    for client_id in client_ids}
        return {
            int(client_id): min(float(self.score[int(client_id)]),
                                float(self.slow_score[int(client_id)]))
            for client_id in client_ids
        }

    def _direction_risk(self, updates, ids):
        """用逐层余弦的聚合分数估计方向风险。"""
        scores = per_layer_cosine_scores(updates, mode=self.direction_score_mode)
        if not scores:
            self.last_cosines = {}
            return np.zeros(len(updates), dtype=float)
        self.last_cosines = scores
        cosines = np.asarray([scores[client_id] for client_id in ids], dtype=float)
        center = float(np.median(cosines))
        mad = float(np.median(np.abs(cosines - center)))
        scale = max(1.4826 * mad, 0.01)
        return np.clip((center - cosines) / (3.0 * scale), 0.0, 1.0)

    def _collusion_risk(self, updates, ids):
        """重复/共谋更新检测：两两全局 cosine 超过阈值记 1。

        标准 ALIE 让所有恶意客户端提交同一个 crafted delta，因此它们的
        两两 cosine 为 1；正常客户端即使非 IID，也不会精确到 1。
        """
        vectors = []
        for packet in updates:
            delta = packet['delta_model']
            vectors.append(torch.cat([
                value.detach().float().reshape(-1) for value in delta.values()
            ]).cpu())
        matrix = torch.stack(vectors, dim=0)
        norms = matrix.norm(dim=1, keepdim=True).clamp_min(1e-12)
        normalized = matrix / norms
        similarity = normalized @ normalized.T
        similarity.fill_diagonal_(-1.0)
        max_similarity = similarity.max(dim=1).values
        risks = (max_similarity >= self.collusion_threshold).float()
        self.last_collusion = {
            int(client_id): float(value)
            for client_id, value in zip(ids, max_similarity.tolist())
        }
        return risks.numpy()

    def update_from_updates(self, updates) -> Dict[int, float]:
        """用范数偏离和（可选）方向偏离估计风险。

        方向风险专门处理保持范数的 sign-flip：攻击更新与鲁棒中心方向相反。
        所有信号都来自本轮更新，不读取攻击真值。
        """
        if not updates:
            return {}
        ids = [int(packet['client_id']) for packet in updates]
        self.ensure(ids)
        norms = np.asarray([float(packet['update_norm']) for packet in updates], dtype=float)
        median = float(np.median(norms))
        mad = float(np.median(np.abs(norms - median)))
        scale = max(1.4826 * mad, 1e-12)
        norm_risk = np.clip(np.abs(norms - median) / (3.0 * scale), 0.0, 1.0)
        target_risk = norm_risk
        if self.direction_weight > 0:
            direction_risk = self._direction_risk(updates, ids)
            if self.risk_combine == 'direction':
                target_risk = self.direction_weight * direction_risk
            elif self.risk_combine == 'norm':
                target_risk = norm_risk
            else:
                target_risk = np.maximum(
                    norm_risk, self.direction_weight * direction_risk
                )
        target_risk = np.clip(target_risk, 0.0, 1.0)
        if self.collusion_weight > 0 and len(updates) > 1:
            collusion = self._collusion_risk(updates, ids)
            target_risk = np.clip(
                np.maximum(target_risk, self.collusion_weight * collusion),
                0.0, 1.0,
            )
        else:
            self.last_collusion = {client_id: 0.0 for client_id in ids}

        updated = {}
        for client_id, risk_value in zip(ids, target_risk):
            old_risk = float(self.risk[client_id])
            new_risk = (1.0 - self.alpha) * old_risk + self.alpha * float(risk_value)
            self.risk[client_id] = float(np.clip(new_risk, 0.0, 1.0))
            new_score = max(self.floor, 1.0 - self.risk[client_id])
            self.score[client_id] = float(new_score)
            self.slow_score[client_id] = float(new_score)
            updated[client_id] = self.score[client_id]

        # 未参与客户端按轮衰减，但不低于 floor；慢时间尺度仅衰减更慢。
        for client_id in self.score:
            if client_id not in updated:
                self.score[client_id] = max(self.floor, self.score[client_id] * self.decay)
                self.slow_score[client_id] = max(
                    self.floor,
                    self.slow_score[client_id] * self.slow_decay,
                )
        return updated
