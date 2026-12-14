"""客户端选择接口。

选择器只接收客户端 ID、轮次和可选的公开状态（如信誉），不得读取攻击真值。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional


@dataclass
class ClientPlan:
    """一个客户端在本轮的本地训练计划。"""
    client_id: int
    local_epochs: int = 1
    learning_rate: float = 0.01
    selected: bool = True
    reason: str = ''


@dataclass
class SelectionResult:
    """本轮选择结果；plans 只包含被选中的客户端。"""
    selected_ids: List[int]
    plans: List[ClientPlan]
    info: Dict = field(default_factory=dict)


class BaseSelector:
    """选择器基类。"""

    def select(self, client_ids: Iterable[int], round_id: int,
               reputation=None) -> SelectionResult:
        raise NotImplementedError
