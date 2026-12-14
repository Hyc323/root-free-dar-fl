"""成员 B：Sign-flip 与 Scaling 模型更新投毒；真值仅供离线评价。"""

from .poisoning import (
    ATTACK_TYPES,
    AttackConfig,
    AttackTruthWriter,
    apply_round_attack,
    alie,
    recompute_update_norm,
    scaling,
    sign_flip,
)

__all__ = [
    'ATTACK_TYPES',
    'AttackConfig',
    'AttackTruthWriter',
    'apply_round_attack',
    'alie',
    'recompute_update_norm',
    'scaling',
    'sign_flip',
]
