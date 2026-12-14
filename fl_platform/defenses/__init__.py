"""成员 D：鲁棒聚合与防御。"""

from .aggregation import (
    AGGREGATION_METHODS,
    WEIGHT_SEMANTICS,
    AggregationResult,
    aggregate_with_defense,
)
from .reputation_aggregation import aggregate_with_reputation
from .reputation_filter import aggregate_with_filtered_reputation
from .fltrust_aggregation import aggregate_with_fltrust
from .reputation_gated import aggregate_with_gated_reputation

__all__ = [
    'AGGREGATION_METHODS',
    'WEIGHT_SEMANTICS',
    'AggregationResult',
    'aggregate_with_defense',
    'aggregate_with_reputation',
    'aggregate_with_filtered_reputation',
    'aggregate_with_fltrust',
    'aggregate_with_gated_reputation',
]
