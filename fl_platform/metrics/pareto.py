"""二维 Pareto 工具：最大化 accuracy，最小化 communication。"""
from __future__ import annotations

import math


def pareto_mask(rows, acc_key='final_val_accuracy', comm_key='comm_mb_per_round'):
    """返回与 rows 对齐的 bool 列表；True 表示非支配。"""
    values = [(float(row[acc_key]), float(row[comm_key])) for row in rows]
    valid = [math.isfinite(acc) and math.isfinite(comm) for acc, comm in values]
    mask = []
    for i, (acc_i, comm_i) in enumerate(values):
        if not valid[i]:
            mask.append(False)
            continue
        dominated = False
        for j, (acc_j, comm_j) in enumerate(values):
            if i == j or not valid[j]:
                continue
            if acc_j >= acc_i and comm_j <= comm_i and (acc_j > acc_i or comm_j < comm_i):
                dominated = True
                break
        mask.append(not dominated)
    return mask
