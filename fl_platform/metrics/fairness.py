"""离线公平性指标：只用于评价，不参与选择/聚合。

攻击真值只在这里读取，用于把客户端分成 normal / malicious 两组做统计；
选择器、信誉和聚合模块不得读取它。
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


def _read_truth(path: Path) -> tuple[dict[int, bool], int]:
    truth = {}
    active_count = 0
    with Path(path).open('r', encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            client_id = int(row['client_id'])
            truth[client_id] = truth.get(client_id, False) or bool(int(row['is_malicious_client']))
            active_count += int(row.get('attack_active', 0) or 0)
    return truth, active_count


def _parse_ids(value: str) -> list[int]:
    if not value:
        return []
    return [int(item) for item in value.split(';') if item.strip()]


def _parse_weights(value: str) -> dict[int, float]:
    weights = {}
    if not value:
        return weights
    for item in value.split(';'):
        if ':' not in item:
            continue
        client_id, weight = item.split(':', 1)
        weights[int(client_id)] = float(weight)
    return weights


def compute_fairness(round_metrics_path, attack_truth_path,
                     weight_floor: float = 0.05) -> dict:
    """计算参与率、低权重率和被裁剪次数。"""
    truth, active_attack_count = _read_truth(Path(attack_truth_path))
    with Path(round_metrics_path).open('r', encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('round_metrics.csv 为空。')

    selected_count = defaultdict(int)
    low_weight = defaultdict(int)
    weighted_count = defaultdict(int)
    clipped_count = defaultdict(int)

    selected_total = 0
    for row in rows:
        selected = _parse_ids(row.get('selected_clients', ''))
        selected_total += len(selected)
        for client_id in selected:
            selected_count[client_id] += 1

        weights = _parse_weights(row.get('client_weights', ''))
        for client_id, weight in weights.items():
            is_malicious = truth.get(client_id, False)
            group = 'malicious' if is_malicious else 'normal'
            weighted_count[group] += 1
            if weight < weight_floor:
                low_weight[group] += 1

        for client_id in _parse_ids(row.get('clipped_clients', '')):
            group = 'malicious' if truth.get(client_id, False) else 'normal'
            clipped_count[group] += 1

    rounds = len(rows)
    normal_ids = sorted(cid for cid, bad in truth.items() if not bad)
    malicious_ids = sorted(cid for cid, bad in truth.items() if bad)
    normal_participation = [selected_count[cid] / rounds for cid in normal_ids]
    malicious_participation = [selected_count[cid] / rounds for cid in malicious_ids]

    def mean(values):
        return sum(values) / len(values) if values else float('nan')

    return {
        'rounds': rounds,
        'normal_clients': len(normal_ids),
        'malicious_clients': len(malicious_ids),
        'normal_participation_mean': mean(normal_participation),
        'malicious_participation_mean': mean(malicious_participation),
        'normal_participation_min': min(normal_participation) if normal_participation else float('nan'),
        'normal_low_weight_rate': (low_weight['normal'] / weighted_count['normal']
                                   if weighted_count['normal'] else float('nan')),
        'malicious_low_weight_rate': (low_weight['malicious'] / weighted_count['malicious']
                                      if weighted_count['malicious'] else float('nan')),
        'normal_clipped_count': clipped_count['normal'],
        'malicious_clipped_count': clipped_count['malicious'],
        'attack_active_rate': (active_attack_count / selected_total
                               if selected_total else float('nan')),
    }
