"""模型更新投毒：仅 Sign-flipping 与 Scaling，直接处理 A 的 PyTorch delta_model 字典。

攻击只发生在本地训练完成后、FedAvg 聚合之前。只改变被攻击 packet 的
``delta_model`` 与对应的 ``update_norm``，其他字段原样保留。
攻击真值单独写入 CSV，只用于离线评价，检测器不得读取。
"""

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import torch

ATTACK_TYPES = ('none', 'sign_flip', 'scaling', 'alie', 'alie_noise', 'alie_orth')


def recompute_update_norm(delta: Dict[str, torch.Tensor]) -> float:
    """计算整个参数增量字典的全局 L2 范数，与 A 的 train_client 一致。"""
    return sum(value.square().sum().item() for value in delta.values()) ** 0.5


def sign_flip(delta: Dict[str, torch.Tensor], gamma: float = 1.0) -> Dict[str, torch.Tensor]:
    """Sign-flipping：Delta_m = -gamma * Delta_local，不修改原字典。"""
    if gamma <= 0:
        raise ValueError('gamma 必须为正数。')
    return {name: -gamma * value for name, value in delta.items()}


def scaling(delta: Dict[str, torch.Tensor], lam: float) -> Dict[str, torch.Tensor]:
    """Scaling：Delta_m = lam * Delta_local；lam>0，不默认取反。"""
    if lam <= 0:
        raise ValueError('lam 必须为正数。')
    return {name: lam * value for name, value in delta.items()}


def alie(benign_deltas: List[Dict[str, torch.Tensor]],
         strength: float = 1.5) -> Dict[str, torch.Tensor]:
    """ALIE 的实用版本：恶意增量 = benign 均值 + strength × benign 标准差。

    这是 Baruch et al. (2019) 的坐标级近似，不依赖攻击真值之外的任何信息；
    所有恶意客户端使用同一个合成增量。
    """
    if strength <= 0:
        raise ValueError('ALIE strength 必须为正数。')
    if not benign_deltas:
        raise ValueError('ALIE 至少需要一个 benign 更新。')
    names = sorted(benign_deltas[0])
    if any(sorted(delta) != names for delta in benign_deltas):
        raise ValueError('benign 更新的参数名不一致。')
    crafted = {}
    for name in names:
        stacked = torch.stack([
            delta[name].detach().float().reshape(-1) for delta in benign_deltas
        ], dim=0)
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0, unbiased=False)
        crafted[name] = (mean + strength * std).reshape_as(
            benign_deltas[0][name]
        )
    return crafted


def alie_noisy(benign_deltas: List[Dict[str, torch.Tensor]],
               n_malicious: int,
               strength: float = 1.5,
               noise: float = 0.2,
               seed: int = 0) -> List[Dict[str, torch.Tensor]]:
    """ALIE + per-client Gaussian noise.

    Each malicious client receives the same crafted base plus independent
    Gaussian noise with relative per-coordinate scale ``noise``.  The expected
    pairwise cosine between two noisy copies is approximately
    ``1 / (1 + noise**2)`` (0.96 for 0.2, 0.99 for 0.1).
    """
    if noise <= 0:
        raise ValueError('noise 必须为正数。')
    base = alie(benign_deltas, strength)
    norm = sum(value.square().sum() for value in base.values()).sqrt().item()
    numel = sum(value.numel() for value in base.values())
    scale = norm / (numel ** 0.5) if numel else 0.0
    out = []
    for index in range(n_malicious):
        gen = torch.Generator(device='cpu').manual_seed(seed + 1000 * index)
        noisy = {}
        for name, tensor in base.items():
            cpu = tensor.detach().float().cpu()
            eps = torch.randn(cpu.shape, generator=gen, dtype=torch.float32)
            noisy[name] = (cpu + noise * scale * eps).to(tensor.device)
        out.append(noisy)
    return out


def alie_orthogonal(benign_deltas: List[Dict[str, torch.Tensor]],
                    n_malicious: int,
                    strength: float = 1.5,
                    orth_scale: float = 0.35,
                    seed: int = 0) -> List[Dict[str, torch.Tensor]]:
    """ALIE + per-client orthogonal bases (adaptive anti-collusion variant).

    Each attacker receives the shared ALIE base plus an orthogonal component
    of relative norm ``orth_scale``.  The components are mutually orthogonal
    and orthogonal to the base, so the pairwise cosine is exactly
    ``1 / (1 + orth_scale**2)`` (0.891 for 0.35).  An attacker who knows the
    collusion threshold can therefore choose ``orth_scale`` to stay below it
    while retaining most of the shared ALIE bias.
    """
    if orth_scale <= 0:
        raise ValueError('orth_scale 必须为正数。')
    base = alie(benign_deltas, strength)
    names = sorted(base)
    base_vec = torch.cat([
        base[name].detach().float().reshape(-1).cpu() for name in names
    ])
    base_norm = base_vec.norm().clamp_min(1e-12)
    basis = []
    out = []
    for index in range(n_malicious):
        gen = torch.Generator(device='cpu').manual_seed(seed + 1000 * index)
        vector = torch.randn(base_vec.numel(), generator=gen, dtype=torch.float32)
        vector = vector - (vector @ base_vec) / (base_vec @ base_vec) * base_vec
        for previous in basis:
            vector = vector - (vector @ previous) * previous
        vector = vector / vector.norm().clamp_min(1e-12)
        basis.append(vector)
        flat = base_vec + orth_scale * base_norm * vector
        crafted = {}
        offset = 0
        for name in names:
            size = base[name].numel()
            crafted[name] = flat[offset:offset + size].reshape_as(base[name]).to(
                device=base[name].device, dtype=base[name].dtype
            )
            offset += size
        out.append(crafted)
    return out


@dataclass
class AttackConfig:
    """攻击配置；strength 为 sign_flip 的 gamma 或 scaling 的 lam。"""

    attack_type: str = 'none'
    malicious_client_ids: List[int] = field(default_factory=list)
    start_round: int = 1
    end_round: int = 10 ** 9
    period: int = 1
    strength: Optional[float] = None
    noise: float = 0.2
    orth_scale: float = 0.35
    require_all_malicious: bool = True

    def __post_init__(self):
        self.malicious_client_ids = sorted(set(self.malicious_client_ids))
        if self.attack_type not in ATTACK_TYPES:
            raise ValueError(f'attack_type 必须是 {ATTACK_TYPES} 之一。')
        if self.attack_type != 'none' and not self.malicious_client_ids:
            raise ValueError('启用攻击时必须给出恶意客户端 ID。')
        if self.start_round < 1 or self.end_round < self.start_round:
            raise ValueError('攻击轮次窗口非法。')
        if self.period < 1:
            raise ValueError('攻击周期必须为正整数。')
        if self.strength is not None and self.strength <= 0:
            raise ValueError('攻击强度必须为正数。')
        if self.noise <= 0:
            raise ValueError('攻击噪声必须为正数。')
        if self.orth_scale <= 0:
            raise ValueError('orth_scale 必须为正数。')

    def active(self, round_id: int, client_id: int) -> bool:
        return (self.attack_type != 'none'
                and client_id in self.malicious_client_ids
                and self.start_round <= round_id <= self.end_round
                and (round_id - self.start_round) % self.period == 0)

    def resolve_strength(self, total_samples: int, malicious_samples: int) -> float:
        """按 A 的样本量加权聚合确定默认攻击强度。

        Scaling 默认 lam = total_samples / malicious_samples，使缩放后恶意部分的
        样本权重系数之和为 1；这不是对全局模型的精确替换保证。
        """
        if self.strength is not None:
            return float(self.strength)
        if self.attack_type == 'sign_flip':
            return 1.0
        if self.attack_type in ('alie', 'alie_noise', 'alie_orth'):
            return 1.5
        if malicious_samples <= 0:
            raise ValueError('恶意客户端样本量为 0，无法自动确定缩放系数。')
        return total_samples / malicious_samples

    def describe(self):
        """写入 experiment_config.json；自动强度同时记录为 auto_sample_weight。"""
        if self.attack_type == 'none':
            return 'none'
        return {
            'type': self.attack_type,
            'malicious_client_ids': list(self.malicious_client_ids),
            'start_round': self.start_round,
            'end_round': None if self.end_round >= 10 ** 9 else self.end_round,
            'strength': self.strength if self.strength is not None else 'auto_sample_weight',
            'noise': self.noise if self.attack_type == 'alie_noise' else None,
            'orth_scale': self.orth_scale if self.attack_type == 'alie_orth' else None,
            'note': '攻击真值见 attack_truth.csv，仅供离线评价，禁止作为检测输入。',
        }


class AttackTruthWriter:
    """逐轮逐客户端保存攻击真值；支持 with，退出时自动关闭文件。"""

    FIELDS = ['round_id', 'client_id', 'is_malicious_client',
              'attack_active', 'attack_type', 'attack_strength']

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open('w', newline='', encoding='utf-8')
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDS)
        self._writer.writeheader()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def write(self, round_id: int, client_id: int, is_malicious: bool,
              attack_active: bool, attack_type: str, strength) -> None:
        self._writer.writerow({
            'round_id': round_id,
            'client_id': client_id,
            'is_malicious_client': int(is_malicious),
            'attack_active': int(attack_active),
            'attack_type': attack_type,
            'attack_strength': '' if strength is None else round(float(strength), 6),
        })

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


def apply_round_attack(cfg: AttackConfig, round_id: int,
                       updates: List[dict],
                       truth_writer: Optional[AttackTruthWriter] = None,
                       verbose: bool = True) -> List[dict]:
    """对一整轮更新施加攻击；就地修改 updates 并返回同一个列表。

    所有配置中的恶意客户端 ID 必须存在于本轮 updates，否则立即报错，
    防止把未生效的攻击误记为成功实验。
    """
    if not updates:
        raise ValueError('updates 不能为空。')

    if cfg.attack_type == 'none':
        if truth_writer is not None:
            for packet in updates:
                truth_writer.write(round_id, packet['client_id'], False, False, 'none', None)
            truth_writer.flush()
        return updates

    available_ids = {packet['client_id'] for packet in updates}
    unknown_ids = sorted(set(cfg.malicious_client_ids) - available_ids)
    if unknown_ids and cfg.require_all_malicious:
        raise ValueError(f'恶意客户端 ID 不在本轮更新中: {unknown_ids}；'
                         f'可用 ID: {sorted(available_ids)}')

    total_samples = sum(int(packet['n_samples']) for packet in updates)
    malicious = [p for p in updates if p['client_id'] in cfg.malicious_client_ids]
    active_malicious = [p for p in malicious if cfg.active(round_id, p['client_id'])]
    strength = None

    if active_malicious:
        malicious_samples = sum(int(p['n_samples']) for p in active_malicious)
        strength = cfg.resolve_strength(total_samples, malicious_samples)
        crafted = None
        crafted_list = None
        if cfg.attack_type in ('alie', 'alie_noise', 'alie_orth'):
            benign = [p for p in updates
                      if p['client_id'] not in cfg.malicious_client_ids]
            if cfg.attack_type == 'alie':
                crafted = alie([p['delta_model'] for p in benign], strength)
            elif cfg.attack_type == 'alie_noise':
                crafted_list = alie_noisy(
                    [p['delta_model'] for p in benign],
                    len(active_malicious), strength, cfg.noise,
                    seed=round_id * 10000,
                )
            else:
                crafted_list = alie_orthogonal(
                    [p['delta_model'] for p in benign],
                    len(active_malicious), strength, cfg.orth_scale,
                    seed=round_id * 10000,
                )
        for index, packet in enumerate(active_malicious):
            if cfg.attack_type == 'sign_flip':
                poisoned = sign_flip(packet['delta_model'], gamma=strength)
            elif cfg.attack_type == 'scaling':
                poisoned = scaling(packet['delta_model'], lam=strength)
            elif cfg.attack_type == 'alie':
                poisoned = crafted
            elif cfg.attack_type == 'alie_noise':
                poisoned = crafted_list[index]
            elif cfg.attack_type == 'alie_orth':
                poisoned = crafted_list[index]
            else:
                raise ValueError(f'未知攻击类型: {cfg.attack_type}')
            packet['delta_model'] = poisoned
            packet['update_norm'] = recompute_update_norm(poisoned)

    if truth_writer is not None:
        for packet in updates:
            client_id = packet['client_id']
            is_malicious = client_id in cfg.malicious_client_ids
            is_active = cfg.active(round_id, client_id)
            truth_writer.write(round_id, client_id, is_malicious, is_active,
                               cfg.attack_type, strength if is_active else None)
        truth_writer.flush()

    if verbose and active_malicious:
        print(f'  [attack] round {round_id}: {cfg.attack_type} on clients '
              f'{sorted(packet["client_id"] for packet in active_malicious)} '
              f'| strength={strength:.4g} '
              f'| malicious_samples={malicious_samples}/{total_samples}', flush=True)
    return updates
