"""10客户端、同步FedAvg；支持无攻击、Sign-flipping、Scaling（默认无攻击）。"""
import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

# 允许从项目根目录直接运行 python experiments/train_fedavg_clients.py。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fl_platform.project_paths import RAW_DATA_DIR, PARTITIONS_DIR, RESULTS_DIR, read_config

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from fl_platform.attacks import (ATTACK_TYPES, AttackConfig, AttackTruthWriter,
                                 apply_round_attack)
from fl_platform.defenses import (AGGREGATION_METHODS, WEIGHT_SEMANTICS,
                                  aggregate_with_defense)
from fl_platform.fedavg import train_client
from fl_platform.small_cnn import SmallCNN
from fl_platform.tiny_imagenet import TinyImageNet
from fl_platform.training_evaluation import evaluate

SETTINGS = read_config('fedavg_training.json')
PARTITION_DIR = PARTITIONS_DIR / SETTINGS['partition_folder']
SEED = SETTINGS['seed']
BATCH_SIZE = SETTINGS['batch_size']
LEARNING_RATE = SETTINGS['learning_rate']
MOMENTUM = SETTINGS['momentum']
LOCAL_EPOCHS = SETTINGS['local_epochs']
# 兼容 A 的旧配置字段和 B 整理后的新字段，避免因配置改名导致训练入口无法启动。
DEFAULT_PARTITION = SETTINGS.get('partition', 'iid')
DEFAULT_ROUNDS = SETTINGS.get('rounds', SETTINGS.get('num_rounds', 3))
VAL_SAMPLES = SETTINGS.get('validation_samples', 2000)
NUM_WORKERS = SETTINGS.get('num_workers', 0)


def make_root_loader(root_samples=1000, root_seed=2026, dataset='cifar10'):
    """服务器 clean root set：固定从官方 test 集抽样（CIFAR-10/100 共用）。"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    cls = datasets.CIFAR100 if dataset == 'cifar100' else datasets.CIFAR10
    data = cls(RAW_DATA_DIR, train=False, transform=transform, download=False)
    rng = np.random.RandomState(int(root_seed))
    root_samples = min(int(root_samples), len(data))
    indices = np.sort(rng.choice(len(data), root_samples, replace=False))
    return DataLoader(Subset(data, indices.tolist()), batch_size=BATCH_SIZE,
                      shuffle=False, num_workers=NUM_WORKERS)


def make_loaders(partition, partition_dir=None, dataset='cifar10'):
    base_dir = Path(partition_dir) if partition_dir else PARTITION_DIR
    if dataset == 'fashion':
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(32),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        cls = datasets.FashionMNIST
        val_cls = cls
    elif dataset == 'tinyimagenet':
        transform = transforms.Compose([
            transforms.Resize(64),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        cls = TinyImageNet
        val_cls = TinyImageNet
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        cls = datasets.CIFAR100 if dataset == 'cifar100' else datasets.CIFAR10
        val_cls = cls
    data = cls(RAW_DATA_DIR, train=True, transform=transform, download=False)
    with np.load(base_dir / f'{partition}_client_indices.npz') as saved:
        client_keys = sorted(
            (key for key in saved.files if key.startswith('client_')),
            key=lambda key: int(key.split('_')[1]),
        )
        indices = {int(key.split('_')[1]): saved[key].copy() for key in client_keys}
    with np.load(base_dir / 'training_validation_pools.npz') as saved:
        cap = len(saved['validation_pool']) if dataset == 'tinyimagenet' else VAL_SAMPLES
        validation = saved['validation_pool'][:cap].copy()
    clients = {
        client_id: DataLoader(Subset(data, rows.tolist()), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=NUM_WORKERS,
                              generator=torch.Generator().manual_seed(SEED + client_id))
        for client_id, rows in indices.items()
    }
    if dataset == 'tinyimagenet':
        val_data = val_cls(RAW_DATA_DIR, train=False, transform=transform, download=False)
        val_loader = DataLoader(Subset(val_data, validation.tolist()), batch_size=BATCH_SIZE,
                                shuffle=False, num_workers=NUM_WORKERS)
    else:
        val_loader = DataLoader(Subset(data, validation.tolist()), batch_size=BATCH_SIZE,
                                shuffle=False, num_workers=NUM_WORKERS)
    return clients, val_loader, indices, validation


def save_curves(history, partition, output, attack_label='no attack',
                aggregation_label='fedavg'):
    rounds = [row['round'] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(rounds, [row['val_loss'] for row in history], 'o-')
    axes[0].set(ylabel='Validation loss')
    axes[1].plot(rounds, [row['val_accuracy'] * 100 for row in history], 'o-')
    axes[1].set(ylabel='Validation accuracy (%)')
    for ax in axes:
        ax.set(xlabel='Communication round', xticks=rounds)
        ax.grid(alpha=0.25)
    fig.suptitle(f'CIFAR-10 FedAvg | {partition} | 10 clients | '
                 f'{attack_label} | agg={aggregation_label}')
    fig.tight_layout()
    fig.savefig(output / 'validation_curves.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partition', choices=['iid', 'noniid'],
                        default=DEFAULT_PARTITION)
    parser.add_argument('--rounds', type=int, default=DEFAULT_ROUNDS)
    # B：默认无攻击；攻击只发生在本地训练后、FedAvg聚合前。
    parser.add_argument('--attack', choices=list(ATTACK_TYPES), default='none',
                        help='攻击类型：none、sign_flip 或 scaling；默认无攻击。')
    parser.add_argument('--malicious-clients', type=str, default='',
                        help='恶意客户端ID，逗号分隔，例如 0,1。')
    parser.add_argument('--attack-start-round', type=int, default=1,
                        help='攻击起始轮次（含），默认第1轮。')
    parser.add_argument('--attack-end-round', type=int, default=0,
                        help='攻击结束轮次（含）；0表示持续到最后一轮。')
    parser.add_argument('--attack-strength', type=float, default=None,
                        help='sign_flip 的 gamma / scaling 的 lam；缺省时自动确定。')
    # D：鲁棒聚合；默认 fedavg，行为与 A 的原平台一致。
    parser.add_argument('--aggregation', choices=list(AGGREGATION_METHODS),
                        default='fedavg',
                        help='聚合方法；默认 fedavg（样本量加权）。')
    parser.add_argument('--trim-fraction', type=float, default=0.2,
                        help='Trimmed Mean 每侧裁剪比例，默认 0.2。')
    parser.add_argument('--krum-f', type=int, default=2,
                        help='Krum/Multi-Krum 假设的恶意客户端数，默认 2。')
    parser.add_argument('--multi-krum-m', type=int, default=None,
                        help='Multi-Krum 选中的客户端数；缺省为 n-f。')
    parser.add_argument('--clip-factor', type=float, default=2.0,
                        help='Norm Clipping 的阈值倍数，默认 2.0。')
    parser.add_argument('--run-tag', type=str, default='',
                        help='可选的输出目录标签，例如 median_sign_flip。')
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error('--rounds必须至少为1。')
    if not 0.0 <= args.trim_fraction < 0.5:
        parser.error('--trim-fraction 必须在 [0, 0.5) 内。')
    if args.krum_f < 0:
        parser.error('--krum-f 不能为负数。')
    if args.multi_krum_m is not None and args.multi_krum_m < 1:
        parser.error('--multi-krum-m 必须为正整数。')
    if args.clip_factor <= 0:
        parser.error('--clip-factor 必须为正数。')
    run_tag = ''.join(character for character in args.run_tag
                      if character.isalnum() or character in '-_')
    if args.run_tag and not run_tag:
        parser.error('--run-tag 只能包含字母、数字、连字符或下划线。')

    malicious_ids = [int(item) for item in
                     args.malicious_clients.replace('，', ',').split(',') if item.strip()]
    attack_cfg = AttackConfig(
        attack_type=args.attack,
        malicious_client_ids=malicious_ids,
        start_round=args.attack_start_round,
        end_round=args.attack_end_round if args.attack_end_round > 0 else 10 ** 9,
        strength=args.attack_strength,
    )
    if attack_cfg.attack_type == 'none':
        attack_label = 'no attack'
    else:
        end_text = 'end' if attack_cfg.end_round >= 10 ** 9 else str(attack_cfg.end_round)
        attack_label = (f"attack={attack_cfg.attack_type} | "
                        f"malicious={sorted(malicious_ids)} | "
                        f"rounds {attack_cfg.start_round}-{end_text}")
        print(f'Attack enabled: {attack_label}', flush=True)
    started = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device} | loading local CIFAR-10 and client indices...', flush=True)
    clients, val_loader, indices, validation = make_loaders(args.partition)
    data_seconds = time.perf_counter() - started
    tag_suffix = f'_{run_tag}' if run_tag else ''
    output = RESULTS_DIR / f'fedavg_{args.partition}{tag_suffix}_{datetime.now():%Y%m%d_%H%M%S}'
    (output / 'client_updates').mkdir(parents=True)
    (output / 'global_models').mkdir()
    # B：攻击真值单独落盘，仅供离线评价，禁止作为检测器输入。
    truth_writer = AttackTruthWriter(output / 'attack_truth.csv')
    np.savez(output / 'data_indices.npz', validation=validation,
             **{f'client_{i}': rows for i, rows in indices.items()})
    source_config = json.loads((PARTITION_DIR / 'partition_config.json').read_text(encoding='utf-8'))
    config = {
        'purpose': 'day1_step4_fedavg_quick_check',
        'dataset': 'CIFAR-10', 'model': 'SmallCNN', 'partition': args.partition,
        'num_clients': len(clients), 'participation_rate': 1.0,
        'rounds': args.rounds, 'local_epochs': LOCAL_EPOCHS,
        'batch_size': BATCH_SIZE, 'learning_rate': LEARNING_RATE,
        'optimizer': 'SGD', 'momentum': MOMENTUM, 'reset_local_optimizer_each_round': True,
        'configured_weight_decay': SETTINGS.get('weight_decay'),
        'weight_decay_applied': False,
        'configured_client_fraction': SETTINGS.get('client_fraction', 1.0),
        'server_learning_rate': 1.0, 'seed': SEED, 'num_workers': NUM_WORKERS,
        'train_samples': sum(len(loader.dataset) for loader in clients.values()),
        'validation_samples': len(validation), 'official_test_used': False,
        'attack': attack_cfg.describe(), 'attack_truth_file': 'attack_truth.csv',
        'aggregation': ('sample_weighted_parameter_deltas'
                        if args.aggregation == 'fedavg' else args.aggregation),
        'aggregation_config': {
            'method': args.aggregation,
            'weight_semantics': WEIGHT_SEMANTICS[args.aggregation],
            'trim_fraction': args.trim_fraction,
            'krum_f': args.krum_f,
            'multi_krum_m': args.multi_krum_m,
            'clip_factor': args.clip_factor,
        },
        'defense': 'none',
        'detection': 'not_evaluated_c_not_available',
        'run_tag': run_tag,
        'delta_definition': 'local_after_training - global_before_round',
        'normalization_mean': [0.5, 0.5, 0.5], 'normalization_std': [0.5, 0.5, 0.5],
        'device': str(device), 'torch': str(torch.__version__),
        'torchvision': str(torchvision.__version__), 'source_partition_config': source_config,
    }
    (output / 'experiment_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    global_model = SmallCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    torch.save({name: value.detach().cpu() for name, value in global_model.state_dict().items()},
               output / 'global_models/global_round_000.pt')
    val_loss, val_accuracy = evaluate(global_model, val_loader, criterion, device)
    history = [dict(round=0, global_model_version=0, local_train_loss=None,
                    local_train_accuracy=None, val_loss=val_loss,
                    val_accuracy=val_accuracy, round_seconds=0.0)]
    print(f'Clients: 10/10 each round | samples: {config["train_samples"]} '
          f'| local epochs: {LOCAL_EPOCHS} | rounds: {args.rounds}', flush=True)
    print(f'Results: {output}', flush=True)
    print(f'Before training | val_loss={val_loss:.4f} | val_acc={val_accuracy:.2%}', flush=True)
    rounds_started = time.perf_counter()
    with (output / 'round_metrics.csv').open('w', newline='', encoding='utf-8') as metrics_file, \
         (output / 'client_training_metrics.csv').open('w', newline='', encoding='utf-8') as client_file, \
         (output / 'round_aggregation.csv').open('w', newline='', encoding='utf-8') as round_aggregation_file, \
         (output / 'client_aggregation.csv').open('w', newline='', encoding='utf-8') as client_aggregation_file:
        writer = csv.DictWriter(metrics_file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerow(history[0])
        metrics_file.flush()
        client_writer = csv.DictWriter(client_file, fieldnames=[
            'round_id', 'client_id', 'global_model_version', 'n_samples', 'weight',
            'local_train_loss', 'local_train_accuracy', 'update_norm', 'local_seconds'])
        client_writer.writeheader()
        round_aggregation_writer = csv.DictWriter(round_aggregation_file, fieldnames=[
            'round_id', 'aggregation_method', 'n_clients', 'selected_clients',
            'excluded_clients', 'weight_semantics', 'trim_k', 'krum_f',
            'multi_krum_m', 'clip_threshold', 'clipped_clients',
            'aggregation_seconds'])
        round_aggregation_writer.writeheader()
        client_aggregation_writer = csv.DictWriter(client_aggregation_file, fieldnames=[
            'round_id', 'client_id', 'aggregation_method', 'weight',
            'weight_semantics', 'selected'])
        client_aggregation_writer.writeheader()
        for round_id in range(1, args.rounds + 1):
            round_started = time.perf_counter()
            # 所有客户端从同一快照开始；聚合完成后才更新全局模型。
            snapshot = {name: value.detach().cpu().clone()
                        for name, value in global_model.state_dict().items()}
            updates = []
            for client_id, loader in clients.items():
                packet = train_client(snapshot, loader, device, round_id, client_id,
                                      LEARNING_RATE, LOCAL_EPOCHS, MOMENTUM)
                updates.append(packet)
            # B：只改delta_model与update_norm；none时不改动任何更新。
            apply_round_attack(attack_cfg, round_id, updates, truth_writer)
            # C：此处读取攻击后实际参与聚合的更新；真值不得作为检测输入。
            assert all(packet['global_model_version'] == round_id - 1 for packet in updates)
            # D：鲁棒聚合入口；method=fedavg 时与 A 的原聚合完全一致。
            aggregation_started = time.perf_counter()
            aggregation = aggregate_with_defense(
                snapshot, updates,
                method=args.aggregation,
                trim_fraction=args.trim_fraction,
                krum_f=args.krum_f,
                multi_krum_m=args.multi_krum_m,
                clip_factor=args.clip_factor,
            )
            aggregation_seconds = time.perf_counter() - aggregation_started
            new_state = aggregation.new_state
            weights = aggregation.weights
            global_model.load_state_dict(new_state)
            val_loss, val_accuracy = evaluate(global_model, val_loader, criterion, device)
            torch.save({'round_id': round_id, 'source_global_version': round_id - 1,
                        'client_updates': updates, 'client_weights': weights,
                        'aggregation_info': aggregation.info},
                       output / f'client_updates/round_{round_id:03d}.pt')
            torch.save(new_state, output / f'global_models/global_round_{round_id:03d}.pt')
            selected_clients = aggregation.info.get('selected_clients', [])
            for packet in updates:
                client_id = packet['client_id']
                weight_value = '' if weights is None else weights.get(client_id, '')
                client_writer.writerow({
                    key: weight_value if key == 'weight' else packet[key]
                    for key in client_writer.fieldnames
                })
                client_aggregation_writer.writerow({
                    'round_id': round_id,
                    'client_id': client_id,
                    'aggregation_method': args.aggregation,
                    'weight': weight_value,
                    'weight_semantics': aggregation.info.get('weight_semantics', ''),
                    'selected': int(client_id in selected_clients),
                })
            round_aggregation_writer.writerow({
                'round_id': round_id,
                'aggregation_method': args.aggregation,
                'n_clients': len(updates),
                'selected_clients': ';'.join(str(client_id) for client_id in selected_clients),
                'excluded_clients': ';'.join(
                    str(client_id) for client_id in aggregation.info.get('excluded_clients', [])),
                'weight_semantics': aggregation.info.get('weight_semantics', ''),
                'trim_k': aggregation.info.get('trim_k', ''),
                'krum_f': aggregation.info.get('krum_f', ''),
                'multi_krum_m': aggregation.info.get('multi_krum_m', ''),
                'clip_threshold': aggregation.info.get('clip_threshold', ''),
                'clipped_clients': ';'.join(
                    str(client_id) for client_id in aggregation.info.get('clipped_clients', [])),
                'aggregation_seconds': aggregation_seconds,
            })
            if weights is None:
                local_train_loss = ''
                local_train_accuracy = ''
            else:
                local_train_loss = sum(weights[p['client_id']] * p['local_train_loss']
                                       for p in updates)
                local_train_accuracy = sum(weights[p['client_id']] * p['local_train_accuracy']
                                           for p in updates)
            row = dict(round=round_id, global_model_version=round_id,
                       local_train_loss=local_train_loss,
                       local_train_accuracy=local_train_accuracy,
                       val_loss=val_loss, val_accuracy=val_accuracy,
                       round_seconds=time.perf_counter() - round_started)
            history.append(row)
            writer.writerow(row)
            metrics_file.flush()
            client_file.flush()
            round_aggregation_file.flush()
            client_aggregation_file.flush()
            print(f'Round {round_id}/{args.rounds} | clients=10 | val_loss={val_loss:.4f} '
                  f'| val_acc={val_accuracy:.2%} | {row["round_seconds"]:.1f}s', flush=True)
    rounds_seconds = time.perf_counter() - rounds_started
    truth_writer.close()
    torch.save(new_state, output / 'final_model_state.pt')
    save_curves(history, args.partition, output, attack_label,
                aggregation_label=args.aggregation)
    summary = {
        'status': 'completed', 'partition': args.partition, 'rounds': args.rounds,
        'attack': attack_cfg.describe(),
        'aggregation': args.aggregation,
        'aggregation_config': config['aggregation_config'],
        'defense': 'none',
        'detection': 'not_evaluated_c_not_available',
        'initial_val_loss': history[0]['val_loss'], 'final_val_loss': history[-1]['val_loss'],
        'initial_val_accuracy': history[0]['val_accuracy'],
        'final_val_accuracy': history[-1]['val_accuracy'],
        'best_validation_accuracy': max(row['val_accuracy'] for row in history),
        'data_loading_seconds': data_seconds, 'federated_rounds_seconds': rounds_seconds,
        'total_run_seconds': time.perf_counter() - started,
    }
    (output / 'run_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Finished | federated rounds: {rounds_seconds:.1f}s', flush=True)
    print(f'Saved global checkpoints, client updates, metrics and curves in {output}', flush=True)


if __name__ == '__main__':
    main()
