"""把现有 CIFAR-10 训练池分配给10个模拟客户端"""
import csv
import json
import time
from fl_platform.project_paths import RAW_DATA_DIR, PARTITIONS_DIR, read_config

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.datasets import CIFAR10

SETTINGS = read_config('client_partition.json')
NUM_CLIENTS = SETTINGS['num_clients']
ALPHA = SETTINGS['dirichlet_alpha']
SEED = SETTINGS['seed']
POOL_SEED = SETTINGS.get('pool_seed', SEED)
PARTITION_SEED = SETTINGS.get('partition_seed', SEED)
MIN_CLIENT_SAMPLES = SETTINGS['minimum_client_samples']


def make_iid_partition(train_pool):
    # 所有客户端从同一数据池随机拿图；45,000张正好均分为每人4,500张。
    rng = np.random.default_rng(PARTITION_SEED)
    return list(np.array_split(rng.permutation(train_pool), NUM_CLIENTS))


def make_noniid_partition(train_pool, labels):
    # 对每一类，使用Dirichlet决定各客户端分到的比例，再随机分配整数样本数。
    # 同时会出现类别分布差异和样本量差异，实验解释时要记录这两点。
    rng = np.random.default_rng(PARTITION_SEED)
    for _ in range(20):
        clients = [[] for _ in range(NUM_CLIENTS)]
        for class_id in range(10):
            class_indices = train_pool[labels[train_pool] == class_id].copy()
            rng.shuffle(class_indices)
            proportions = rng.dirichlet(np.full(NUM_CLIENTS, ALPHA))
            counts = rng.multinomial(len(class_indices), proportions)
            chunks = np.split(class_indices, np.cumsum(counts)[:-1])
            for client_id, chunk in enumerate(chunks):
                clients[client_id].extend(chunk.tolist())
        if min(map(len, clients)) >= MIN_CLIENT_SAMPLES:
            return [rng.permutation(indices).astype(np.int64) for indices in clients]
    raise ValueError('20次划分均未满足最少样本数，请检查ALPHA或MIN_CLIENT_SAMPLES。')


def check_partition(clients, train_pool, validation_pool):
    joined = np.concatenate(clients)
    # 无重复、无遗漏，且没有使用验证数据。
    assert len(joined) == len(train_pool)
    assert len(np.unique(joined)) == len(train_pool)
    assert np.array_equal(np.sort(joined), np.sort(train_pool))
    assert np.intersect1d(joined, validation_pool).size == 0
    assert min(map(len, clients)) >= MIN_CLIENT_SAMPLES


def count_classes(clients, labels):
    return np.array([np.bincount(labels[indices], minlength=10) for indices in clients])


def save_distribution_figure(counts_by_partition, class_names, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained')
    max_samples = max(counts.sum(axis=1).max() for counts in counts_by_partition.values())
    for column, (name, counts) in enumerate(counts_by_partition.items()):
        sizes = counts.sum(axis=1)
        ax = axes[0, column]
        bars = ax.bar(range(NUM_CLIENTS), sizes,
                      color='#3976A8' if name == 'IID' else '#D88832')
        ax.bar_label(bars, padding=3, fontsize=8)
        ax.set(title=f'{name}: samples per client', xlabel='Client ID',
               ylabel='Number of images', xticks=range(NUM_CLIENTS),
               ylim=(0, max_samples * 1.18))
        ax.grid(axis='y', alpha=0.2)
        # 每行按客户端样本总量归一化，两幅图使用相同色标。
        proportions = counts / sizes[:, None]
        ax = axes[1, column]
        image = ax.imshow(proportions, vmin=0, vmax=1, cmap='YlGnBu', aspect='auto')
        ax.set(title=f'{name}: class shares within each client', xlabel='Class',
               ylabel='Client ID', yticks=range(NUM_CLIENTS), xticks=range(10))
        ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=8)
    fig.colorbar(image, ax=list(axes[1, :]), label='Share within client')
    fig.suptitle(f'CIFAR-10 client partitions | clients={NUM_CLIENTS}, alpha={ALPHA}, seed={SEED}')
    fig.savefig(output / 'client_distribution.png', dpi=150)
    plt.close(fig)


def main():
    started = time.perf_counter()
    dataset = CIFAR10(RAW_DATA_DIR, train=True, download=False)
    labels = np.asarray(dataset.targets)
    # 与步骤2完全相同的固定顺序：前5,000张为验证池，后45,000张为训练池。
    order = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(POOL_SEED)
    ).numpy()
    validation_pool, train_pool = order[:5_000], order[5_000:]
    partitions = {'IID': make_iid_partition(train_pool),
                  'Non-IID': make_noniid_partition(train_pool, labels)}
    alpha_tag = str(ALPHA).replace('.', 'p')
    if POOL_SEED == PARTITION_SEED:
        folder_name = f'cifar10_n{NUM_CLIENTS}_alpha{alpha_tag}_seed{PARTITION_SEED}'
    else:
        folder_name = (
            f'cifar10_n{NUM_CLIENTS}_alpha{alpha_tag}'
            f'_pool{POOL_SEED}_part{PARTITION_SEED}'
        )
    output = PARTITIONS_DIR / folder_name
    output.mkdir(parents=True, exist_ok=True)
    counts_by_partition = {}
    for name, clients in partitions.items():
        check_partition(clients, train_pool, validation_pool)
        filename = 'iid_client_indices.npz' if name == 'IID' else 'noniid_client_indices.npz'
        np.savez(output / filename,
                 **{f'client_{i}': indices for i, indices in enumerate(clients)})
        counts_by_partition[name] = count_classes(clients, labels)
        sizes = [len(indices) for indices in clients]
        print(f'{name}: total={sum(sizes)}, client_sizes={sizes}', flush=True)
    np.savez(output / 'training_validation_pools.npz', train_pool=train_pool,
             validation_pool=validation_pool)
    with (output / 'client_class_counts.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['partition', 'client_id', 'n_samples', *dataset.classes])
        for name, counts in counts_by_partition.items():
            for client_id, row in enumerate(counts):
                writer.writerow([name, client_id, int(row.sum()), *row.tolist()])
    config = {
        'dataset': 'CIFAR-10', 'source_split': 'official train',
        'num_clients': NUM_CLIENTS, 'alpha': ALPHA,
        'pool_split_seed': POOL_SEED, 'partition_seed': PARTITION_SEED,
        'train_pool_samples': len(train_pool),
        'validation_pool_samples': len(validation_pool),
        'minimum_client_samples': MIN_CLIENT_SAMPLES,
        'noniid_method': 'per-class Dirichlet proportions with multinomial allocation',
        'index_meaning': 'indices into torchvision CIFAR10(train=True)',
        'official_test_used': False,
        'noniid_varies_label_distribution_and_sample_counts': True,
        'numpy_version': np.__version__, 'torch_version': str(torch.__version__),
    }
    (output / 'partition_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    save_distribution_figure(counts_by_partition, dataset.classes, output)
    seconds = time.perf_counter() - started
    print('Checks passed: exact train-pool coverage, no duplicates, no validation overlap.', flush=True)
    print(f'Finished in {seconds:.2f}s. Saved to: {output}', flush=True)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--num-clients', type=int, default=None)
    parser.add_argument('--pool-seed', type=int, default=None)
    parser.add_argument('--partition-seeds', default=None,
                        help='comma-separated partition seeds')
    parser.add_argument('--alpha', type=float, default=None)
    args = parser.parse_args()

    if args.num_clients is not None:
        NUM_CLIENTS = args.num_clients
    if args.alpha is not None:
        ALPHA = args.alpha
    if args.pool_seed is not None:
        POOL_SEED = args.pool_seed
    seeds = ([int(s) for s in args.partition_seeds.split(',') if s.strip()]
             if args.partition_seeds else [PARTITION_SEED])
    for seed in seeds:
        PARTITION_SEED = seed
        SEED = seed
        main()
