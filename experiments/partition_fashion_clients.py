"""把 Fashion-MNIST 训练池按 Dirichlet 分配给 10 个模拟客户端。"""
import argparse
import time

import numpy as np
import torch
from torchvision.datasets import FashionMNIST

from fl_platform.project_paths import RAW_DATA_DIR, PARTITIONS_DIR

NUM_CLIENTS = 10
NUM_CLASSES = 10
ALPHA = 0.3
POOL_SEED = 2026
MIN_CLIENT_SAMPLES = 50


def make_noniid(train_pool, labels, part_seed, alpha):
    rng = np.random.default_rng(part_seed)
    for _ in range(30):
        clients = [[] for _ in range(NUM_CLIENTS)]
        for class_id in range(NUM_CLASSES):
            class_indices = train_pool[labels[train_pool] == class_id].copy()
            rng.shuffle(class_indices)
            proportions = rng.dirichlet(np.full(NUM_CLIENTS, alpha))
            counts = rng.multinomial(len(class_indices), proportions)
            chunks = np.split(class_indices, np.cumsum(counts)[:-1])
            for client_id, chunk in enumerate(chunks):
                clients[client_id].extend(chunk.tolist())
        if min(map(len, clients)) >= MIN_CLIENT_SAMPLES:
            return [rng.permutation(indices).astype(np.int64) for indices in clients]
    raise ValueError('30 次划分均未满足最少样本数。')


def check(clients, train_pool, validation_pool):
    joined = np.concatenate(clients)
    assert len(joined) == len(train_pool)
    assert len(np.unique(joined)) == len(train_pool)
    assert np.array_equal(np.sort(joined), np.sort(train_pool))
    assert np.intersect1d(joined, validation_pool).size == 0
    assert min(map(len, clients)) >= MIN_CLIENT_SAMPLES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--part-seeds', default='2027,2028,2029,2030,2031')
    parser.add_argument('--alpha', type=float, default=ALPHA)
    args = parser.parse_args()

    started = time.perf_counter()
    dataset = FashionMNIST(RAW_DATA_DIR, train=True, download=False)
    labels = np.asarray(dataset.targets)
    assert labels.min() == 0 and labels.max() == NUM_CLASSES - 1

    order = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(POOL_SEED)
    ).numpy()
    validation_pool, train_pool = order[:5_000], order[5_000:]
    alpha_tag = str(args.alpha).replace('.', 'p')

    for seed in [int(s) for s in args.part_seeds.split(',') if s.strip()]:
        clients = make_noniid(train_pool, labels, seed, args.alpha)
        check(clients, train_pool, validation_pool)
        folder = f'fashion_n{NUM_CLIENTS}_alpha{alpha_tag}_pool{POOL_SEED}_part{seed}'
        output = PARTITIONS_DIR / folder
        output.mkdir(parents=True, exist_ok=True)
        np.savez(output / 'noniid_client_indices.npz',
                 **{f'client_{i}': indices for i, indices in enumerate(clients)})
        np.savez(output / 'training_validation_pools.npz',
                 train_pool=train_pool, validation_pool=validation_pool)
        sizes = [len(indices) for indices in clients]
        print(f'{folder}: total={sum(sizes)}, client_sizes={sizes}', flush=True)

    print(f'done in {time.perf_counter() - started:.1f}s')


if __name__ == '__main__':
    main()
