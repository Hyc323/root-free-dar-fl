# -*- coding: utf-8 -*-
"""Build a 20-client Dirichlet partition for TinyImageNet-200 (alpha=0.3)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fl_platform.project_paths import RAW_DATA_DIR, PARTITIONS_DIR
from fl_platform.tiny_imagenet import TinyImageNet


def partition_indices(labels, num_clients, alpha, seed):
    rng = np.random.RandomState(seed)
    clients = [[] for _ in range(num_clients)]
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        proportions = rng.dirichlet([alpha] * num_clients)
        cuts = (np.cumsum(proportions)[:-1] * len(indices)).astype(int)
        for client_id, chunk in enumerate(np.split(indices, cuts)):
            clients[client_id].extend(chunk.tolist())
    return [rng.permutation(np.asarray(rows, dtype=np.int64)) for rows in clients]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-clients", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--pool-seed", type=int, default=2026)
    parser.add_argument("--partition-seed", type=int, default=2027)
    args = parser.parse_args()

    train = TinyImageNet(RAW_DATA_DIR, train=True)
    val = TinyImageNet(RAW_DATA_DIR, train=False)
    labels = np.asarray([label for _, label in train.samples], dtype=np.int64)
    clients = partition_indices(labels, args.num_clients, args.alpha,
                                args.partition_seed)
    sizes = [len(rows) for rows in clients]
    if min(sizes) < 100:
        raise SystemExit(f"partition too small: min={min(sizes)} sizes={sizes}")

    out = PARTITIONS_DIR / (
        f"tinyimagenet_n{args.num_clients}_alpha{args.alpha:.1f}_"
        f"pool{args.pool_seed}_part{args.partition_seed}"
    )
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "noniid_client_indices.npz",
             **{f"client_{i}": rows for i, rows in enumerate(clients)})
    np.savez(out / "training_validation_pools.npz",
             train_pool=np.arange(len(train), dtype=np.int64),
             validation_pool=np.arange(len(val), dtype=np.int64))
    config = {
        "dataset": "tinyimagenet",
        "num_clients": args.num_clients,
        "alpha": args.alpha,
        "pool_seed": args.pool_seed,
        "partition_seed": args.partition_seed,
        "num_classes": len(train.classes),
        "train_samples": int(len(train)),
        "validation_samples": int(len(val)),
        "client_sizes": sizes,
        "class_counts": {
            str(i): np.bincount(labels[rows], minlength=len(train.classes)).tolist()
            for i, rows in enumerate(clients)
        },
    }
    (out / "partition_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")
    print("saved", out)
    print("sizes", sizes)


if __name__ == "__main__":
    main()
