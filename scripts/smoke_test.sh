#!/usr/bin/env bash
# Fast repository smoke test: no datasets and no training required.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

echo "[1/3] Running unit tests..."
python -m unittest discover -s tests -q

echo "[2/3] Checking CLI entry point imports..."
python -m experiments.run_baselines --help >/dev/null

echo "[3/3] Checking core module imports and model construction..."
python - <<'PY'
import torch
from fl_platform.small_cnn import SmallCNN
from fl_platform.fedavg import aggregate_updates
from fl_platform.defenses import aggregate_with_defense
from fl_platform.reputation import ReputationState
from fl_platform.attacks import AttackConfig

model = SmallCNN(num_classes=10)
x = torch.zeros(2, 3, 32, 32)
assert model(x).shape == (2, 10)
state = {'w': torch.zeros(2)}
updates = [
    {'client_id': 0, 'global_model_version': 0, 'n_samples': 10,
     'delta_model': {'w': torch.tensor([1.0, 2.0])}, 'update_norm': 2.236},
    {'client_id': 1, 'global_model_version': 0, 'n_samples': 10,
     'delta_model': {'w': torch.tensor([3.0, 4.0])}, 'update_norm': 5.0},
]
new_state, weights = aggregate_updates(state, updates)
assert torch.allclose(new_state['w'], torch.tensor([2.0, 3.0]))
assert abs(sum(weights.values()) - 1.0) < 1e-8
result = aggregate_with_defense(state, updates, method='fedavg')
assert tuple(result.new_state['w'].shape) == (2,)
print('smoke test passed')
PY

echo "Smoke test complete."
