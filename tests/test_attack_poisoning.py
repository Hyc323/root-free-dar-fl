"""真实 PyTorch 单元测试：python -m unittest discover -s tests -p "test_attack_poisoning.py" -v"""

import csv
from pathlib import Path
import tempfile
import unittest

import torch

from fl_platform.attacks.poisoning import (
    AttackConfig, AttackTruthWriter, apply_round_attack,
    recompute_update_norm, scaling, sign_flip,
)


def packet(client_id, values, n_samples=100):
    delta = {'weight': torch.tensor(values, dtype=torch.float32)}
    return {
        'round_id': 1, 'client_id': client_id, 'global_model_version': 0,
        'n_samples': n_samples, 'delta_model': delta,
        'local_train_loss': 1.25, 'local_train_accuracy': 0.5,
        'update_norm': recompute_update_norm(delta),
    }


class AttackOperatorTests(unittest.TestCase):
    def test_sign_flip(self):
        result = sign_flip({'weight': torch.tensor([1.0, -2.0])})
        self.assertTrue(torch.equal(result['weight'], torch.tensor([-1.0, 2.0])))

    def test_scaling(self):
        result = scaling({'weight': torch.tensor([1.0, -2.0])}, lam=3.0)
        self.assertTrue(torch.equal(result['weight'], torch.tensor([3.0, -6.0])))

    def test_update_norm(self):
        self.assertAlmostEqual(recompute_update_norm({'w': torch.tensor([3.0, 4.0])}), 5.0)

    def test_auto_scaling_lambda_uses_sample_weights(self):
        updates = [packet(0, [1.0], 100), packet(1, [2.0], 300), packet(2, [3.0], 600)]
        cfg = AttackConfig(attack_type='scaling', malicious_client_ids=[0])
        apply_round_attack(cfg, 1, updates, verbose=False)
        self.assertTrue(torch.allclose(updates[0]['delta_model']['weight'], torch.tensor([10.0])))

    def test_sign_flip_default_gamma(self):
        updates = [packet(0, [2.0]), packet(1, [3.0])]
        cfg = AttackConfig(attack_type='sign_flip', malicious_client_ids=[0])
        apply_round_attack(cfg, 1, updates, verbose=False)
        self.assertTrue(torch.equal(updates[0]['delta_model']['weight'], torch.tensor([-2.0])))

    def test_none_preserves_packets(self):
        updates = [packet(0, [1.0]), packet(1, [2.0])]
        before = updates[0]['delta_model']['weight'].clone()
        apply_round_attack(AttackConfig(), 1, updates, verbose=False)
        self.assertTrue(torch.equal(updates[0]['delta_model']['weight'], before))

    def test_only_allowed_packet_fields_change(self):
        updates = [packet(0, [1.0]), packet(1, [2.0])]
        before = {k: v for k, v in updates[0].items() if k not in ('delta_model', 'update_norm')}
        cfg = AttackConfig(attack_type='sign_flip', malicious_client_ids=[0])
        apply_round_attack(cfg, 1, updates, verbose=False)
        after = {k: v for k, v in updates[0].items() if k not in ('delta_model', 'update_norm')}
        self.assertEqual(before, after)
        self.assertNotIn('attack_truth', updates[0])

    def test_update_norm_recomputed(self):
        updates = [packet(0, [3.0, 4.0]), packet(1, [1.0, 1.0])]
        cfg = AttackConfig(attack_type='scaling', malicious_client_ids=[0], strength=2.0)
        apply_round_attack(cfg, 1, updates, verbose=False)
        self.assertAlmostEqual(updates[0]['update_norm'], 10.0)

    def test_unknown_malicious_id_rejected(self):
        cfg = AttackConfig(attack_type='sign_flip', malicious_client_ids=[99])
        with self.assertRaises(ValueError):
            apply_round_attack(cfg, 1, [packet(0, [1.0])], verbose=False)

    def test_partial_attack_allowed_when_not_required(self):
        updates = [packet(0, [1.0]), packet(2, [2.0])]
        cfg = AttackConfig(
            attack_type='sign_flip', malicious_client_ids=[0, 1],
            require_all_malicious=False,
        )
        apply_round_attack(cfg, 1, updates, verbose=False)
        self.assertTrue(torch.equal(
            updates[0]['delta_model']['weight'], torch.tensor([-1.0])))
        self.assertTrue(torch.equal(
            updates[1]['delta_model']['weight'], torch.tensor([2.0])))

    def test_attack_window_and_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'truth.csv'
            updates = [packet(i, [float(i + 1)]) for i in range(3)]
            cfg = AttackConfig(attack_type='sign_flip', malicious_client_ids=[0],
                               start_round=2, end_round=2)
            with AttackTruthWriter(path) as writer:
                apply_round_attack(cfg, 1, updates, truth_writer=writer, verbose=False)
                apply_round_attack(cfg, 2, updates, truth_writer=writer, verbose=False)
            with path.open(newline='', encoding='utf-8') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]['is_malicious_client'], '1')
            self.assertEqual(rows[0]['attack_active'], '0')
            self.assertEqual(rows[3]['attack_active'], '1')
            self.assertEqual(rows[3]['attack_strength'], '1.0')
            self.assertEqual(rows[4]['attack_active'], '0')

    def test_no_attack_truth_has_no_malicious_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'truth.csv'
            updates = [packet(i, [float(i + 1)]) for i in range(2)]
            with AttackTruthWriter(path) as writer:
                apply_round_attack(AttackConfig(), 1, updates, truth_writer=writer, verbose=False)
            with path.open(newline='', encoding='utf-8') as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(all(row['attack_type'] == 'none' for row in rows))
            self.assertTrue(all(row['is_malicious_client'] == '0' for row in rows))


if __name__ == '__main__':
    unittest.main()
