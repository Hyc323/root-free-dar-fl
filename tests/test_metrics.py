import csv
import math
import tempfile
import unittest
from pathlib import Path

from fl_platform.metrics import compute_fairness, pareto_mask


class FairnessMetricsTest(unittest.TestCase):
    def _write_csv(self, path, header, rows):
        with Path(path).open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

    def test_participation_low_weight_and_clipping(self):
        with tempfile.TemporaryDirectory() as tmp:
            truth = Path(tmp) / 'attack_truth.csv'
            metrics = Path(tmp) / 'round_metrics.csv'
            self._write_csv(
                truth,
                ['round_id', 'client_id', 'is_malicious_client', 'attack_active',
                 'attack_type', 'attack_strength'],
                [
                    [1, 0, 0, 0, 'none', ''],
                    [1, 1, 0, 0, 'none', ''],
                    [1, 2, 1, 1, 'sign_flip', 1.0],
                    [2, 0, 0, 0, 'none', ''],
                    [2, 2, 1, 1, 'sign_flip', 1.0],
                ],
            )
            self._write_csv(
                metrics,
                ['round', 'selected_clients', 'client_weights', 'clipped_clients'],
                [
                    [1, '0;1;2', '0:0.01;1:0.49;2:0.50', '2'],
                    [2, '0;2', '0:0.50;2:0.50', ''],
                ],
            )
            result = compute_fairness(metrics, truth, weight_floor=0.05)

        self.assertEqual(result['rounds'], 2)
        self.assertEqual(result['normal_clients'], 2)
        self.assertEqual(result['malicious_clients'], 1)
        self.assertAlmostEqual(result['normal_participation_mean'], 0.75)
        self.assertAlmostEqual(result['malicious_participation_mean'], 1.0)
        self.assertAlmostEqual(result['normal_participation_min'], 0.5)
        self.assertAlmostEqual(result['normal_low_weight_rate'], 1 / 3)
        self.assertAlmostEqual(result['malicious_low_weight_rate'], 0.0)
        self.assertEqual(result['normal_clipped_count'], 0)
        self.assertEqual(result['malicious_clipped_count'], 1)
        self.assertAlmostEqual(result['attack_active_rate'], 0.4)

    def test_truth_duplicate_rows_are_or_ed(self):
        with tempfile.TemporaryDirectory() as tmp:
            truth = Path(tmp) / 'attack_truth.csv'
            metrics = Path(tmp) / 'round_metrics.csv'
            self._write_csv(
                truth,
                ['round_id', 'client_id', 'is_malicious_client', 'attack_active',
                 'attack_type', 'attack_strength'],
                [
                    [1, 0, 1, 1, 'sign_flip', 1.0],
                    [2, 0, 0, 0, 'none', ''],
                ],
            )
            self._write_csv(
                metrics,
                ['round', 'selected_clients', 'client_weights', 'clipped_clients'],
                [[1, '0', '0:1.0', '']],
            )
            result = compute_fairness(metrics, truth, weight_floor=0.05)

        self.assertEqual(result['normal_clients'], 0)
        self.assertEqual(result['malicious_clients'], 1)
        self.assertEqual(result['malicious_participation_mean'], 1.0)


class ParetoMaskTest(unittest.TestCase):
    def test_dominated_points_are_removed(self):
        rows = [
            {'acc': 0.90, 'comm': 10.0},
            {'acc': 0.90, 'comm': 5.0},
            {'acc': 0.80, 'comm': 4.0},
            {'acc': 0.70, 'comm': 12.0},
        ]
        mask = pareto_mask(rows, acc_key='acc', comm_key='comm')
        self.assertEqual(mask, [False, True, True, False])

    def test_identical_points_are_both_nondominated(self):
        rows = [
            {'acc': 0.90, 'comm': 5.0},
            {'acc': 0.90, 'comm': 5.0},
        ]
        self.assertEqual(pareto_mask(rows, acc_key='acc', comm_key='comm'), [True, True])

    def test_non_finite_points_are_not_pareto(self):
        rows = [
            {'acc': 0.90, 'comm': 5.0},
            {'acc': 0.80, 'comm': float('nan')},
            {'acc': float('nan'), 'comm': 4.0},
        ]
        self.assertEqual(pareto_mask(rows, acc_key='acc', comm_key='comm'), [True, False, False])

    def test_empty_rows(self):
        self.assertEqual(pareto_mask([], acc_key='acc', comm_key='comm'), [])


if __name__ == '__main__':
    unittest.main()
