"""D：鲁棒聚合的手算案例、边界条件和默认等价性测试。"""

import unittest

import torch

from fl_platform.defenses import aggregate_with_defense
from fl_platform.fedavg import aggregate_updates


def packet(client_id, values, n_samples=100, version=0):
    delta = {'w': torch.tensor(values, dtype=torch.float32)}
    return {
        'client_id': client_id,
        'global_model_version': version,
        'n_samples': n_samples,
        'delta_model': delta,
    }


def zero_state(width=2):
    return {'w': torch.zeros(width, dtype=torch.float32)}


class DefenseTests(unittest.TestCase):
    def test_fedavg_matches_platform_aggregation(self):
        state = {'w': torch.tensor([10.0, 20.0])}
        updates = [packet(0, [1.0, 3.0], n_samples=1),
                   packet(1, [5.0, 7.0], n_samples=3)]
        expected_state, expected_weights = aggregate_updates(state, updates)

        result = aggregate_with_defense(state, updates, method='fedavg')

        torch.testing.assert_close(result.new_state['w'], expected_state['w'])
        self.assertEqual(result.weights, expected_weights)
        self.assertEqual(result.info['weight_semantics'], 'sample_weighted')

    def test_mean_is_unweighted(self):
        updates = [packet(0, [1.0, 3.0], n_samples=1),
                   packet(1, [5.0, 7.0], n_samples=3)]
        result = aggregate_with_defense(zero_state(), updates, method='mean')
        torch.testing.assert_close(result.new_state['w'], torch.tensor([3.0, 5.0]))
        self.assertEqual(result.weights, {0: 0.5, 1: 0.5})

    def test_median_odd(self):
        updates = [packet(0, [1.0]), packet(1, [10.0]), packet(2, [100.0])]
        result = aggregate_with_defense(zero_state(1), updates, method='median')
        torch.testing.assert_close(result.new_state['w'], torch.tensor([10.0]))
        self.assertIsNone(result.weights)

    def test_median_even_averages_middle_values(self):
        updates = [packet(0, [1.0]), packet(1, [2.0]),
                   packet(2, [3.0]), packet(3, [100.0])]
        result = aggregate_with_defense(zero_state(1), updates, method='median')
        torch.testing.assert_close(result.new_state['w'], torch.tensor([2.5]))

    def test_trimmed_mean(self):
        updates = [packet(0, [0.0]), packet(1, [1.0]), packet(2, [2.0]),
                   packet(3, [3.0]), packet(4, [100.0])]
        result = aggregate_with_defense(zero_state(1), updates,
                                        method='trimmed_mean', trim_fraction=0.2)
        # n=5, beta=0.2 -> k=1；去掉 0 和 100 后平均 [1,2,3] = 2。
        torch.testing.assert_close(result.new_state['w'], torch.tensor([2.0]))
        self.assertEqual(result.info['trim_k'], 1)
        self.assertIsNone(result.weights)

    def test_trimmed_mean_rejects_invalid_fraction(self):
        updates = [packet(index, [float(index)]) for index in range(5)]
        with self.assertRaises(ValueError):
            aggregate_with_defense(zero_state(1), updates,
                                   method='trimmed_mean', trim_fraction=0.5)

    def test_multi_krum_selects_honest_clients(self):
        updates = [packet(index, [1.0, 1.0]) for index in range(8)]
        updates += [packet(8, [100.0, 100.0]), packet(9, [100.0, 100.0])]
        result = aggregate_with_defense(zero_state(), updates,
                                        method='multi_krum', krum_f=2)
        self.assertEqual(set(result.info['selected_clients']), set(range(8)))
        self.assertEqual(set(result.info['excluded_clients']), {8, 9})
        torch.testing.assert_close(result.new_state['w'], torch.tensor([1.0, 1.0]))
        self.assertAlmostEqual(sum(result.weights.values()), 1.0)
        self.assertEqual(result.weights[8], 0.0)
        self.assertEqual(result.weights[9], 0.0)

    def test_krum_single_selects_one_honest_client(self):
        updates = [packet(index, [1.0, 1.0]) for index in range(8)]
        updates += [packet(8, [100.0, 100.0]), packet(9, [100.0, 100.0])]
        result = aggregate_with_defense(zero_state(), updates,
                                        method='krum', krum_f=2)
        self.assertEqual(len(result.info['selected_clients']), 1)
        self.assertIn(result.info['selected_clients'][0], range(8))
        torch.testing.assert_close(result.new_state['w'], torch.tensor([1.0, 1.0]))

    def test_krum_rejects_too_few_clients(self):
        updates = [packet(index, [1.0]) for index in range(3)]
        with self.assertRaises(ValueError):
            aggregate_with_defense(zero_state(1), updates,
                                   method='krum', krum_f=2)

    def test_multi_krum_rejects_invalid_m(self):
        updates = [packet(index, [1.0]) for index in range(10)]
        with self.assertRaises(ValueError):
            aggregate_with_defense(zero_state(1), updates,
                                   method='multi_krum', krum_f=2, multi_krum_m=9)

    def test_norm_clip_limits_large_updates(self):
        updates = [packet(0, [1.0, 1.0]), packet(1, [10.0, 10.0]),
                   packet(2, [1.0, 1.0])]
        result = aggregate_with_defense(zero_state(), updates,
                                        method='norm_clip', clip_factor=2.0)
        # 中位范数 = sqrt(2)，阈值 = 2*sqrt(2)，[10,10] 被裁到 [2,2]。
        torch.testing.assert_close(result.new_state['w'],
                                   torch.tensor([4.0 / 3.0, 4.0 / 3.0]))
        self.assertEqual(result.info['clipped_clients'], [1])
        self.assertAlmostEqual(sum(result.weights.values()), 1.0)

    def test_rejects_mixed_versions(self):
        updates = [packet(0, [1.0]), packet(1, [2.0])]
        updates[1]['global_model_version'] = 1
        with self.assertRaises(ValueError):
            aggregate_with_defense(zero_state(1), updates, method='median')

    def test_rejects_shape_mismatch(self):
        updates = [packet(0, [1.0])]
        with self.assertRaises(ValueError):
            aggregate_with_defense(zero_state(2), updates, method='median')

    def test_rejects_nonfinite_values(self):
        updates = [packet(0, [float('nan')])]
        with self.assertRaises(ValueError):
            aggregate_with_defense(zero_state(1), updates, method='median')

    def test_filter_defense_is_explicitly_not_implemented(self):
        updates = [packet(0, [1.0])]
        with self.assertRaises(NotImplementedError):
            aggregate_with_defense(zero_state(1), updates,
                                   method='fedavg', defense='filter')

    def test_rejects_unknown_method(self):
        updates = [packet(0, [1.0])]
        with self.assertRaises(ValueError):
            aggregate_with_defense(zero_state(1), updates, method='unknown')


if __name__ == '__main__':
    unittest.main()
