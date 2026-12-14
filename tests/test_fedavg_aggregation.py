"""用可手算的非等权案例验证FedAvg，而不是只检查程序能启动。"""
import unittest

import torch

from fl_platform.fedavg import aggregate_updates


class FedAvgTests(unittest.TestCase):
    def setUp(self):
        self.state = {'weight': torch.tensor([10.0, 20.0])}
        self.updates = [
            {'client_id': 0, 'global_model_version': 0, 'n_samples': 1,
             'delta_model': {'weight': torch.tensor([1.0, 3.0])}},
            {'client_id': 1, 'global_model_version': 0, 'n_samples': 3,
             'delta_model': {'weight': torch.tensor([5.0, 7.0])}},
        ]

    def test_sample_weighted_updates(self):
        result, weights = aggregate_updates(self.state, self.updates)
        # 权重1/4和3/4，平均增量为[4,6]，新模型应为[14,26]。
        torch.testing.assert_close(result['weight'], torch.tensor([14.0, 26.0]))
        self.assertEqual(weights, {0: 0.25, 1: 0.75})
        torch.testing.assert_close(self.state['weight'], torch.tensor([10.0, 20.0]))
        torch.testing.assert_close(self.updates[0]['delta_model']['weight'], torch.tensor([1.0, 3.0]))

    def test_reject_mixed_model_versions(self):
        self.updates[1]['global_model_version'] = 1
        with self.assertRaises(ValueError):
            aggregate_updates(self.state, self.updates)


if __name__ == '__main__':
    unittest.main()
