import unittest

import torch

import torch

from fl_platform.defenses.reputation_aggregation import aggregate_with_reputation
from fl_platform.defenses.reputation_filter import aggregate_with_filtered_reputation
from fl_platform.defenses.fltrust_aggregation import aggregate_with_fltrust
from fl_platform.defenses.reputation_gated import aggregate_with_gated_reputation
from fl_platform.reputation.fltrust import fltrust_cosine_scores
from fl_platform.reputation import ReputationState


def packet(client_id, vector):
    delta = {'w': torch.tensor(vector, dtype=torch.float32)}
    return {
        'client_id': client_id,
        'global_model_version': 0,
        'n_samples': 100,
        'delta_model': delta,
        'update_norm': float(torch.linalg.vector_norm(delta['w'])),
    }


class ReputationAggregationTest(unittest.TestCase):
    def test_weights_sum_to_one_and_state_shape(self):
        global_state = {'w': torch.zeros(3)}
        updates = [
            {'client_id': 0, 'global_model_version': 0, 'n_samples': 10,
             'delta_model': {'w': torch.tensor([1.0, 1.0, 1.0])}, 'update_norm': 1.732},
            {'client_id': 1, 'global_model_version': 0, 'n_samples': 30,
             'delta_model': {'w': torch.tensor([2.0, 2.0, 2.0])}, 'update_norm': 3.464},
        ]
        reputation = ReputationState()
        result = aggregate_with_reputation(global_state, updates, reputation,
                                           clip_factor=2.0, trust_floor=0.1)
        self.assertEqual(tuple(result.new_state['w'].shape), (3,))
        self.assertAlmostEqual(sum(result.weights.values()), 1.0, places=6)
        self.assertIn('trust_scores', result.info)

    def test_sample_cv_adaptive_clip_switches_factor(self):
        global_state = {'w': torch.zeros(2)}
        def make_updates(samples):
            return [
                {'client_id': i, 'global_model_version': 0, 'n_samples': n,
                 'delta_model': {'w': torch.tensor([1.0, 1.0])},
                 'update_norm': 1.414}
                for i, n in enumerate(samples)
            ]
        reputation = ReputationState()
        high_cv = aggregate_with_reputation(
            global_state, make_updates([10, 10, 10, 100]), reputation,
            clip_factor=2.0, adaptive_clip=True,
            adaptive_clip_metric='sample_cv',
            clip_sample_cv_threshold=0.5,
            clip_factor_low=1.0, clip_factor_high=2.0,
        )
        self.assertEqual(high_cv.info['effective_clip_factor'], 1.0)
        low_cv = aggregate_with_reputation(
            global_state, make_updates([10, 10, 11, 9]), ReputationState(),
            clip_factor=2.0, adaptive_clip=True,
            adaptive_clip_metric='sample_cv',
            clip_sample_cv_threshold=0.5,
            clip_factor_low=1.0, clip_factor_high=2.0,
        )
        self.assertEqual(low_cv.info['effective_clip_factor'], 2.0)

    def test_risk_updates_without_attack_truth(self):
        updates = [
            {'client_id': 0, 'update_norm': 1.0},
            {'client_id': 1, 'update_norm': 1.1},
            {'client_id': 2, 'update_norm': 8.0},
        ]
        state = ReputationState(alpha=1.0, floor=0.1)
        scores = state.update_from_updates(updates)
        self.assertLess(scores[2], scores[0])
        self.assertGreaterEqual(scores[2], 0.1)

    def test_direction_signal_flags_sign_flip(self):
        updates = [packet(i, [1.0, 0.5]) for i in range(6)]
        updates += [packet(6, [-1.0, -0.5]), packet(7, [-1.0, -0.5])]
        state = ReputationState(alpha=1.0, floor=0.1, direction_weight=1.0)
        scores = state.update_from_updates(updates)
        self.assertGreater(state.last_cosines[0], 0.9)
        self.assertLess(state.last_cosines[6], -0.9)
        self.assertLess(scores[6], scores[0])
        self.assertLess(scores[7], scores[0])
        self.assertAlmostEqual(scores[6], 0.1, places=6)

    def test_direction_weight_zero_keeps_norm_only_behavior(self):
        updates = [packet(i, [1.0, 0.5]) for i in range(6)]
        updates += [packet(6, [-1.0, -0.5]), packet(7, [-1.0, -0.5])]
        state = ReputationState(alpha=1.0, floor=0.1, direction_weight=0.0)
        scores = state.update_from_updates(updates)
        self.assertTrue(all(abs(score - 1.0) < 1e-6 for score in scores.values()))

    def test_filtered_reputation_drops_negative_direction_clients(self):
        global_state = {'w': torch.zeros(2)}
        updates = [packet(i, [1.0, 0.5]) for i in range(6)]
        updates += [packet(6, [-1.0, -0.5]), packet(7, [-1.0, -0.5])]
        reputation = ReputationState()
        result = aggregate_with_filtered_reputation(
            global_state, updates, reputation,
            filter_cosine_threshold=-0.05, filter_min_clients=3,
        )
        self.assertEqual(result.info['filtered_clients'], [6, 7])
        self.assertEqual(set(result.weights), {0, 1, 2, 3, 4, 5})
        self.assertAlmostEqual(sum(result.weights.values()), 1.0, places=6)

    def test_filter_falls_back_when_too_few_clients(self):
        global_state = {'w': torch.zeros(2)}
        updates = [packet(i, [1.0, 0.5]) for i in range(6)]
        updates += [packet(6, [-1.0, -0.5]), packet(7, [-1.0, -0.5])]
        reputation = ReputationState()
        result = aggregate_with_filtered_reputation(
            global_state, updates, reputation,
            filter_cosine_threshold=-0.05, filter_min_clients=7,
        )
        self.assertTrue(result.info['filter_fallback'])
        self.assertEqual(result.info['filtered_clients'], [])
        self.assertEqual(len(result.weights), 8)

    def test_filter_bottom_k_drops_lowest_direction(self):
        global_state = {'w': torch.zeros(2)}
        updates = [packet(i, [1.0, 0.5 + 0.01 * i]) for i in range(6)]
        updates += [packet(6, [-1.0, -0.5]), packet(7, [-1.0, -0.5])]
        reputation = ReputationState()
        result = aggregate_with_filtered_reputation(
            global_state, updates, reputation,
            filter_bottom_k=2, filter_min_clients=3,
        )
        self.assertEqual(set(result.info['filtered_clients']), {6, 7})

    def test_fltrust_scores_aligned_and_flipped(self):
        updates = [packet(0, [1.0, 0.0]), packet(1, [-1.0, 0.0]),
                   packet(2, [0.0, 1.0])]
        root_delta = {'w': torch.tensor([1.0, 0.0])}
        scores = fltrust_cosine_scores(updates, root_delta)
        self.assertAlmostEqual(scores[0], 1.0, places=5)
        self.assertEqual(scores[1], 0.0)
        self.assertEqual(scores[2], 0.0)

    def test_fltrust_aggregation_excludes_negative_cosine(self):
        global_state = {'w': torch.zeros(2)}
        updates = [packet(0, [1.0, 0.0]), packet(1, [-1.0, 0.0])]
        root_delta = {'w': torch.tensor([1.0, 0.0])}
        result = aggregate_with_fltrust(global_state, updates, root_delta)
        self.assertAlmostEqual(result.weights[0], 1.0, places=6)
        self.assertAlmostEqual(result.weights[1], 0.0, places=6)
        self.assertAlmostEqual(float(result.new_state['w'][0]), 1.0, places=6)

    def test_fltrust_falls_back_on_zero_root(self):
        global_state = {'w': torch.zeros(2)}
        updates = [packet(0, [1.0, 0.0]), packet(1, [-1.0, 0.0])]
        root_delta = {'w': torch.zeros(2)}
        result = aggregate_with_fltrust(global_state, updates, root_delta)
        self.assertTrue(result.info['fltrust_fallback'])
        self.assertAlmostEqual(sum(result.weights.values()), 1.0, places=6)

    def test_gated_reputation_filters_on_alert_only(self):
        global_state = {'w': torch.zeros(2)}
        updates = [packet(0, [1.0, 0.0]), packet(1, [1.0, 0.0]),
                   packet(2, [1.0, 0.0]), packet(3, [-1.0, 0.0])]
        reputation = ReputationState()
        result = aggregate_with_gated_reputation(
            global_state, updates, reputation,
            alert_cosine_threshold=-0.05, alert_min_clients=1,
            keep_k=3, score_mode='direction',
        )
        self.assertTrue(result.info['gated_alert'])
        self.assertEqual(result.info['gated_filtered_clients'], [3])
        self.assertEqual(set(result.weights), {0, 1, 2})
        self.assertAlmostEqual(sum(result.weights.values()), 1.0, places=6)

    def test_gated_reputation_keeps_all_without_alert(self):
        global_state = {'w': torch.zeros(2)}
        updates = [packet(0, [1.0, 0.0]), packet(1, [1.0, 0.0]),
                   packet(2, [1.0, 0.0])]
        reputation = ReputationState()
        result = aggregate_with_gated_reputation(
            global_state, updates, reputation,
            alert_cosine_threshold=-0.05, alert_min_clients=1,
            keep_k=2, score_mode='direction',
        )
        self.assertFalse(result.info['gated_alert'])
        self.assertEqual(result.info['gated_filtered_clients'], [])
        self.assertEqual(len(result.weights), 3)

    def test_gated_hinge_penalizes_low_trust_on_negative_direction(self):
        global_state = {'w': torch.zeros(2)}
        updates = [packet(0, [1.0, 0.0]), packet(1, [-1.0, 0.0]),
                   packet(2, [1.0, 0.0])]
        reputation = ReputationState()
        reputation.score = {0: 1.0, 1: 0.4, 2: 1.0}
        reputation.risk = {0: 0.0, 1: 0.6, 2: 0.0}
        base = aggregate_with_reputation(global_state, updates, reputation)
        gated = aggregate_with_reputation(
            global_state, updates, reputation,
            hinge_threshold=0.6, hinge_gamma=2.0,
            gate_cosine_threshold=-0.05, gate_min_clients=1,
        )
        self.assertTrue(gated.info['hinge_alert'])
        self.assertLess(gated.weights[1], base.weights[1])
        self.assertAlmostEqual(sum(gated.weights.values()), 1.0, places=6)

    def test_gated_hinge_not_applied_without_alert(self):
        global_state = {'w': torch.zeros(2)}
        updates = [packet(0, [1.0, 0.0]), packet(1, [1.0, 0.0])]
        reputation = ReputationState()
        reputation.score = {0: 1.0, 1: 0.4}
        reputation.risk = {0: 0.0, 1: 0.6}
        base = aggregate_with_reputation(global_state, updates, reputation)
        gated = aggregate_with_reputation(
            global_state, updates, reputation,
            hinge_threshold=0.6, hinge_gamma=2.0,
            gate_cosine_threshold=-0.05, gate_min_clients=1,
        )
        self.assertFalse(gated.info['hinge_alert'])
        self.assertAlmostEqual(gated.weights[1], base.weights[1], places=6)

    def test_trust_gamma_sharpens_low_trust_weight(self):
        global_state = {'w': torch.zeros(1)}
        updates = [
            {'client_id': 0, 'global_model_version': 0, 'n_samples': 10,
             'delta_model': {'w': torch.tensor([1.0])}, 'update_norm': 1.0},
            {'client_id': 1, 'global_model_version': 0, 'n_samples': 10,
             'delta_model': {'w': torch.tensor([1.0])}, 'update_norm': 1.0},
        ]
        reputation = ReputationState()
        reputation.score = {0: 1.0, 1: 0.5}
        reputation.risk = {0: 0.0, 1: 0.5}
        linear = aggregate_with_reputation(
            global_state, updates, reputation, trust_gamma=1.0)
        sharp = aggregate_with_reputation(
            global_state, updates, reputation, trust_gamma=3.0)
        self.assertAlmostEqual(sum(linear.weights.values()), 1.0, places=6)
        self.assertAlmostEqual(sum(sharp.weights.values()), 1.0, places=6)
        self.assertLess(sharp.weights[1], linear.weights[1])
        self.assertGreater(sharp.weights[0], linear.weights[0])


if __name__ == '__main__':
    unittest.main()
