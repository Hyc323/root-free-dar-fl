import unittest

from fl_platform.reputation import ReputationState
from fl_platform.selection import (
    FairnessAwareReputationSelector, RandomSelector, ReputationSelector,
)


class RandomSelectorTest(unittest.TestCase):
    def test_selects_k_unique_clients(self):
        selector = RandomSelector(k=4, seed=7)
        result = selector.select(range(10), round_id=1)
        self.assertEqual(len(result.selected_ids), 4)
        self.assertEqual(len(set(result.selected_ids)), 4)
        self.assertEqual(len(result.plans), 4)

    def test_deterministic_per_round(self):
        selector = RandomSelector(k=5, seed=7)
        first = selector.select(range(10), round_id=2)
        second = selector.select(range(10), round_id=2)
        self.assertEqual(first.selected_ids, second.selected_ids)

    def test_forced_ids_are_selected(self):
        selector = RandomSelector(k=3, seed=7, force_ids=[0, 1])
        result = selector.select(range(10), round_id=1)
        self.assertIn(0, result.selected_ids)
        self.assertIn(1, result.selected_ids)


class ReputationSelectorTest(unittest.TestCase):
    def test_selects_k_unique_and_forced(self):
        selector = ReputationSelector(k=4, seed=7, force_ids=[0, 1])
        result = selector.select(range(10), round_id=1)
        self.assertEqual(len(result.selected_ids), 4)
        self.assertEqual(len(set(result.selected_ids)), 4)
        self.assertIn(0, result.selected_ids)
        self.assertIn(1, result.selected_ids)
        self.assertEqual(len(result.plans), 4)

    def test_deterministic_per_round(self):
        selector = ReputationSelector(k=5, seed=7)
        self.assertEqual(
            selector.select(range(10), round_id=2).selected_ids,
            selector.select(range(10), round_id=2).selected_ids,
        )

    def test_high_trust_selected_more_but_low_trust_not_excluded(self):
        reputation = ReputationState()
        reputation.ensure(range(10))
        for client_id in range(10):
            reputation.score[client_id] = 0.1
        reputation.score[1] = 1.0

        selector = ReputationSelector(
            k=1, seed=11, exploration_floor=0.1, score_power=1.0,
        )
        counts = {client_id: 0 for client_id in range(10)}
        for round_id in range(1, 201):
            selected = selector.select(range(10), round_id, reputation).selected_ids[0]
            counts[selected] += 1

        self.assertGreater(counts[1], 100)
        self.assertGreater(counts[0], 0)
        self.assertGreater(counts[2], 0)

    def test_plan_uses_round_budget(self):
        selector = ReputationSelector(k=3, seed=7, local_epochs=2,
                                      learning_rate=0.005)
        result = selector.select(range(10), round_id=1)
        for plan in result.plans:
            self.assertEqual(plan.local_epochs, 2)
            self.assertAlmostEqual(plan.learning_rate, 0.005)


class FairnessSelectorTest(unittest.TestCase):
    def _reputation(self):
        reputation = ReputationState()
        reputation.ensure(range(10))
        for client_id in range(5):
            reputation.score[client_id] = 0.1
        for client_id in range(5, 10):
            reputation.score[client_id] = 1.0
        return reputation

    def test_quota_zero_matches_reputation_selector(self):
        base = ReputationSelector(k=4, seed=7, exploration_floor=0.3)
        fair = FairnessAwareReputationSelector(
            k=4, seed=7, exploration_floor=0.3, fairness_quota=0,
        )
        reputation = self._reputation()
        for round_id in range(1, 11):
            self.assertEqual(
                base.select(range(10), round_id, reputation).selected_ids,
                fair.select(range(10), round_id, reputation).selected_ids,
            )

    def test_quota_improves_min_participation(self):
        base = ReputationSelector(k=4, seed=7, exploration_floor=0.3)
        fair = FairnessAwareReputationSelector(
            k=4, seed=7, exploration_floor=0.3, fairness_quota=1,
        )
        reputation = self._reputation()
        base_counts = {client_id: 0 for client_id in range(10)}
        fair_counts = {client_id: 0 for client_id in range(10)}
        for round_id in range(1, 31):
            for client_id in base.select(range(10), round_id, reputation).selected_ids:
                base_counts[client_id] += 1
            for client_id in fair.select(range(10), round_id, reputation).selected_ids:
                fair_counts[client_id] += 1
        self.assertGreater(min(fair_counts.values()), min(base_counts.values()))
        self.assertGreaterEqual(min(fair_counts.values()), 2)

    def test_quota_selects_k_unique_and_forced(self):
        selector = FairnessAwareReputationSelector(
            k=4, seed=7, force_ids=[0, 1], fairness_quota=1,
        )
        result = selector.select(range(10), round_id=1)
        self.assertEqual(len(result.selected_ids), 4)
        self.assertEqual(len(set(result.selected_ids)), 4)
        self.assertIn(0, result.selected_ids)
        self.assertIn(1, result.selected_ids)
        self.assertTrue(result.info['fairness_selected'])

    def test_quota_excludes_low_trust_client(self):
        reputation = ReputationState()
        reputation.ensure(range(10))
        for client_id in range(10):
            reputation.score[client_id] = 1.0
        reputation.score[0] = 0.1
        selector = FairnessAwareReputationSelector(
            k=3, seed=7, exploration_floor=0.3,
            fairness_quota=1, quota_trust_floor=0.5,
        )
        for round_id in range(1, 11):
            result = selector.select(range(10), round_id, reputation)
            self.assertNotIn(0, result.info['fairness_selected'])
            self.assertGreaterEqual(result.info['quota_pool_size'], 1)

    def test_adaptive_gate_switches_on_high_risk(self):
        reputation = ReputationState()
        reputation.ensure(range(10))
        selector = FairnessAwareReputationSelector(
            k=4, seed=7, adaptive=True,
            alert_risk_threshold=0.6, alert_min_clients=2,
            alert_score_power=2.0, alert_quota_trust_floor=0.4,
            alert_patience=2,
        )
        for client_id in range(10):
            reputation.risk[client_id] = 0.0
        normal = selector.select(range(10), 1, reputation)
        self.assertFalse(normal.info['attack_alert'])
        self.assertEqual(normal.info['effective_score_power'], 1.0)

        reputation.risk[0] = 0.9
        reputation.risk[1] = 0.9
        alert = selector.select(range(10), 2, reputation)
        self.assertTrue(alert.info['attack_alert'])
        self.assertEqual(alert.info['effective_score_power'], 2.0)
        self.assertAlmostEqual(alert.info['effective_quota_trust_floor'], 0.4)

        reputation.risk[0] = 0.0
        reputation.risk[1] = 0.0
        self.assertTrue(selector.select(range(10), 3, reputation).info['attack_alert'])
        self.assertTrue(selector.select(range(10), 4, reputation).info['attack_alert'])
        self.assertFalse(selector.select(range(10), 5, reputation).info['attack_alert'])

    def test_adaptive_cosine_metric_alerts_on_negative_direction(self):
        reputation = ReputationState()
        reputation.ensure(range(10))
        for client_id in range(10):
            reputation.last_cosines[client_id] = 0.4
        selector = FairnessAwareReputationSelector(
            k=4, seed=7, adaptive=True, alert_metric='cosine',
            alert_cosine_threshold=-0.05, alert_min_clients=1,
            alert_score_power=2.0, alert_quota_trust_floor=0.4,
            alert_patience=0,
        )
        normal = selector.select(range(10), 1, reputation)
        self.assertFalse(normal.info['attack_alert'])
        reputation.last_cosines[0] = -0.2
        alert = selector.select(range(10), 2, reputation)
        self.assertTrue(alert.info['attack_alert'])
        self.assertEqual(alert.info['effective_score_power'], 2.0)

    def test_adaptive_disabled_ignores_risk(self):
        reputation = ReputationState()
        reputation.ensure(range(10))
        reputation.risk[0] = 0.9
        reputation.risk[1] = 0.9
        selector = FairnessAwareReputationSelector(k=4, seed=7)
        result = selector.select(range(10), 1, reputation)
        self.assertFalse(result.info['attack_alert'])
        self.assertEqual(result.info['effective_score_power'], 1.0)

    def test_deterministic_sequence_from_fresh_selector(self):
        reputation = self._reputation()
        first = FairnessAwareReputationSelector(k=3, seed=11, fairness_quota=1)
        second = FairnessAwareReputationSelector(k=3, seed=11, fairness_quota=1)
        for round_id in range(1, 11):
            self.assertEqual(
                first.select(range(10), round_id, reputation).selected_ids,
                second.select(range(10), round_id, reputation).selected_ids,
            )


if __name__ == '__main__':
    unittest.main()
