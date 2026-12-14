import inspect
import unittest

from fl_platform.defenses import (
    fltrust_aggregation, reputation_aggregation, reputation_filter,
)
from fl_platform.reputation import direction as reputation_direction
from fl_platform.reputation import fltrust as reputation_fltrust
from fl_platform.reputation import state as reputation_state
from fl_platform.selection import (
    fairness_selector, random_selector, reputation_selector,
)


class NoTruthLeakageTest(unittest.TestCase):
    def test_selector_and_reputation_do_not_read_attack_truth(self):
        sources = [
            inspect.getsource(random_selector),
            inspect.getsource(reputation_selector),
            inspect.getsource(fairness_selector),
            inspect.getsource(reputation_state),
            inspect.getsource(reputation_aggregation),
            inspect.getsource(reputation_filter),
            inspect.getsource(reputation_direction),
            inspect.getsource(reputation_fltrust),
            inspect.getsource(fltrust_aggregation),
        ]
        for source in sources:
            self.assertNotIn('attack_truth', source)


if __name__ == '__main__':
    unittest.main()
