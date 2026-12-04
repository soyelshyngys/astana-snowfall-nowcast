import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit import best_feasible_point, independent_metrics


class IndependentScoreTests(unittest.TestCase):
    def test_average_precision_with_ties_and_calendar_rate(self):
        result = independent_metrics([.8, .8, .6, .3], [0, 1, 1, 0], [1, 1, 0, 0], 84, .25)
        self.assertAlmostEqual(result["average_precision"], (.5 + 2 / 3) / 2)
        self.assertEqual(result["false_alerts_per_week"], 4)
        self.assertEqual(result["precision"], .5)

    def test_budget_respects_entire_tied_group(self):
        # First score group alone would spend two false alerts in a half week.
        hits, errors, threshold = best_feasible_point([.8, .8, .8, .6], [1, 0, 0, 1], .5)
        self.assertEqual((hits,errors), (0,0))
        self.assertTrue(math.isinf(threshold))

    def test_maximize_hits_then_minimize_false_calls(self):
        hits, errors, threshold = best_feasible_point([.9,.7,.5,.3], [1,0,1,0], 1)
        self.assertEqual((hits,errors,threshold), (2,1,.5))


if __name__ == "__main__":
    unittest.main()
