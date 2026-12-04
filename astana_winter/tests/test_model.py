import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from model import NO_ALERT_THRESHOLD, metrics, seasonal_fit, select_threshold


class ModelProtocolTests(unittest.TestCase):
    def test_tied_probabilities_cannot_be_split_to_hit_alarm_budget(self):
        labels = np.array([1, 0, 1, 0, 1, 0])
        probabilities = np.array([.9, .8, .8, .8, .7, .7])
        # At .8 two dry endpoints trigger; one false call is allowed here.
        self.assertEqual(select_threshold(labels, probabilities, .5), .9)

    def test_never_alert_can_win_if_no_hit_fits_budget(self):
        labels = np.array([0, 1])
        probabilities = np.array([.8, .8])
        self.assertEqual(select_threshold(labels, probabilities, .4), NO_ALERT_THRESHOLD)
        result = metrics(labels, probabilities, NO_ALERT_THRESHOLD, .4)
        self.assertIsNone(result["precision"])
        self.assertEqual(result["misses"], 1)

    def test_seasonal_missing_month_uses_only_pooled_train_rate(self):
        frame = pd.DataFrame({"issue_time_local": ["2019-11-01", "2019-11-02", "2020-01-01"],
                              "snow_onset": [1, 0, 0]})
        frequencies = seasonal_fit(frame)["monthly_probabilities"]
        self.assertAlmostEqual(frequencies[12], 1/3)
        self.assertAlmostEqual(frequencies[11], (1 + 10/3)/12)


if __name__ == "__main__":
    unittest.main()
