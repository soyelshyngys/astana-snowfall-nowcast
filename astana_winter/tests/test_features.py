"""Boundary and reconstruction tests for archived as-of joins."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from features import AIRPORT_FEATURES, CITY_FEATURES, STEP, label, observed_fields, winter_rows, winter_window

UTC = timezone.utc


class FeatureTests(unittest.TestCase):
    def test_weather_observations_are_time_aligned(self):
        issue = datetime(2023, 12, 10, 12, tzinfo=UTC)
        air = {
            issue: {"temperature_c": -2, "phase": "dry"},
            issue - STEP: {"temperature_c": -4, "phase": "snow"},
            issue + STEP: {"temperature_c": 90, "phase": "snow"},
            issue - timedelta(minutes=17): {"temperature_c": 70, "phase": "snow"},
        }
        older = issue - timedelta(hours=3)
        city = {
            older: {"temperature_c": -9, "wind_speed_m_s": 0, "wind_direction_deg": ""},
            issue + STEP: {"temperature_c": 35},
        }
        fields, city_time = observed_fields(issue, air, city, sorted(city))
        self.assertEqual(set(fields), set(AIRPORT_FEATURES + CITY_FEATURES))
        self.assertEqual(city_time, older)
        self.assertEqual(fields["city_age_minutes"], 180)
        self.assertEqual(fields["city_minus_airport_temperature_c"], -7)
        self.assertEqual(fields["city_wind_from_east_m_s"], 0)
        self.assertEqual(fields["air_change_temperature_c_30m"], 2)
        self.assertIsNone(fields["air_change_temperature_c_60m"])
        self.assertEqual(fields["air_known_reports_past_3h"], 1)
        self.assertEqual(fields["air_snow_reports_past_3h"], 1)
        # Remove future information and all engineered predictors must agree.
        del air[issue + STEP]
        del city[issue + STEP]
        self.assertEqual((fields, city_time), observed_fields(issue, air, city, sorted(city)))
        f_next, t_next = observed_fields(issue + STEP, air, city, sorted(city))
        self.assertIsNone(t_next)
        self.assertIsNone(f_next["city_temperature_c"])

    def test_labels_partial_and_out_of_season(self):
        self.assertEqual(label("dry", "snow"), 1)
        self.assertEqual(label("dry", "rain"), 0)
        for condition in ("mixed", "unknown", "other_precip", ""):
            self.assertIsNone(label("dry", condition))
            self.assertIsNone(label(condition, "snow"))
        _, end = winter_window(2023)
        last = end - STEP
        air = {last: {"phase":"dry"}, end: {"phase": "snow"}}
        from collections import deque
        row = deque(winter_rows(2023, air, {}, []), maxlen=1)[0]
        self.assertIsNone(row["snow_onset"])
        self.assertEqual(row["target_phase"], "")

    def test_2024_offset_change(self):
        start, end = winter_window(2023)
        self.assertEqual(start, datetime(2023,10,31,18,tzinfo=UTC))
        self.assertEqual(end, datetime(2024,3,31,19,tzinfo=UTC))
        self.assertEqual((end-start)//STEP, 152*48+2)


if __name__ == "__main__":
    unittest.main()
