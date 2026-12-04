"""Regression checks for independent city measurements used by the paired model."""
from datetime import datetime, timezone
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fetch_city import isd_measurements, synop_measurements, visibility


def report(text, hour="03"):
    return ["35188", "2025", "01", "01", hour, "00", text]


class CityDecodeTests(unittest.TestCase):
    def test_original_development_report(self):
        timestamp, data = synop_measurements(report(
            "AAXX 01031 35188 42/40 51802 11149 21163 39794 40255 57007 85040 333 47032=="))
        self.assertEqual(timestamp, datetime(2025, 1, 1, 3, tzinfo=timezone.utc))
        self.assertEqual(data, {"temperature_c": -14.9, "dewpoint_c": -16.3, "wind_speed_m_s": 2,
                                "wind_direction_deg": 180, "visibility_m": 4000,
                                "sea_level_pressure_hpa": 1025.5})

    def test_station_and_time_mismatch(self):
        for group in ["01031 35189", "01001 35188"]:
            with self.subTest(group=group), self.assertRaises(ValueError):
                synop_measurements(report("AAXX " + group + " 415// 60001 11108=="))

    def test_missing_groups_and_second_section(self):
        _, values = synop_measurements(report("AAXX 01034 35188 41/// 89999 00105 29/// 333 10004 20250 40125=="))
        self.assertEqual(set(values), {"wind_speed_m_s"})
        self.assertAlmostEqual(values["wind_speed_m_s"], 54.017, places=3)
        self.assertIsNone(visibility("41999"))

    def test_noaa_qc_and_sentinels(self):
        values = isd_measurements({"TMP": "+0010,1", "DEW": "+9999,5", "SLP": "10001,2",
                                   "WND": "999,9,C,0000,5", "VIS": "003000,5,9,9"})
        self.assertEqual(values, {"temperature_c": 1.0, "wind_speed_m_s": 0.0, "visibility_m": 3000.0})


if __name__ == "__main__":
    unittest.main()
