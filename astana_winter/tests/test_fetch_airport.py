import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from fetch_airport import classify, normalize, reported_fields, windows


class AirportParsingTests(unittest.TestCase):
    def test_project_definition_of_falling_weather(self):
        examples = {
            "CAVOK": "dry", "-SN DRSN":"snow", "BL SN":"dry", "VCSH":"dry",
            "RERA":"dry", "-SHRASN":"mixed", "FZDZ":"rain", "PL":"other_precip",
            "CAVOK TEMPO -SN":"dry", "CAVOK BECMG -SHRA":"dry",
        }
        for weather, expected in examples.items():
            with self.subTest(weather=weather):
                if "TEMPO" in weather or "BECMG" in weather:
                    initial, trend = weather.split(" ", 1)
                    body = f"{initial} 08/05 Q1018 {trend}"
                else:
                    body = f"{weather} 08/05 Q1018"
                self.assertEqual(classify(f"UACC 010100Z 07006MPS {body}")[0], expected)

    def test_reported_weather_measurements(self):
        raw = "UACC 071930Z 08002MPS 060V100 5000 R22/P2000 BR NSC M03/M04 Q1024 TEMPO 07007MPS 0500"
        fields = reported_fields(raw)
        self.assertEqual(fields, {"wind_direction_deg":80,"wind_speed_m_s":2,"visibility_m":5000,
                                  "visibility_is_lower_bound":0,"temperature_c":-3,"dewpoint_c":-4,"qnh_hpa":1024})
        fields = reported_fields("UACC 010100Z VRB01MPS CAVOK 08/05 Q1018")
        self.assertIsNone(fields["wind_direction_deg"])
        self.assertEqual(fields["visibility_m"], 10000)
        self.assertEqual(fields["visibility_is_lower_bound"], 1)

    def test_times_and_offset(self):
        for y, expected in [(2023,"+06:00"),(2026,"+05:00")]:
            d = datetime(y, 10, 1, 1, 0, tzinfo=timezone.utc)
            row = normalize(dict(metar="UACC 010100Z 07006MPS CAVOK 08/05 Q1018 NOSIG RMK QFE732/0976",
                                 wxcodes="M"), d)
            self.assertTrue(row["observed_at_local"].endswith(expected))
            self.assertEqual(row["phase"],"dry")
            self.assertEqual(row["weather_codes"],"")
        with self.assertRaises(ValueError):
            normalize(dict(metar="UACC 010130Z 07006MPS CAVOK 08/05 Q1018",wxcodes="M"),d)
        seasons = list(windows())
        self.assertEqual(len(seasons),40)
        nov = next(w for w in seasons if w[0]=="2025-11")
        self.assertEqual(nov[2],datetime(2025,10,31,19,tzinfo=timezone.utc))
        self.assertEqual(nov[3],datetime(2025,11,30,19,tzinfo=timezone.utc))
        for year in range(2018,2026):
            bounds = [(a,b) for _,y,a,b in seasons if y==year]
            self.assertEqual(len(bounds),5)
            self.assertTrue(all(a[1] == b[0] for a,b in zip(bounds,bounds[1:])))



if __name__ == "__main__":
    unittest.main()
