"""Build nominal-time features and labels for half-hour snowfall onset at UACC.

Past features use exact scheduled airport reports and the newest nominal city
report. Delivery times are unknown, so this is a retrospective forecast clock.
"""
import bisect
import csv
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import gzip
import io
import math
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
UTC = timezone.utc
LOCAL = ZoneInfo("Asia/Almaty")
STEP = timedelta(minutes=30)
MAX_CITY_AGE = timedelta(hours=3)
FIRST_WINTER = 2018
HOLDOUT_WINTER = 2025
CALENDAR_FEATURES = ["calendar_day_sin", "calendar_day_cos", "calendar_hour_sin", "calendar_hour_cos"]
AIR_CURRENT = ("temperature_c", "dewpoint_c", "wind_speed_m_s", "visibility_m", "qnh_hpa")
LAG_FIELDS = ("temperature_c", "dewpoint_c", "visibility_m", "qnh_hpa")
LAG_MINUTES = (30, 60, 180)
AIRPORT_FEATURES = [
    *CALENDAR_FEATURES, *("air_" + col for col in AIR_CURRENT),
    "air_wind_from_east_m_s", "air_wind_from_north_m_s", "air_dewpoint_spread_c",
    "air_visibility_is_lower_bound",
    *(f"air_change_{col}_{minutes}m" for minutes in LAG_MINUTES for col in LAG_FIELDS),
    "air_snow_reports_past_3h", "air_known_reports_past_3h",
]
CITY_CURRENT = ("temperature_c", "dewpoint_c", "wind_speed_m_s", "visibility_m", "sea_level_pressure_hpa")
CITY_FEATURES = [
    "city_age_minutes", *("city_" + col for col in CITY_CURRENT),
    "city_wind_from_east_m_s", "city_wind_from_north_m_s", "city_dewpoint_spread_c",
    "city_minus_airport_temperature_c", "city_minus_airport_dewpoint_c",
]
METADATA = ["issue_time_utc", "issue_time_local", "winter", "split", "airport_phase",
            "target_time_utc", "target_phase", "snow_onset", "city_report_time_utc"]
ALL_COLUMNS = [*METADATA, *AIRPORT_FEATURES, *CITY_FEATURES]
VALID_PHASES = {"dry", "rain", "snow", "mixed", "other_precip"}


def winter_window(year):
    start = datetime(year, 11, 1, tzinfo=LOCAL).astimezone(UTC)
    end = datetime(year + 1, 4, 1, tzinfo=LOCAL).astimezone(UTC)
    return start, end


def split_role(year):
    if year < 2023:
        return "train"
    return "validation" if year < HOLDOUT_WINTER else "test"


def utc_text(t):
    return t.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def index_csv(path, timestamp_column):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
        records = {}
        for row in csv.DictReader(stream):
            t = datetime.fromisoformat(row[timestamp_column].replace("Z", "+00:00"))
            if t.tzinfo is None:
                raise ValueError(f"Naive time in {path.name}")
            t = t.astimezone(UTC)
            if t in records:
                raise ValueError(f"Repeated timestamp {t} in {path.name}")
            records[t] = row
    return records


@contextmanager
def output_csv(path, fields):
    """Compress reproducibly. Replace the output only after its full write."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary_path.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
                    writer.writeheader()
                    yield writer
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def numeric(row, key):
    value = row.get(key)
    if value is None or value == "":
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Invalid {key}: {value}")
    return value


def difference(a, b):
    return None if a is None or b is None else round(a - b, 5)


def wind_components(row):
    speed, direction = numeric(row, "wind_speed_m_s"), numeric(row, "wind_direction_deg")
    if speed == 0:
        return 0.0, 0.0
    if speed is None or direction is None:
        return None, None
    theta = math.radians(direction)
    return round(speed * math.sin(theta), 5), round(speed * math.cos(theta), 5)


def label(airport_phase, next_phase):
    if airport_phase != "dry" or next_phase not in {"dry", "rain", "snow"}:
        return None
    return int(next_phase == "snow")


def observed_fields(issue, airport_reports, city_reports, city_timestamps):
    """Build every predictor using only source stamps at or before issue."""
    local = issue.astimezone(LOCAL)
    ordinal = (local.date() - datetime(2000, 1, 1).date()).days
    day_angle = 2 * math.pi * ordinal / 365.2425
    hour_angle = 2 * math.pi * (local.hour + local.minute / 60) / 24
    features = dict(zip(CALENDAR_FEATURES, (round(math.sin(day_angle), 8), round(math.cos(day_angle), 8),
                                           round(math.sin(hour_angle), 8), round(math.cos(hour_angle), 8))))
    current = airport_reports.get(issue, {})
    for name in AIR_CURRENT:
        features["air_" + name] = numeric(current, name)
    features["air_visibility_is_lower_bound"] = numeric(current, "visibility_is_lower_bound")
    features["air_wind_from_east_m_s"], features["air_wind_from_north_m_s"] = wind_components(current)
    features["air_dewpoint_spread_c"] = difference(features["air_temperature_c"], features["air_dewpoint_c"])
    past_reports = [airport_reports.get(issue - i * STEP, {}) for i in range(1, 7)]
    for minutes in LAG_MINUTES:
        past = past_reports[minutes // 30 - 1]
        for name in LAG_FIELDS:
            features[f"air_change_{name}_{minutes}m"] = difference(features["air_" + name], numeric(past, name))
    features["air_snow_reports_past_3h"] = sum(report.get("phase") in {"snow", "mixed"} for report in past_reports)
    features["air_known_reports_past_3h"] = sum(report.get("phase") in VALID_PHASES for report in past_reports)

    j = bisect.bisect_right(city_timestamps, issue) - 1
    city_time = city_timestamps[j] if j >= 0 and issue - city_timestamps[j] <= MAX_CITY_AGE else None
    city = city_reports[city_time] if city_time is not None else {}
    features["city_age_minutes"] = (issue - city_time).total_seconds() / 60 if city_time is not None else None
    for name in CITY_CURRENT:
        features["city_" + name] = numeric(city, name)
    features["city_wind_from_east_m_s"], features["city_wind_from_north_m_s"] = wind_components(city)
    features["city_dewpoint_spread_c"] = difference(features["city_temperature_c"], features["city_dewpoint_c"])
    features["city_minus_airport_temperature_c"] = difference(features["city_temperature_c"], features["air_temperature_c"])
    features["city_minus_airport_dewpoint_c"] = difference(features["city_dewpoint_c"], features["air_dewpoint_c"])
    return features, city_time


def winter_rows(year, airports, cities, city_stamps):
    start, end = winter_window(year)
    issue = start
    while issue < end:
        features, city_stamp = observed_fields(issue, airports, cities, city_stamps)
        current = airports.get(issue, {}).get("phase", "")
        target = issue + STEP
        future = airports.get(target, {}).get("phase", "") if target < end else ""
        yield {
            "issue_time_utc": utc_text(issue), "issue_time_local": issue.astimezone(LOCAL).isoformat(timespec="seconds"),
            "winter": f"{year}-{str(year+1)[-2:]}", "split": split_role(year), "airport_phase": current,
            "target_time_utc": utc_text(target), "target_phase": future, "snow_onset": label(current, future),
            "city_report_time_utc": utc_text(city_stamp) if city_stamp else None, **features,
        }
        issue += STEP


def build():
    airports = index_csv(DATA / "airport_reports.csv.gz", "observed_at_utc")
    cities = index_csv(DATA / "city_reports.csv.gz", "report_time_utc")
    city_stamps = sorted(cities)
    summaries = []
    for name, years in (("development", range(FIRST_WINTER, HOLDOUT_WINTER)), ("holdout", (HOLDOUT_WINTER,))):
        with output_csv(DATA / f"{name}.csv.gz", ALL_COLUMNS) as writer:
            for year in years:
                counts = Counter()
                for row in winter_rows(year, airports, cities, city_stamps):
                    writer.writerow(row)
                    counts["half_hour_slots"] += 1
                    counts["airport_reports_present"] += int(bool(row["airport_phase"]))
                    counts["city_asof_present"] += int(bool(row["city_report_time_utc"]))
                    if name == "development":
                        counts["eligible_issues"] += int(row["snow_onset"] is not None)
                        counts["snow_onset_issues"] += int(row["snow_onset"] == 1)
                begin, end = winter_window(year)
                summaries.append({
                    "winter": f"{year}-{str(year+1)[-2:]}", "split": split_role(year),
                    "start_utc": utc_text(begin), "end_utc_exclusive": utc_text(end), **counts,
                })
    fields = ["winter", "split", "start_utc", "end_utc_exclusive", "half_hour_slots", "airport_reports_present",
              "city_asof_present", "eligible_issues", "snow_onset_issues"]
    with (DATA / "coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        wr = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        wr.writeheader()
        wr.writerows(summaries)
    print("Saved seven development winters and one outcome-blinded final coverage row.")


if __name__ == "__main__":
    build()
