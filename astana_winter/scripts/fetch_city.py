"""Retrieve Astana city SYNOP observations for the eight local Nov–Mar windows."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen
from zoneinfo import ZoneInfo

DATA = Path(__file__).resolve().parents[1] / "data"
UTC = timezone.utc
LOCAL = ZoneInfo("Asia/Almaty")
STATION = "0-20000-0-35188"
FILE_STATION = "35188099999"
WMO = "https://oscar.wmo.int/surface/rest/api/search/station?wigosId=" + STATION
KZ = "https://wis2box.kazhydromet.kz/oapi/collections/stations/items/" + STATION + "?f=json"
ISD = "https://noaa-global-hourly-pds.s3.amazonaws.com"
OGIMET = "https://www.ogimet.com/cgi-bin/getsynop"
SOURCE_ISD, SOURCE_OG = "NOAA_ISD_FM12", "OGIMET_AAXX"
OG_RUN = [
    ("202510300000", "202510312359"), ("202511010000", "202511302359"),
    ("202512010000", "202512312359"), ("202601010000", "202601312359"),
    ("202602010000", "202602142359"), ("202602150000", "202602282359"),
    ("202603010000", "202603312359"),
]
OG_CHECK = ("202501010000", "202501142359")
FIELDS = {
    "temperature_c": ("TMP", 0, 1, 9999, 10),
    "dewpoint_c": ("DEW", 0, 1, 9999, 10),
    "wind_speed_m_s": ("WND", 3, 4, 9999, 10),
    "wind_direction_deg": ("WND", 0, 1, 999, 1),
    "visibility_m": ("VIS", 0, 1, 999999, 1),
    "sea_level_pressure_hpa": ("SLP", 0, 1, 99999, 10),
}
DAY = timedelta(days=1)
SYNOP = re.compile(r"^SYN[0-9]{3}35188(?:\s|$)")


def utc(value):
    return value.isoformat().replace("+00:00", "Z")


def local_window(year):
    return (datetime(year, 11, 1, tzinfo=LOCAL).astimezone(UTC),
            datetime(year + 1, 4, 1, tzinfo=LOCAL).astimezone(UTC))


def fetch(url, cache, filename):
    path = cache / filename if cache else None
    if path and path.exists():
        data = path.read_bytes()
    else:
        for attempt in range(4):
            try:
                with urlopen(url, timeout=45) as response:
                    data = response.read()
                if not data:
                    raise ValueError("Empty response for " + url)
                if url.startswith(OGIMET) and not data.lstrip().startswith(b"35188,"):
                    raise ValueError("OGIMET returned no matching reports for " + url)
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return data, {"url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def station_metadata(cache):
    wmo, wm = fetch(WMO, cache, "wmo.json")
    kz, km = fetch(KZ, cache, "kazhydromet.json")
    entries = json.loads(wmo)["stationSearchResults"]
    station = json.loads(kz)
    x, y = station["geometry"]["coordinates"][:2]
    if (len(entries) != 1 or entries[0]["wigosId"] != STATION or station["id"] != STATION or
            station["properties"]["traditional_station_identifier"] != "35188" or
            abs(entries[0]["latitude"] - y) > 0.001 or abs(entries[0]["longitude"] - x) > 0.001):
        raise ValueError("Kazhydromet and WMO station metadata disagree")
    return {"wigos_id": STATION, "wmo_number": "35188", "name": entries[0]["name"],
            "longitude": x, "latitude": y, "wmo": wm, "kazhydromet": km}


def isd_measurements(row):
    values = {}
    for name, (key, value_index, qc_index, sentinel, divisor) in FIELDS.items():
        parts = (row.get(key) or "").split(",")
        if len(parts) > qc_index and parts[qc_index] in {"1", "5"}:
            code = int(parts[value_index])
            if code != sentinel:
                values[name] = code / divisor
    return values


def visibility(group):
    if not re.fullmatch(r"[0-9/]{3}\d{2}", group):
        return None
    vv = int(group[-2:])
    if 1 <= vv <= 50:
        return vv * 100
    if 56 <= vv <= 80:
        return (vv - 50) * 1000
    if 81 <= vv <= 88:
        return (30 + 5 * (vv - 80)) * 1000
    return {91: 50, 92: 200, 93: 500, 94: 1000, 95: 2000, 96: 4000,
            97: 10000, 98: 20000}.get(vv)


def synop_measurements(row):
    if len(row) != 7 or row[0] != "35188":
        raise ValueError("Invalid OGIMET CSV station or shape")
    stamp = datetime(*(int(n) for n in row[1:6]), tzinfo=UTC)
    groups = row[-1].rstrip().rstrip("=").split()
    if (len(groups) < 5 or groups[0] != "AAXX" or groups[2] != "35188" or
            not re.fullmatch(r"\d{4}[0-9/]", groups[1]) or
            groups[1][:4] != stamp.strftime("%d%H")):
        raise ValueError("Mismatched or malformed SYNOP station or time")
    section = []
    for g in groups[5:]:
        if g.startswith("222") and len(g) == 5 or g in {"333", "444", "555", "666"}:
            break
        section.append(g)
    result = {}
    for group, field in [("1", "temperature_c"), ("2", "dewpoint_c")]:
        match = next((g for g in section if re.fullmatch(group + r"[01]\d{3}", g)), None)
        if match:
            result[field] = (-1 if match[1] == "1" else 1) * int(match[2:]) / 10
    pressure = next((g for g in section if re.fullmatch(r"4[09]\d{3}", g)), None)
    if pressure:
        result["sea_level_pressure_hpa"] = int(pressure[1:]) / 10 + (1000 if pressure[1] == "0" else 0)
    vis = visibility(groups[3])
    if vis is not None:
        result["visibility_m"] = vis
    wind = groups[4]
    if re.fullmatch(r"[0-9/]{5}", wind):
        dd = int(wind[1:3]) if wind[1:3].isdigit() else None
        ff = int(wind[3:5]) if wind[3:5].isdigit() else None
        if dd is not None and (1 <= dd <= 36 or (dd == 0 and ff == 0)):
            result["wind_direction_deg"] = dd * 10
        if ff == 99:
            ext = next((g for g in section if re.fullmatch(r"00\d{3}", g)), None)
            ff = int(ext[2:]) if ext else None
        unit = groups[1][-1]
        if ff is not None and unit in "0134":
            result["wind_speed_m_s"] = ff if unit in "01" else round(ff * 0.514444, 3)
    return stamp, result


def read_ogimet(interval, cache):
    start, end = interval
    address = f"{OGIMET}?begin={start}&end={end}&block=35188"
    raw, meta = fetch(address, cache, f"ogimet{start}-{end}.csv")
    reports = {}
    for row in csv.reader(io.StringIO(raw.decode())):
        if not row:
            continue
        stamp, measures = synop_measurements(row)
        if stamp in reports and reports[stamp] != measures:
            raise ValueError("Conflicting archived telegrams at " + utc(stamp))
        reports[stamp] = measures
    if not reports:
        raise ValueError("Empty OGIMET station interval " + start)
    meta["distinct_timestamps"] = len(reports)
    return reports, meta


def compare_formats(archive, ogimet):
    start = datetime.strptime(OG_CHECK[0], "%Y%m%d%H%M").replace(tzinfo=UTC)
    end = datetime.strptime(OG_CHECK[1], "%Y%m%d%H%M").replace(tzinfo=UTC)
    archive = {t: values for t, values in archive.items() if start <= t <= end}
    overlap = sorted(archive.keys() & ogimet.keys())
    comparison = {}
    for field in FIELDS:
        values = [(archive[t].get(field), ogimet[t].get(field)) for t in overlap]
        both = [(a, b) for a, b in values if a is not None and b is not None]
        comparison[field] = {"both_present": len(both),
                             "exact_matches": sum(a == b for a, b in both),
                             "max_absolute_difference": max((abs(a-b) for a,b in both), default=None),
                             "noaa_only": sum(a is not None and b is None for a,b in values),
                             "ogimet_only": sum(a is None and b is not None for a,b in values)}
    cadence = {}
    for source, reports in [(SOURCE_ISD, archive), (SOURCE_OG, ogimet)]:
        times = sorted(reports)
        intervals = [int((b-a).total_seconds()/3600) for a,b in zip(times, times[1:])]
        cadence[source] = {"counts_by_utc_hour": dict(sorted(Counter(t.hour for t in times).items())),
                           "consecutive_report_intervals_hours": dict(sorted(Counter(intervals).items())),
                           "all_reports_with_field": dict(Counter(k for values in reports.values() for k in values))}
    return {"interval_utc": list(OG_CHECK), "noaa_reports": len(archive), "ogimet_reports": len(ogimet),
            "matched_report_times": len(overlap), "noaa_only_report_times": len(archive) - len(overlap),
            "ogimet_only_report_times": len(ogimet) - len(overlap), "archive_cadence": cadence,
            "ogimet_only_direction_on_joint_calm_reports": sum(
                "wind_direction_deg" not in archive[t] and ogimet[t].get("wind_direction_deg") == 0 and
                ogimet[t].get("wind_speed_m_s") == 0 for t in overlap),
            "measurements": comparison}


def main(cache):
    windows = {y: local_window(y) for y in range(2018, 2026)}
    metadata = station_metadata(cache)
    sources, reports = [], {}
    for year in range(2018, 2026):
        data, info = fetch(f"{ISD}/{year}/{FILE_STATION}.csv", cache, f"isd{year}.csv")
        for row in csv.DictReader(io.StringIO(data.decode())):
            if row["STATION"] != FILE_STATION:
                raise ValueError("Unexpected NOAA station file")
            if row["REPORT_TYPE"].strip() != "FM-12" or not SYNOP.match(row["REM"]):
                continue
            stamp = datetime.fromisoformat(row["DATE"]).replace(tzinfo=UTC)
            if not any(begin - DAY <= stamp < end for y, (begin,end) in windows.items() if y < 2025):
                continue
            measures = isd_measurements(row)
            if stamp in reports and reports[stamp][1] != measures:
                raise ValueError("Conflicting city FM-12 at " + utc(stamp))
            reports[stamp] = SOURCE_ISD, measures
        sources.append(info)
    check, info = read_ogimet(OG_CHECK, cache)
    check_info = compare_formats({t: values for t, (_, values) in reports.items()}, check)
    check_info["source"] = info
    begin, end = windows[2025]
    for interval in OG_RUN:
        batch, info = read_ogimet(interval, cache)
        sources.append(info)
        for stamp, measures in batch.items():
            if begin - DAY <= stamp < end:
                if stamp in reports and reports[stamp][1] != measures:
                    raise ValueError("Conflicting city SYNOP at " + utc(stamp))
                reports[stamp] = SOURCE_OG, measures
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(["report_time_utc", *FIELDS, "source"])
    for stamp, (source, values) in sorted(reports.items()):
        out.writerow([utc(stamp), *(values.get(name) for name in FIELDS), source])
    counts = []
    for y, (start, end) in windows.items():
        selected = {t: v for t, v in reports.items() if start-DAY <= t < end}
        if not selected:
            raise ValueError(f"No city reports for winter {y}")
        core = [t for t in selected if t >= start]
        counts.append({"winter_start_year": y, "start_including_buffer_utc": utc(start-DAY),
                       "winter_start_utc": utc(start), "end_exclusive_utc": utc(end),
                       "reports":len(selected), "winter_reports":len(core),
                       "rows_with_field":dict(Counter(k for _, values in selected.values() for k in values)),
                       "sources":dict(Counter(src for src, _ in selected.values()))})
    zipped = gzip.compress(buf.getvalue().encode(), mtime=0)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA/"city_reports.csv.gz").write_bytes(zipped)
    manifest = {
        "station_registry_crosscheck": metadata, "report_count": len(reports), "winters": counts,
        "source_files": sources, "cross_archive_development_check": check_info,
        "source_selection": "Seven winters use NOAA ISD FM-12 with original REM starting SYN + 3 digit length + 35188. File 35188099999 also contains airport reports, which are excluded. Winter 2025/26 uses OGIMET archives of original AAXX telegrams with WMO 35188 repeated in CSV metadata and the telegram. Crosscheck compares the same station and observation time for two development weeks.",
        "observations": "Each archive timestamp is an observation time. Actual publication and ingestion times are unknown. Wind and visibility are attached to the original report time. Input coverage does not imply availability at live prediction time.",
        "noaa_quality": "Only non-sentinel numerical values with ISD quality flag 1 or 5.",
        "ogimet_quality": "Decode section 1 of WMO FM-12 AAXX. Require consistent station and day/hour. Retain well-formed numeric values by group and unit. Open-ended visibility codes (00, 89, 90, 99), invalid and missing groups stay blank. Raw telegrams do not carry NOAA field-level QC flags.",
        "public_documentation": ["https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf",
                                 "https://www.ogimet.com/getsynop_help.phtml.en",
                                 "https://www.ogimet.com/license.phtml",
                                 "https://mgm.gov.tr/FILES/resmi-istatistikler/WMO_NO_306.pdf"],
        "sha256_city_reports_csv_gz": hashlib.sha256(zipped).hexdigest(),
    }
    (DATA/"city_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Saved {len(reports)} station 35188 observations and cross-archive validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Optional cache of raw source responses")
    main(parser.parse_args().cache)
