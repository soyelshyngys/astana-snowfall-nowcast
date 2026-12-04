"""Download UACC routine and special observations from the Iowa Environmental Mesonet.

Run from anywhere with Python 3.10+ and IANA timezone data. No API key required.
Airport phases use the classifier from the original Astana precipitation project.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from airport_phase import classify

UTC = timezone.utc
ASTANA = ZoneInfo("Asia/Almaty")
DATA = Path(__file__).resolve().parents[1] / "data"
PADDING = timedelta(hours=6)
IEM = "https://mesonet.agron.iastate.edu"
SITE = "UACC"
FIELDS = (
    "station", "observed_at_utc", "observed_at_local", "phase", "is_regular_slot",
    "transported_snow", "weather_codes", "temperature_c", "dewpoint_c", "wind_direction_deg",
    "wind_speed_m_s", "visibility_m", "visibility_is_lower_bound", "qnh_hpa", "raw_metar",
)
WIND = re.compile(r"(?P<dir>\d{3}|VRB)(?P<speed>\d{2,3})(?:G\d{2,3})?(?P<units>MPS|KT|KMH)")
TEMPERATURE = re.compile(r"(?P<t>M?\d{2}|//)/(?P<dew>M?\d{2}|//)?")
TZ_SUFFIX = "+00:00"


def utc_iso(t):
    return t.astimezone(UTC).isoformat().replace(TZ_SUFFIX, "Z")


def windows():
    """Yield five disjoint UTC core months for each local November–March winter."""
    for year in range(2018, 2026):
        for y, m in ((year, 11), (year, 12), (year+1, 1), (year+1, 2), (year+1, 3)):
            start = datetime(y, m, 1, tzinfo=ASTANA).astimezone(UTC)
            after = datetime(y+int(m==12), m % 12+1, 1, tzinfo=ASTANA).astimezone(UTC)
            yield f"{y}-{m:02}", year, start, after


def archive_url(start, end):
    first = start.date()  # UTC export; IEM takes inclusive start and exclusive end calendar dates.
    stop = end.date() + timedelta(days=1)
    params = [
        ("station", SITE), ("data", "metar"), ("data", "wxcodes"),
        ("year1", first.year), ("month1", first.month), ("day1", first.day),
        ("year2", stop.year), ("month2", stop.month), ("day2", stop.day),
        ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("elev", "no"),
        ("missing", "M"), ("trace", "T"), ("direct", "no"),
        ("report_type", 3), ("report_type", 4),
    ]
    return f"{IEM}/cgi-bin/request/asos.py?{urlencode(params)}"


def download(url):
    # IEM throttles bulk historical queries. Honor the advertised backoff.
    for attempt in range(8):
        try:
            with urlopen(url, timeout=90) as response:
                return response.read()
        except HTTPError as error:
            if (error.code != 429 and error.code < 500) or attempt == 7:
                raise
            retry = error.headers.get("Retry-After", "")
            wait = int(retry) if retry.isdigit() else min(32, 2 ** (attempt + 1))
        except (URLError, TimeoutError):
            if attempt == 7:
                raise
            wait = min(32, 2 ** (attempt + 1))
        time.sleep(max(1, wait))
    raise RuntimeError("IEM request incomplete")


def celsius(token):
    if not token or token == "//":
        return None
    return int(token.replace("M", "-"))


def reported_fields(raw):
    """Decode only the observed main body. Restrict visibility to the field after wind."""
    obs = re.split(r"\b(?:RMK|TEMPO|BECMG|NOSIG|PROB\d\d)\b", raw.upper())[0]
    tokens = obs.rstrip("= ").split()
    vals = dict.fromkeys(("temperature_c","dewpoint_c","wind_direction_deg",
                          "wind_speed_m_s","visibility_m","visibility_is_lower_bound","qnh_hpa"))
    for pos, token in enumerate(tokens):
        wind = WIND.fullmatch(token)
        if wind:
            direction = wind["dir"]
            if direction != "VRB" and int(wind["speed"]) != 0:
                vals["wind_direction_deg"] = int(direction)
            factor = {"MPS":1.0, "KT":1852/3600, "KMH":1/3.6}[wind["units"]]
            vals["wind_speed_m_s"] = round(int(wind["speed"])*factor, 3)
            if pos + 1 < len(tokens):
                vpos = pos+1
                if re.fullmatch(r"\d{3}V\d{3}", tokens[vpos]):
                    vpos += 1
                vis = tokens[vpos] if vpos < len(tokens) else ""
                if vis in ("CAVOK", "9999"):
                    vals.update(visibility_m=10_000, visibility_is_lower_bound=1)
                elif re.fullmatch(r"\d{4}", vis) and vis != "0000":
                    vals.update(visibility_m=int(vis), visibility_is_lower_bound=0)
                # 0000 means <50 m. Preserve in raw text rather than treating it as an exact value.
        temp = TEMPERATURE.fullmatch(token)
        if temp:
            vals.update(temperature_c=celsius(temp["t"]), dewpoint_c=celsius(temp["dew"]))
        if re.fullmatch(r"Q\d{4}", token):
            vals["qnh_hpa"] = int(token[1:])
    return vals


def normalize(rec, stamp):
    raw = rec["metar"].strip()
    dk = re.search(r"\bUACC\s+(\d{6})Z\b", raw.upper())
    if dk and dk[1] != stamp.strftime("%d%H%M"):
        raise ValueError(f"METAR and CSV observation times differ at {stamp}: {raw}")
    phase, transport = classify(raw)
    return {
        "station":SITE, "observed_at_utc":utc_iso(stamp),
        "observed_at_local":stamp.astimezone(ASTANA).isoformat(), "phase":phase,
        "is_regular_slot":int(stamp.minute in (0, 30)), "transported_snow":int(transport),
        "weather_codes":"" if rec["wxcodes"] == "M" else rec["wxcodes"],
        **reported_fields(raw), "raw_metar":raw,
    }


def load_window(window, cache):
    name, winter, start, end = window
    begin = start - PADDING if name.endswith("-11") else start
    # The report at the exact April 1 boundary can verify the final March issue.
    stop = end
    include_boundary = name.endswith("-03")
    url = archive_url(begin, stop)
    cache_name = hashlib.sha256(url.encode()).hexdigest()[:18]
    cache_path = cache / (cache_name + ".csv")
    raw = cache_path.read_bytes() if cache_path.is_file() else download(url)
    csvrows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    if not set(("station","valid","metar","wxcodes")).issubset(csvrows.fieldnames or ()):
        raise ValueError(f"IEM returned an unexpected payload for {name}")
    unique = {}
    duplicate_rows = 0
    source_n = 0
    for rec in csvrows:
        source_n += 1
        if rec["station"] != SITE:
            raise ValueError(f"Unexpected station {rec['station']}")
        stamp = datetime.strptime(rec["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
        if begin <= stamp < stop or (include_boundary and stamp == stop):
            row = normalize(rec, stamp)
            if stamp in unique:
                if unique[stamp] != row:
                    raise ValueError(f"Conflicting airport reports for {stamp}")
                duplicate_rows += 1
            unique[stamp] = row
    if not unique:
        raise ValueError(f"No airport reports found in requested window {name}")
    if not cache_path.is_file():
        write_atomic(cache_path, raw)
    core = [row for t, row in unique.items() if start <= t < end]
    regular = [r for r in core if r["is_regular_slot"]]
    expected = int((end-start).total_seconds() / 1800)
    info = {
        "name":name, "winter_start_year":winter, "core_start_utc_inclusive":utc_iso(start), "core_end_utc_exclusive":utc_iso(end),
        "retained_start_utc_inclusive":utc_iso(begin), "retained_end_utc":utc_iso(stop), "retained_end_inclusive":include_boundary,
        "url":url, "raw_response_sha256":hashlib.sha256(raw).hexdigest(), "source_rows":source_n,
        "identical_duplicate_selected_rows":duplicate_rows, "unique_rows_including_padding":len(unique),
        "core_rows":len(core), "expected_regular_core_slots":expected, "regular_core_reports":len(regular),
        "missing_regular_core_slots":expected-len(regular),
    }
    return unique, info


def write_atomic(path, body):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(body)
    temp.replace(path)


def main(cache, workers):
    unique = {}
    ranges = []
    checked = datetime.now(UTC)
    overlaps = 0
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for records, info in pool.map(lambda w: load_window(w, cache), windows()):
            for t, row in records.items():
                if t in unique:
                    if unique[t] != row:
                        raise ValueError(f"Conflict between downloads for {t}")
                    overlaps += 1
                unique[t] = row
            ranges.append(info)
            print(f"{info['name']}: {info['regular_core_reports']}/{info['expected_regular_core_slots']} regular observation times", flush=True)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(unique[t] for t in sorted(unique))
    content = buf.getvalue().encode()
    DATA.mkdir(parents=True, exist_ok=True)
    compressed = gzip.compress(content, compresslevel=6, mtime=0)
    write_atomic(DATA/"airport_reports.csv.gz", compressed)
    summary = {
        "source":f"{IEM}/request/download.phtml?network=KZ__ASOS", "station":"UACC, Astana International Airport",
        "airport_reference_point_latitude":51+1/60+21/3600, "airport_reference_point_longitude":71+27/60+58/3600,
        "build_time_utc":utc_iso(checked), "airport_reports_csv_sha256":hashlib.sha256(content).hexdigest(),
        "airport_reports_csv_gz_sha256":hashlib.sha256(compressed).hexdigest(),
        "scope":"Local November 1 through April 1 exclusive, across 2018/19 through 2025/26. Each winter includes a six-hour history before the first issue and the exact final verification timestamp.",
        "deduplicated_overlap_across_windows":overlaps, "total_unique_rows_including_padding":len(unique), "windows":ranges,
        "tz_policy":"UTC archive timestamps converted using IANA Asia/Almaty, including Kazakhstan's 2024 offset change.",
        "time_policy":"Observed_at_utc is METAR valid time; actual archive receipt/publication time is unavailable. A nominal issue-time join is retrospective.",
        "slot_policy":"HH:00 and HH:30 are regular time slots. Other valid observations are retained; minute position does not certify routine versus special issuance.",
        "weather_codes":"IEM present-weather field is preserved; M becomes blank. Phase uses the complete raw station report, excluding trend/remarks, nearby or recent events, and standalone blowing/drifting snow. Missing reports never imply dry.",
        "additional_variables":"Temperature and dew point in °C, non-variable non-calm wind direction in degrees, wind speed m/s, reported prevailing visibility in m, QNH in hPa. 9999 or CAVOK is a lower bound of 10000 m. 0000 (<50 m) has no exact numeric value in the table.",
        "attribution":"Iowa Environmental Mesonet of Iowa State University. UACC reports originate with the Kazakhstan aviation meteorological service.",
    }
    write_atomic(DATA/"airport_manifest.json", (json.dumps(summary, indent=2)+"\n").encode())
    print(f"Wrote {len(unique)} unique airport reports from {len(ranges)} windows.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, help="Optional directory of cached IEM requests")
    ap.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    args = ap.parse_args()
    if args.cache:
        main(args.cache, args.workers)
    else:
        with TemporaryDirectory() as temp:
            main(Path(temp), args.workers)
