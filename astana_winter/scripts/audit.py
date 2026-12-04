"""Independent calendar, leakage and scoring checks for the Astana winter experiment.

By default this command reads only training and validation outcomes. The explicit
--include-test switch verifies the final scored holdout after the model is frozen.
"""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LOCAL = ZoneInfo("Asia/Almaty")
UTC = timezone.utc
STEP = timedelta(minutes=30)
PROTOCOL_SHA256 = "6a954e5527acecabe7d8aef979826caf8fb27b03a4d5e1142ad170d93227b63d"
MODELS = ("seasonal", "logistic_airport", "logistic_airport_city", "boosting_airport", "boosting_airport_city")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def stamp(s):
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    require(t.tzinfo is not None, f"Naive timestamp {s}")
    return t.astimezone(UTC)


def year_window(y):
    return tuple(datetime(a,m,1,tzinfo=LOCAL).astimezone(UTC) for a,m in ((y,11),(y+1,4)))


def year_name(y):
    return f"{y}-{(y+1)%100:02d}"


def split_name(y):
    if y < 2023:
        return "train"
    return "validation" if y < 2025 else "test"


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def num_match(a,b):
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-10)


def snapshot_sources(filename, field, max_time):
    times = {}
    for r in read_csv(DATA / filename):
        t = stamp(r[field])
        if t > max_time:
            break  # Sources are date ordered; final-winter fields remain outside the dev audit.
        require(t not in times, f"Duplicate time in {filename}: {t}")
        times[t] = r
    return times


def expected_label(phase, following):
    if phase != "dry" or following not in ("dry","rain","snow"):
        return ""
    return str(int(following == "snow"))


def independent_metrics(prob, truth, alert, slots, weeks):
    require(len(prob)==len(truth)==len(alert) and len(truth)<=slots and weeks>0, "Unexpected paired support")
    truth=np.asarray(truth,int); prob=np.asarray(prob,float); alert=np.asarray(alert,bool)
    require(np.isfinite(prob).all() and np.all((0<=prob)&(prob<=1)), "Probability outside [0,1]")
    tp=int((alert & (truth == 1)).sum()); fp=int((alert & (truth == 0)).sum())
    n=len(truth); P=int(truth.sum())
    rank=np.argsort(-prob,kind="stable")
    ordered=prob[rank]
    groups=np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]),n-1]
    TP=truth[rank].cumsum()[groups]
    AP=float(np.sum(np.diff(np.r_[0,TP])*(TP/(groups+1)))/P) if P else None
    return {"eligible":n,"positive":P,"hits":tp,"misses":P-tp,"false_alerts":fp,"correct_dry":n-P-fp,
            "recall":tp/P if P else None,"precision":tp/(tp+fp) if tp+fp else None,
            "false_alerts_per_week":fp/weeks,"average_precision":AP,"brier":float(np.mean((prob-truth)**2)),"calendar_weeks":weeks}


def best_feasible_point(prob, truth, weeks):
    # Iterate complete tied probability groups; none of a tied group can be
    # moved into an alert while the rest of that group is left out.
    by_prob={}
    for p,y in zip(prob,truth):
        positive,total=by_prob.get(p,(0,0))
        by_prob[p] = (positive+int(y),total+1)
    tp=fp=0; best=(0,0,math.inf)
    for p,(count,total) in sorted(by_prob.items(),reverse=True):
        tp+=count; fp+=total-count
        if fp/weeks>2:
            break
        if (tp,-fp,p)>best:
            best=(tp,-fp,p)
    return best[0],-best[1],best[2]


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric(row, key):
    return float(row[key]) if row.get(key) not in (None, "") else None


def diff(first, second):
    return None if first is None or second is None else round(first-second, 5)


def check_features(row, issue, current, past, station, station_time):
    expected = {}
    for prefix, src, pressure in (("city", station, "sea_level_pressure_hpa"),
                                  ("air", current, "qnh_hpa")):
        for field in ("temperature_c", "dewpoint_c", "wind_speed_m_s", "visibility_m", pressure):
            expected[f"{prefix}_{field}"] = numeric(src, field)
        speed, direction = numeric(src, "wind_speed_m_s"), numeric(src, "wind_direction_deg")
        for compass, trig in (("east", math.sin), ("north", math.cos)):
            component = None
            if speed == 0:
                component = 0
            elif speed is not None and direction is not None:
                component = round(speed * trig(math.radians(direction)), 5)
            expected[f"{prefix}_wind_from_{compass}_m_s"] = component
        expected[f"{prefix}_dewpoint_spread_c"] = diff(numeric(src, "temperature_c"), numeric(src, "dewpoint_c"))
    for field in ("temperature_c", "dewpoint_c"):
        expected[f"city_minus_airport_{field}"] = diff(numeric(station, field), numeric(current, field))
    for idx, minutes in ((0, 30), (1, 60), (5, 180)):
        for field in ("temperature_c", "dewpoint_c", "visibility_m", "qnh_hpa"):
            expected[f"air_change_{field}_{minutes}m"] = diff(numeric(current, field), numeric(past[idx], field))
    expected["air_visibility_is_lower_bound"] = numeric(current, "visibility_is_lower_bound")
    phases = [item.get("phase") for item in past]
    expected["air_snow_reports_past_3h"] = sum(p in ("snow","mixed") for p in phases)
    expected["air_known_reports_past_3h"] = sum(p in ("dry","rain","snow","mixed","other_precip") for p in phases)
    expected["city_age_minutes"] = (issue - station_time).total_seconds()/60 if station_time else None
    local = issue.astimezone(LOCAL)
    days = (local.date()-datetime(2000,1,1).date()).days
    for cycle, value in (("day", days/365.2425), ("hour", (local.hour*60+local.minute)/1440)):
        expected[f"calendar_{cycle}_sin"] = round(math.sin(2*math.pi*value), 8)
        expected[f"calendar_{cycle}_cos"] = round(math.cos(2*math.pi*value), 8)
    keys = {key for key in row if key.startswith(("calendar_", "city_", "air_"))}
    require(keys-{"city_report_time_utc"} == set(expected), "Unexpected or unaudited feature")
    for key, value in expected.items():
        require(num_match(value, numeric(row, key)), f"{issue} feature mismatch: {key}")


def scan_panel(file_name, years, coverage):
    source_cutoff = year_window(years[-1])[1]
    air = snapshot_sources("airport_reports.csv.gz", "observed_at_utc", source_cutoff)
    cities = snapshot_sources("city_reports.csv.gz", "report_time_utc", source_cutoff)
    times = sorted(cities)
    rows = iter(read_csv(DATA / file_name))
    windows, observations, samples, training_by_month = {}, {}, {}, {}
    for year in years:
        start, end = year_window(year)
        winter = year_name(year)
        role = split_name(year)
        counts = Counter()
        issue = start
        while issue < end:
            row = next(rows)
            t = stamp(row["issue_time_utc"])
            local = issue.astimezone(LOCAL)
            require(t == issue and row["issue_time_local"] == local.isoformat(), f"Grid {row['issue_time_utc']}")
            require(row["winter"] == winter and row["split"] == role, f"Partition mismatch {t}")
            curr = air.get(t, {})
            future_phase = air.get(t + STEP, {}).get("phase", "") if t+STEP < end else ""
            phase = curr.get("phase", "")
            y = expected_label(phase, future_phase)
            require(stamp(row["target_time_utc"]) == t+STEP, f"Horizon {t}")
            require((row["airport_phase"], row["target_phase"], row["snow_onset"]) ==
                    (phase, future_phase, y), f"Endpoint or eligibility mismatch {t}")
            if curr:
                require(curr["station"] == "UACC" and "UACC" in curr["raw_metar"].split(), f"Wrong station {t}")
            idx = bisect_right(times, t)
            source_time = times[idx-1] if idx and times[idx-1] >= t-timedelta(hours=3) else None
            stated = stamp(row["city_report_time_utc"]) if row["city_report_time_utc"] else None
            require(stated == source_time, f"City time mismatch {t}")
            past = [air.get(t-k*STEP,{}) for k in range(1,7)]
            check_features(row, t, curr, past, cities.get(source_time, {}), source_time)
            counts["half_hour_slots"] += 1
            counts["airport_reports_present"] += int(bool(phase))
            counts["city_asof_present"] += int(source_time is not None)
            counts["eligible_issues"] += int(y != "")
            counts["snow_onset_issues"] += int(y == "1")
            counts["dry_report_slots"] += int(phase == "dry")
            if y != "":
                if role == "train":
                    c = training_by_month.setdefault(local.month, Counter())
                    c["n"] += 1
                    c["p"] += int(y)
                else:
                    observations[row["issue_time_utc"]] = (int(y),winter,row["issue_time_local"])
                    if counts["eligible_issues"] % 97 == 1:
                        samples[row["issue_time_utc"]] = row
            issue += STEP
        declared = coverage[winter]
        require(stamp(declared["start_utc"])==start and stamp(declared["end_utc_exclusive"])==end,
                f"Coverage calendar {winter}")
        for key in ("half_hour_slots", "airport_reports_present", "city_asof_present", "eligible_issues", "snow_onset_issues"):
            if role != "test" or key not in ("eligible_issues", "snow_onset_issues"):
                require(int(declared[key]) == counts[key], f"Coverage {winter}/{key}")
            else:
                require(declared[key] == "", "Final outcomes disclosed in coverage")
        windows[winter] = counts
    require(next(rows, None) is None, f"Surplus rows in {file_name}")
    return windows, observations, samples, training_by_month


def verify_freeze(freeze, training):
    paths = {"protocol_sha256": ROOT/"protocol/frozen_design.json", "model_sha256": ROOT/"artifacts/models.joblib",
             "model_script_sha256": ROOT/"scripts/model.py", "feature_script_sha256": ROOT/"scripts/features.py",
             "development_file_sha256": DATA/"development.csv.gz", "validation_json_sha256": RESULTS/"validation.json",
             "validation_predictions_sha256": RESULTS/"validation_predictions.csv.gz"}
    for field,path in paths.items():
        require(freeze[field] == digest_file(path), f"Freeze hash {path.name}")
    require(set(freeze["models"]) == set(MODELS), "Wrong candidate set")
    pooled = sum(c["p"] for c in training.values()) / sum(c["n"] for c in training.values())
    freqs = freeze["seasonal_training_frequencies"]
    require(num_match(pooled, freqs["pooled_train_rate"]), "Seasonal pooled prevalence mismatch")
    for month,c in training.items():
        require(num_match((c["p"]+10*pooled)/(c["n"]+10), freqs["monthly_probabilities"][str(month)]),
                "Seasonal train-only frequencies mismatch")


def verify_sources():
    manifests = {n:json.loads((DATA/f"{n}_manifest.json").read_text()) for n in ("airport","city")}
    airport, city = manifests["airport"], manifests["city"]
    for name, expected in (("airport",airport["airport_reports_csv_gz_sha256"]),
                           ("city",city["sha256_city_reports_csv_gz"])):
        require(digest_file(DATA/f"{name}_reports.csv.gz") == expected, f"{name} source fingerprint mismatch")
    require(city["station_registry_crosscheck"]["wigos_id"] == "0-20000-0-35188", "City station mismatch")
    require(len(airport["windows"]) == 40 and len(city["winters"]) == 8, "Incomplete source inventory")
    for year in range(2018,2026):
        first, stop = year_window(year)
        months = [w for w in airport["windows"] if w["winter_start_year"] == year]
        require(len(months)==5, f"Airport source months {year}")
        cursor = first
        for month in months:
            start, end = (stamp(month[k]) for k in ("core_start_utc_inclusive","core_end_utc_exclusive"))
            require(start==cursor and int((end-start)/STEP)==month["expected_regular_core_slots"],
                    f"Airport source interval {month['name']}")
            require(month["regular_core_reports"]+month["missing_regular_core_slots"]==month["expected_regular_core_slots"],
                    f"Airport manifest coverage counts {month['name']}")
            cursor = end
        require(cursor==stop, f"Airport winter end {year}")
        [synop] = [w for w in city["winters"] if w["winter_start_year"]==year]
        require(stamp(synop["winter_start_utc"])==first and stamp(synop["end_exclusive_utc"])==stop, f"City window {year}")
        require(stamp(synop["start_including_buffer_utc"]) <= first-timedelta(hours=3), f"City lag buffer {year}")


def audit_scores(role, freeze, windows, observations, samples):
    import joblib
    from threadpoolctl import threadpool_limits
    report = json.loads((RESULTS / f"{role}.json").read_text())
    rows = list(read_csv(RESULTS / f"{role}_predictions.csv.gz"))
    keys = [r["issue_time_utc"] for r in rows]
    require(keys == list(observations), f"{role}: unequal time support")
    for r in rows:
        require((int(r["snow_onset"]),r["winter"],r["issue_time_local"]) == observations[r["issue_time_utc"]],
                f"Misaligned forecast at {r['issue_time_utc']}")
    label = np.array([observations[k][0] for k in keys], dtype=int)
    scored_windows = [year_name(y) for y in ((2025,) if role=="test" else (2023,2024))]
    slots = sum(windows[w]["half_hour_slots"] for w in scored_windows)
    period_slots = {}
    for year in ((2025,) if role=="test" else (2023,2024)):
        t, end = year_window(year)
        while t < end:
            period = t.astimezone(LOCAL).strftime("%Y-%m") if role=="test" else year_name(year)
            period_slots[period] = period_slots.get(period,0) + 1
            t += STEP
    require(set(report["period_breakdown"]) == set(period_slots), "Scored subperiod mismatch")
    membership = np.array([r["issue_time_local"][:7] if role=="test" else r["winter"] for r in rows])
    weeks = slots / 336
    require(report["coverage"]["calendar_slots"]==slots and report["coverage"]["eligible"]==len(keys),
            f"{role} coverage denominator")
    bundle = joblib.load(ROOT / "artifacts/models.joblib")
    sample_idx = [i for i,k in enumerate(keys) if k in samples]
    checks = {}
    for name in MODELS:
        p = np.array([float(r["probability_" + name]) for r in rows])
        calls = np.array([int(r["alert_" + name]) for r in rows])
        threshold = freeze["models"][name]["threshold"]
        require(np.array_equal(calls,p>=threshold), f"Frozen threshold mismatch {role}/{name}")
        calculated = independent_metrics(p,label,calls,slots,weeks)
        for metric,value in calculated.items():
            require(num_match(report["models"][name][metric],value), f"Scoring mismatch {role}/{name}/{metric}")
        for period,calendar_n in period_slots.items():
            period_card = report["period_breakdown"][period]
            chosen = membership==period
            require(period_card["coverage"]["calendar_slots"]==calendar_n, f"Period duration {period}")
            local_scores = independent_metrics(p[chosen],label[chosen],calls[chosen],calendar_n,calendar_n/336)
            for measure,value in local_scores.items():
                require(num_match(period_card["models"][name][measure],value), f"{name}/{period}/{measure}")
        if role == "validation":
            tp,fp,cut = best_feasible_point(p,label,weeks)
            require((tp,fp) == (calculated["hits"],calculated["false_alerts"]), f"Suboptimal cutoff {name}")
            require((threshold>1 if math.isinf(cut) else threshold==cut), f"Threshold tie-break {name}")
        if name == "seasonal":
            lookup = freeze["seasonal_training_frequencies"]["monthly_probabilities"]
            repeated = [lookup[str(stamp(keys[i]).astimezone(LOCAL).month)] for i in sample_idx]
        else:
            columns = freeze["models"][name]["features"]
            allowed = [key for key in samples[keys[sample_idx[0]]] if key.startswith(("air_","calendar_")) or
                       (name.endswith("_city") and key.startswith("city_") and key!="city_report_time_utc")]
            require(len(columns)==len(set(columns)) and set(columns)==set(allowed) and columns==bundle["features"][name],
                    f"Feature allowlist mismatch {name}")
            inputs = np.array([[numeric(samples[keys[i]],key) for key in columns] for i in sample_idx],float)
            with threadpool_limits(1):
                repeated = bundle["estimators"][name].predict_proba(inputs)[:,1]
        require(np.allclose(p[sample_idx], repeated, rtol=1e-10, atol=1e-12), f"Serialized forecast replay {name}")
        checks[name] = calculated
    if role=="validation":
        order = ("seasonal","logistic_airport","boosting_airport","logistic_airport_city","boosting_airport_city")
        require(tuple(freeze["complexity_tiebreak_order"]) == order, "Tie-break order changed")
        champion = min(order, key=lambda name: (-checks[name]["hits"],checks[name]["false_alerts"],order.index(name)))
        require(champion == freeze["selected_model"], "Wrong frozen candidate")
    else:
        require(digest_file(ROOT/"artifacts/freeze.json") == report["freeze_file_sha256"], "Holdout scored against different freeze")
        require(digest_file(DATA/"holdout.csv.gz") == report["holdout_file_sha256"], "Holdout version changed")
    require(report["selected_model"]==freeze["selected_model"]==bundle["selected_model"], "Model identity changed")
    return {"eligible":len(keys), "calendar_weeks":weeks, "sample_forecasts_replayed_per_model":len(sample_idx),
            "verified_scorecards":len(MODELS), "selected_model":freeze["selected_model"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-test", action="store_true", help="Verify a released and scored final winter")
    parser.add_argument("--data-only", action="store_true", help="Check development inputs before estimation")
    args = parser.parse_args()
    require(not (args.include_test and args.data_only), "A final audit requires a frozen study and completed test scorecard")
    require(digest_file(ROOT/"protocol/frozen_design.json") == PROTOCOL_SHA256, "Preregistered file changed")
    verify_sources()
    coverage = {r["winter"]:r for r in read_csv(DATA/"coverage.csv")}
    dev, known, samples, training = scan_panel("development.csv.gz",list(range(2018,2025)),coverage)
    summary = {"protocol_sha256":PROTOCOL_SHA256, "development_slots_checked":sum(c["half_hour_slots"] for c in dev.values())}
    if not args.data_only:
        freeze = json.loads((ROOT/"artifacts/freeze.json").read_text())
        verify_freeze(freeze,training)
        summary["validation"] = audit_scores("validation",freeze,dev,known,samples)
        if args.include_test:
            require((RESULTS/"test.json").is_file(), "Holdout scoring must already be complete")
            final,known,samples,_ = scan_panel("holdout.csv.gz",[2025],coverage)
            summary["test_slots_checked"] = sum(c["half_hour_slots"] for c in final.values())
            summary["test"] = audit_scores("test",freeze,final,known,samples)
        out = RESULTS/("audit.json" if args.include_test else "audit_validation.json")
        out.write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
