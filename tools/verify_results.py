"""Re-score the published winter holdout. Uses the standard library and never loads a model."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from datetime import UTC, datetime, timedelta
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from zoneinfo import ZoneInfo


PROJECT = Path(__file__).resolve().parents[1] / "astana_winter"
LOCAL = ZoneInfo("Asia/Almaty")
HALF_HOUR = timedelta(minutes=30)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def binary(value, field):
    require(value in ("0", "1"), f"Expected 0 or 1 for {field}, got {value!r}")
    return int(value)


def metrics(scores, threshold, weeks):
    positives = sum(label for _, label in scores)
    hits = sum(label == 1 and score >= threshold for score, label in scores)
    false_alerts = sum(label == 0 and score >= threshold for score, label in scores)

    # Equal scores enter the precision-recall curve together.
    seen = recovered = 0
    weighted_precision = 0.0
    for _, tied in groupby(sorted(scores, key=itemgetter(0), reverse=True), key=itemgetter(0)):
        labels = [label for _, label in tied]
        new_positives = sum(labels)
        recovered += new_positives
        seen += len(labels)
        weighted_precision += new_positives * recovered / seen

    return {
        "threshold": threshold,
        "eligible": len(scores),
        "positive": positives,
        "hits": hits,
        "misses": positives - hits,
        "false_alerts": false_alerts,
        "correct_dry": len(scores) - positives - false_alerts,
        "recall": hits / positives if positives else None,
        "precision": hits / (hits + false_alerts) if hits + false_alerts else None,
        "false_alerts_per_week": false_alerts / weeks,
        "calendar_weeks": weeks,
        "average_precision": weighted_precision / positives if positives else None,
        "brier": math.fsum((score - label) ** 2 for score, label in scores) / len(scores),
    }


def offset_timestamp(value):
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use an ISO date and time including the UTC offset.") from error
    if stamp.utcoffset() is None:
        raise argparse.ArgumentTypeError("Include the UTC offset, for example +05:00.")
    return stamp


def show_case(row, thresholds):
    issue = datetime.fromisoformat(row["issue_time_local"])
    print(f"\nArchived UACC issue: {issue.isoformat()}")
    for name in thresholds:
        score = float(row[f"probability_{name}"])
        decision = "alert" if binary(row[f"alert_{name}"], "alert") else "no alert"
        threshold = thresholds[name]
        rule = f"cutoff {threshold:.2%}" if threshold <= 1 else "alerts disabled"
        print(f"  {name}: {score:.2%} ({rule}) -> {decision}")
    target = (issue.astimezone(UTC) + HALF_HOUR).astimezone(LOCAL)
    label = "snowfall onset" if binary(row["snow_onset"], "snow_onset") else "no snowfall onset"
    print(f"  Observed endpoint: {target.isoformat()} | {label}")


def verify(case_time=None):
    freeze_file = PROJECT / "artifacts/freeze.json"
    protocol_file = PROJECT / "protocol/frozen_design.json"
    freeze = json.loads(freeze_file.read_text())
    design = json.loads(protocol_file.read_text())
    report = json.loads((PROJECT / "results/test.json").read_text())
    require(hashlib.sha256(freeze_file.read_bytes()).hexdigest() == report["freeze_file_sha256"],
            "Holdout report references a different freeze manifest")
    require(hashlib.sha256(protocol_file.read_bytes()).hexdigest() == freeze["protocol_sha256"],
            "Protocol and freeze manifest disagree")
    require(report["role"] == "test" and report["selected_model"] == freeze["selected_model"],
            "Split or selected model differs from the freeze")
    thresholds = {key: model["threshold"] for key, model in freeze["models"].items()}
    require(thresholds.keys() == report["models"].keys(), "Candidate list differs from the freeze")
    years = design["holdout_winter_start_years"]
    windows = {f"{year}-{(year + 1) % 100:02}":
               (datetime(year, 11, 1, tzinfo=LOCAL), datetime(year + 1, 4, 1, tzinfo=LOCAL))
               for year in years}
    duration = sum((end.astimezone(UTC) - start.astimezone(UTC) for start, end in windows.values()),
                   timedelta())
    weeks = duration / timedelta(weeks=1)
    coverage = report["coverage"]
    require(duration / HALF_HOUR == coverage["calendar_slots"], "Holdout calendar slot count differs")
    predictions_file = PROJECT / "results/test_predictions.csv.gz"
    require(report["predictions_file"] == predictions_file.name, "Unexpected holdout prediction filename")
    scores = {name: [] for name in thresholds}
    previous_time = None
    selected_case = None
    row_count = positive_count = 0
    with gzip.open(predictions_file, "rt", encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            issue = datetime.fromisoformat(row["issue_time_utc"])
            require(issue.utcoffset() == timedelta() and issue.minute in (0, 30)
                    and issue.second == 0 and issue.microsecond == 0, f"Issue off UTC grid: {issue}")
            require(previous_time is None or issue > previous_time, f"Duplicate or unordered issue: {issue}")
            previous_time = issue
            if case_time == issue:
                selected_case = row
            local = issue.astimezone(LOCAL)
            require(local.isoformat() == row["issue_time_local"], f"Local clock mismatch: {issue}")
            start, end = windows[row["winter"]]
            require(start <= local and issue + HALF_HOUR < end, f"Outside holdout: {issue}")
            label = binary(row["snow_onset"], "snow_onset")
            row_count += 1
            positive_count += label
            for name, threshold in thresholds.items():
                p = float(row[f"probability_{name}"])
                require(0.0 <= p <= 1.0, f"Invalid probability at {issue} for {name}")
                alert = binary(row[f"alert_{name}"], f"alert_{name}")
                require(alert == int(p >= threshold), f"Frozen alert mismatch at {issue} for {name}")
                scores[name].append((p, label))

    require(row_count > 0 and row_count == coverage["eligible"] and positive_count == coverage["positives"],
            "Eligible row or snowfall onset counts differ")
    print(f"{row_count:,} eligible half-hours | {positive_count} onsets | {weeks:.2f} calendar weeks")
    print(f"{'candidate':<24} {'hits':>5} {'misses':>7} {'false alerts':>13} {'AP':>8} {'Brier':>8}")
    for name, threshold in thresholds.items():
        actual = metrics(scores[name], threshold, weeks)
        published = report["models"][name]
        require(actual.keys() == published.keys(), f"Published metric list differs for {name}")
        for metric, value in actual.items():
            expected = published[metric]
            if value is None or expected is None:
                same = value is expected
            else:
                same = math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12)
            require(same, f"{name}/{metric}: computed {value}, report has {expected}")
        print(f"{name:<24} {actual['hits']:>5} {actual['misses']:>7} {actual['false_alerts']:>13} "
              f"{actual['average_precision']:>8.4f} {actual['brier']:>8.4f}")
    print("All published overall metrics and per-issue alert decisions match.")
    if case_time is not None:
        require(selected_case is not None, "No scored holdout issue at the requested time.")
        show_case(selected_case, thresholds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", type=offset_timestamp,
                        help="Show all frozen models' scores and alert decisions for this issue.")
    args = parser.parse_args()
    try:
        verify(args.issue)
    except (KeyError, OSError, ValueError) as exc:
        sys.exit(f"Verification failed: {exc}")
