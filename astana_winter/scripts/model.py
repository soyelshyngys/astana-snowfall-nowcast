"""Fit and select on development winters, then independently score frozen forecasts.

From the package directory:
    python scripts/model.py fit
    python scripts/model.py test

A prospective client can call load_frozen() and predict_frame() on a prepared
feature frame. Weather-specific features are built by scripts/features.py.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import time
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"
DESIGN = ROOT / "protocol/frozen_design.json"
DESIGN_SHA = "6a954e5527acecabe7d8aef979826caf8fb27b03a4d5e1142ad170d93227b63d"
FALSE_ALERT_BUDGET = 2.0
SLOTS_PER_WEEK = 7 * 24 * 2
NO_ALERT_THRESHOLD = 1.0000000000000002
# Secondary tie-breaker after validation hits and false alerts: first fewer
# data sources (airport alone precedes airport + city), then simpler method.
METHODS = ("seasonal", "logistic_airport", "boosting_airport",
           "logistic_airport_city", "boosting_airport_city")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_design():
    if sha256(DESIGN) != DESIGN_SHA:
        raise ValueError("Protocol hash differs from the frozen study design.")
    return json.loads(DESIGN.read_text())


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as temp:
        json.dump(value, temp, indent=2, allow_nan=False)
        temp.write("\n")
    Path(temp.name).replace(path)


def check_calendar(frame, splits, design):
    """A week of exposure must reflect elapsed clock time, including missing reports."""
    local = ZoneInfo("Asia/Almaty")
    expected = {}
    for split in splits:
        key = "holdout" if split == "test" else split
        for start in design[key + "_winter_start_years"]:
            expected[f"{start}-{(start+1)%100:02d}"] = (start, split)
    if set(frame["winter"]) != set(expected) or set(frame["split"]) != set(splits):
        raise ValueError("Input winter or role does not match the fixed partition.")
    for winter, panel in frame.groupby("winter", sort=True):
        start, split = expected[winter]
        if not panel["split"].eq(split).all():
            raise ValueError(f"Rows in {winter} span multiple roles.")
        first = datetime(start, 11, 1, tzinfo=local).astimezone(timezone.utc)
        stop = datetime(start + 1, 4, 1, tzinfo=local).astimezone(timezone.utc)
        issue_grid = pd.date_range(first, stop, freq="30min", inclusive="left")
        actual = pd.DatetimeIndex(pd.to_datetime(panel["issue_time_utc"], utc=True))
        if not actual.equals(issue_grid):
            raise ValueError(f"Calendar contains a gap, duplicate or out-of-order row in {winter}.")


def load_panel(path, splits, design):
    frame = pd.read_csv(path, compression="gzip", dtype={"winter": str}, low_memory=False)
    check_calendar(frame, splits, design)
    eligible = frame["snow_onset"].notna()
    if not frame.loc[eligible, "snow_onset"].isin((0, 1)).all():
        raise ValueError("Expected binary snow-onset labels or blank.")
    if not frame.loc[eligible, "airport_phase"].eq("dry").all():
        raise ValueError("A non-dry issue is labeled for onset evaluation.")
    return frame


def cohort(frame):
    eligible = frame["snow_onset"].notna()
    slots = len(frame)
    n = int(eligible.sum())
    known_dry = int(frame["airport_phase"].eq("dry").sum())
    return {"calendar_slots": slots, "calendar_weeks": slots / SLOTS_PER_WEEK,
            "dry_report_slots": known_dry, "eligible": n,
            "dry_slots_without_verifiable_target": known_dry - n,
            "positives": int(frame.loc[eligible, "snow_onset"].sum())}


def seasonal_fit(train):
    base = float(train["snow_onset"].mean())
    month = train["issue_time_local"].str.slice(5, 7).astype(int)
    monthly = {}
    for m in (11,12,1,2,3):
        labels = train.loc[month.eq(m), "snow_onset"]
        monthly[m] = float((labels.sum() + 10 * base) / (len(labels) + 10))
    return {"pooled_train_rate": base, "monthly_probabilities": monthly}


def estimator(is_logistic):
    median = SimpleImputer(strategy="median", keep_empty_features=True)
    value_steps = [("median", median)]
    if is_logistic:
        value_steps.append(("scale", StandardScaler()))
    inputs = FeatureUnion([("values", Pipeline(value_steps)),
                           ("missing_flags", MissingIndicator(features="all", sparse=False))])
    if is_logistic:
        classifier = LogisticRegression(C=1, solver="lbfgs", max_iter=2000, random_state=42)
    else:
        classifier = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                        min_samples_leaf=50, learning_rate=0.05, l2_regularization=1.0,
                        early_stopping=False, random_state=42)
    return Pipeline([("inputs", inputs), ("classifier", classifier)])


def numeric(frame, columns):
    data = frame.loc[:, columns].to_numpy(dtype=np.float64)
    if np.isinf(data).any():
        raise ValueError("Unexpected infinity in a forecast feature.")
    return data


def fit_models(train):
    from features import AIRPORT_FEATURES, CITY_FEATURES
    airport, city = list(AIRPORT_FEATURES), list(CITY_FEATURES)
    if len(set(airport + city)) != len(airport) + len(city):
        raise ValueError("Feature lists overlap or contain duplicates.")
    if any(not s.startswith(("air_", "calendar_", "city_")) for s in airport + city):
        raise ValueError("Only explicitly allowed time/airport/city inputs may enter the model.")
    columns = {name: airport + (city if name.endswith("_city") else []) for name in METHODS if name != "seasonal"}
    bundle = {"features": columns, "seasonal": seasonal_fit(train), "estimators": {}}
    labels = train["snow_onset"].to_numpy(dtype=int)
    if len(set(labels)) != 2:
        raise ValueError("Training requires both endpoint classes.")
    for name, inputs in columns.items():
        model = estimator(name.startswith("logistic"))
        model.fit(numeric(train, inputs), labels)
        bundle["estimators"][name] = model
    return bundle


def predict_frame(frame, bundle, method):
    """Score constructed features; the callable never reads future label columns."""
    if method == "seasonal":
        month = frame["issue_time_local"].str.slice(5, 7).astype(int)
        freq = bundle["seasonal"]["monthly_probabilities"]
        if not month.isin(freq).all():
            raise ValueError("Issue month falls outside the seasonal model's Nov–Mar scope.")
        return month.map(freq).to_numpy(float)
    model = bundle["estimators"][method]
    return model.predict_proba(numeric(frame, bundle["features"][method]))[:, 1]


def select_threshold(y, scores, weeks):
    """Use indivisible groups of equal score. Pick most hits, then fewest false calls."""
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Forecast probabilities outside [0, 1].")
    order = np.argsort(-scores, kind="stable")
    sorted_p, labels = scores[order], y[order]
    ends = np.flatnonzero(np.r_[sorted_p[1:] != sorted_p[:-1], True])
    hits = np.cumsum(labels)[ends]
    alarms = (ends + 1) - hits
    feasible = np.flatnonzero(alarms <= FALSE_ALERT_BUDGET * weeks)
    if not len(feasible) or int(hits[feasible].max()) == 0:
        return NO_ALERT_THRESHOLD
    k = min(feasible, key=lambda i: (-int(hits[i]), int(alarms[i]), -sorted_p[ends[i]]))
    return float(sorted_p[ends[k]])


def metrics(y, p, threshold, weeks):
    y = np.asarray(y, dtype=bool)
    calls = p >= threshold
    hits = int(np.sum(y & calls)); alarms = int(np.sum(~y & calls))
    misses = int(y.sum()) - hits; dry = int((~y).sum()) - alarms
    return {"threshold": threshold, "eligible": len(y), "positive": hits + misses,
            "hits": hits, "misses": misses, "false_alerts": alarms, "correct_dry": dry,
            "recall": hits/(hits+misses) if hits+misses else None,
            "precision": hits/(hits+alarms) if hits+alarms else None,
            "false_alerts_per_week": alarms/weeks, "calendar_weeks": weeks,
            "average_precision": float(average_precision_score(y, p)) if y.any() else None,
            "brier": float(brier_score_loss(y, p)) if len(y) else None}


def score_panel(frame, bundle, thresholds=None):
    info = cohort(frame)
    valid = frame["snow_onset"].notna()
    scored = frame.loc[valid]
    y = scored["snow_onset"].to_numpy(int)
    if len(scored) == 0:
        raise ValueError("No evaluable dry issue times.")
    probabilities = {m: predict_frame(scored, bundle, m) for m in METHODS}
    if thresholds is None:
        thresholds = {m: select_threshold(y, p, info["calendar_weeks"]) for m, p in probabilities.items()}
    return info, scored, probabilities, thresholds


def write_scores(role, frame, info, scored, probabilities, thresholds, selected):
    y = scored["snow_onset"].to_numpy(dtype=int)
    out = scored.loc[:, ["issue_time_utc", "issue_time_local", "winter", "snow_onset"]].copy()
    out["snow_onset"] = y
    summary = {}
    for method in METHODS:
        p = probabilities[method]
        out["probability_" + method] = p
        out["alert_" + method] = (p >= thresholds[method]).astype(int)
        summary[method] = metrics(y, p, thresholds[method], info["calendar_weeks"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    pred = RESULTS / f"{role}_predictions.csv.gz"
    out.to_csv(pred, index=False, compression={"method":"gzip", "mtime":0})
    breakdown = {}
    group = (frame["winter"] if role == "validation" else frame["issue_time_local"].str.slice(0,7))
    for label in sorted(group.unique()):
        all_mask = group.eq(label)
        sub = all_mask.loc[scored.index].to_numpy(dtype=bool)
        ci = cohort(frame.loc[all_mask])
        breakdown[label] = {"coverage": ci, "models": {
            m: metrics(y[sub], probabilities[m][sub], thresholds[m], ci["calendar_weeks"]) for m in METHODS}}
    report = {"role": role, "coverage": info, "selected_model": selected, "models": summary,
              "period_breakdown": breakdown, "predictions_file": pred.name,
              "threshold_source": "Pooled 2023–24 and 2024–25 validation; thresholds unchanged for holdout.",
              "probability_score": "Average precision (stepwise precision-recall weighting, not trapezoidal PR area); Brier = mean squared probability error.",
              "event_unit": "One eligible dry-to-next-regular-report transition; one storm may contain multiple transitions."}
    save_json(RESULTS / f"{role}.json", report)
    return report


def fit():
    design = check_design()
    start = time.monotonic()
    src = DATA / "development.csv.gz"
    development = load_panel(src, ("train", "validation"), design)
    train = development.loc[development["split"].eq("train")]
    validation = development.loc[development["split"].eq("validation")]
    valid_train = train.loc[train["snow_onset"].notna()]
    bundle = fit_models(valid_train)
    info, scored, probabilities, thresholds = score_panel(validation, bundle)
    labels = scored["snow_onset"].to_numpy(int)
    scorecards = {m: metrics(labels, probabilities[m], thresholds[m], info["calendar_weeks"]) for m in METHODS}
    selected = min(METHODS, key=lambda m: (-scorecards[m]["hits"], scorecards[m]["false_alerts"], METHODS.index(m)))
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    bundle["thresholds"] = thresholds
    bundle["selected_model"] = selected
    file = ARTIFACTS / "models.joblib"
    tmp = ARTIFACTS / "models.tmp"
    joblib.dump(bundle, tmp, compress=3); tmp.replace(file)
    validation_report = write_scores("validation", validation, info, scored, probabilities, thresholds, selected)
    freeze = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": DESIGN_SHA,
              "model_file": file.name, "model_sha256": sha256(file),
              "model_script_sha256": sha256(Path(__file__).resolve()),
              "feature_script_sha256": sha256(ROOT / "scripts/features.py"),
              "development_file_sha256": sha256(src),
              "validation_json_sha256": sha256(RESULTS / "validation.json"),
              "validation_predictions_sha256": sha256(RESULTS / validation_report["predictions_file"]),
              "train_coverage": cohort(train),
              "validation_coverage": info, "selected_model": selected,
              "models": {m: {"threshold": thresholds[m], "features": bundle["features"].get(m, ["local_month"])} for m in METHODS},
              "seasonal_training_frequencies": bundle["seasonal"], "complexity_tiebreak_order": list(METHODS),
              "sklearn_version": sklearn.__version__, "numpy_version": np.__version__, "pandas_version": pd.__version__,
              "fit_and_validate_seconds": round(time.monotonic() - start, 3)}
    save_json(ARTIFACTS / "freeze.json", freeze)
    print(f"FROZEN {file.name} sha256={freeze['model_sha256']} selected={selected}")
    print(json.dumps({m: [s["hits"], s["false_alerts"], s["average_precision"]] for m,s in scorecards.items()}))


def load_frozen():
    check_design()
    freeze = json.loads((ARTIFACTS / "freeze.json").read_text())
    for path, key in ((ARTIFACTS / freeze["model_file"],"model_sha256"),
                      (DESIGN,"protocol_sha256"),
                      (ROOT / "scripts/features.py","feature_script_sha256"),
                      (Path(__file__).resolve(),"model_script_sha256"),
                      (RESULTS / "validation.json","validation_json_sha256"),
                      (RESULTS / "validation_predictions.csv.gz","validation_predictions_sha256")):
        if sha256(path) != freeze[key]:
            raise ValueError(f"Frozen fingerprint mismatch for {path.name}.")
    bundle = joblib.load(ARTIFACTS / freeze["model_file"])
    if bundle["selected_model"] != freeze["selected_model"] or bundle["thresholds"] != {m:v["threshold"] for m,v in freeze["models"].items()}:
        raise ValueError("Serialized operating policy disagrees with frozen record.")
    return bundle


def test():
    design = check_design()
    bundle = load_frozen()
    src = DATA / "holdout.csv.gz"
    frame = load_panel(src, ("test",), design)
    info, scored, predictions, thresholds = score_panel(frame, bundle, bundle["thresholds"])
    result = write_scores("test", frame, info, scored, predictions, thresholds, bundle["selected_model"])
    result["holdout_file_sha256"] = sha256(src)
    result["freeze_file_sha256"] = sha256(ARTIFACTS / "freeze.json")
    save_json(RESULTS / "test.json", result)
    print(json.dumps({m: [s["hits"], s["positive"], s["false_alerts"], s["average_precision"]] for m,s in result["models"].items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit","test"))
    args = parser.parse_args()
    with threadpool_limits(1):
        (fit if args.mode=="fit" else test)()
