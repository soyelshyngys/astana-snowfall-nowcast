"""Paired seven-day-block analysis of previously frozen final forecasts."""
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
REPLICATES = 5000

def paired_analysis(data, slots, method):
    event = data["snow_onset"].to_numpy(dtype=bool)
    airport = data["alert_" + method + "_airport"].to_numpy(dtype=bool)
    city = data["alert_" + method + "_airport_city"].to_numpy(dtype=bool)
    counts = {
        "positive": int(event.sum()),
        "both_caught": int((event & airport & city).sum()),
        "airport_only_caught": int((event & airport & ~city).sum()),
        "city_augmented_only_caught": int((event & ~airport & city).sum()),
        "both_missed": int((event & ~airport & ~city).sum()),
        "change_in_false_alerts": int((city & ~event).sum())-int((airport & ~event).sum()),
    }
    n = slots.max() + 1
    positives = np.bincount(slots[event], minlength=n)
    changes = np.bincount(slots, weights=event * (city.astype(int)-airport.astype(int)), minlength=n)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0,n,size=(REPLICATES,n))
    denom = positives[draws].sum(axis=1)
    delta = changes[draws].sum(axis=1)
    valid = denom>0
    counts['block_count']=int(n)
    counts['bootstrap_replicates_with_positives']=int(valid.sum())
    counts['recall_delta_percentage_points'] = float(100*changes.sum()/positives.sum()) if positives.sum() else None
    counts['descriptive_95pct_range_points'] = np.percentile(100*delta[valid]/denom[valid],[2.5,97.5]).tolist() if valid.any() else None
    return counts

def main():
    data=pd.read_csv(ROOT/'results/test_predictions.csv.gz')
    start=datetime(2025,11,1,tzinfo=ZoneInfo("Asia/Almaty")).astimezone(timezone.utc)
    slots=((pd.to_datetime(data["issue_time_utc"],utc=True)-start).dt.total_seconds()//604800).to_numpy(dtype=int)
    if (slots<0).any() or len(data)!=len(data["issue_time_utc"].unique()):
        raise ValueError("Invalid holdout forecast timeline")
    pairs={m:paired_analysis(data,slots,m) for m in ('logistic','boosting')}
    out=ROOT/'results/paired_city_diagnostics.json'
    out.write_text(json.dumps(pairs,indent=2)+'\n')
    print(out.name)

if __name__=='__main__':
    main()
