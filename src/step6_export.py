"""Step 6: anomaly flags and the only files the pipeline writes.

outputs/  latest forecasts and anomalies (CSV) and the trained model
app/data/ report.js, read by app/index.html
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.config import HORIZON, METER_NAMES
from src.step2_clean import runs
from src.step3_eda import rounded


def find_anomalies(data, bad, windows):
    """Raw readings outside the interval for several hours in a row."""
    found = []
    for w in windows:
        span = slice(w["cutoff"], w["cutoff"] + HORIZON)
        raw = data.y[:, span]
        log_raw = np.log1p(raw)
        side = np.where(log_raw > w["upper"], 1, np.where(log_raw < w["lower"], -1, 0))
        expected = np.expm1(w["forecast"])
        for i in np.flatnonzero((side != 0).sum(axis=1) >= config.ANOMALY_HOURS):
            typical = np.nansum(expected[i])
            for a, b in zip(*runs(side[i])):
                if side[i, a] == 0 or b - a < config.ANOMALY_HOURS:
                    continue
                actual, forecast = float(raw[i, a:b].sum()), float(expected[i, a:b].sum())
                gap = actual - forecast
                if not np.isfinite(gap) or abs(gap) < config.ANOMALY_MIN_GAP * max(forecast, 1):
                    continue
                found.append({
                    "row": int(i), "window": w["start"],
                    "building_id": str(data.meters.building_id[i]),
                    "meter": METER_NAMES[int(data.meters.meter[i])],
                    "start": str(data.hours[w["cutoff"] + a])[:16],
                    "hours": int(b - a),
                    "actual": round(actual, 1), "expected": round(forecast, 1),
                    "direction": "above" if gap > 0 else "below",
                    "likely": "bad data" if bad[i, w["cutoff"] + a:w["cutoff"] + b].mean() > 0.5
                              else "check building",
                    "severity": round(abs(gap) / max(float(typical), 1.0), 4),
                })
    return sorted(found, key=lambda r: -r["severity"])


def pick_anomalies(found, per_kind=15):
    """Show both kinds: possible waste and possible data faults."""
    picked = []
    for kind in ("check building", "bad data"):
        picked += [r for r in found if r["likely"] == kind][:per_kind]
    return picked


def viewer_series(data, window_by_start, start, i):
    w = window_by_start[start]
    span = slice(w["cutoff"], w["cutoff"] + HORIZON)
    return {
        "id": f"{start}|{i}", "window": start,
        "building_id": str(data.meters.building_id[i]),
        "meter": METER_NAMES[int(data.meters.meter[i])],
        "use": str(data.meters.primary_use[i]),
        "actual": rounded(data.y[i, span], 1),
        "forecast": rounded(np.expm1(w["forecast"][i]), 1),
        "lower": rounded(np.expm1(w["lower"][i]), 1),
        "upper": rounded(np.expm1(w["upper"][i]), 1),
    }


def final_prediction(data, window):
    """Latest week summed over meters, per meter type. Only hours with a usable actual
    reading are counted, so actual and forecast cover exactly the same points."""
    ok = np.isfinite(window["actual"])
    actual = np.where(ok, np.expm1(window["actual"]), 0)
    forecast = np.where(ok, np.expm1(window["forecast"]), 0)
    types = data.meters.meter.to_numpy()
    out = []
    for kind in np.unique(types):
        rows = types == kind
        count = ok[rows].sum(axis=0)
        a = np.where(count > 0, actual[rows].sum(axis=0), np.nan)
        f = np.where(count > 0, forecast[rows].sum(axis=0), np.nan)
        total_a, total_f = float(actual[rows].sum()), float(forecast[rows].sum())
        out.append({"meter": METER_NAMES[int(kind)], "actual": rounded(a, 1), "forecast": rounded(f, 1),
                    "total_actual": round(total_a, 1), "total_forecast": round(total_f, 1),
                    "difference": round(total_f / total_a - 1, 4) if total_a else None})
    return {"start": window["start"], "by_type": out}


def export(data, bad, cleaning, eda, result, summary, out_dir, app_dir, per_type=10):
    out_dir, data_dir = Path(out_dir), Path(app_dir) / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    windows = result["windows"]
    by_start = {w["start"]: w for w in windows}
    latest = windows[-1]
    n = len(data.meters)

    span = slice(latest["cutoff"], latest["cutoff"] + HORIZON)
    pd.DataFrame({
        "building_id": np.repeat(data.meters.building_id.to_numpy(), HORIZON),
        "meter": np.repeat(data.meters.meter.map(METER_NAMES).to_numpy(), HORIZON),
        "timestamp": np.tile(data.hours[span], n),
        "forecast": np.expm1(latest["forecast"]).ravel(),
        "lower": np.expm1(latest["lower"]).ravel(),
        "upper": np.expm1(latest["upper"]).ravel(),
        "actual": data.y[:, span].ravel(),
    }).to_csv(out_dir / "forecasts_latest.csv", index=False, float_format="%.2f")

    found = find_anomalies(data, bad, windows)
    pd.DataFrame(found).drop(columns="row", errors="ignore").to_csv(out_dir / "anomalies.csv", index=False)
    result["model"].save_model(str(out_dir / "lightgbm_model.txt"))

    # The website gets the flagged meters plus a random sample of each meter type.
    shown = pick_anomalies(found)
    wanted = [(a["window"], a["row"]) for a in shown]
    rng = np.random.default_rng(config.SEED)
    types = data.meters.meter.to_numpy()
    for kind in np.unique(types):
        rows = np.flatnonzero((types == kind) & np.isfinite(latest["actual"]).any(axis=1))
        for i in rng.choice(rows, min(per_type, len(rows)), replace=False):
            wanted.append((latest["start"], int(i)))
    series = [viewer_series(data, by_start, s, i) for s, i in dict.fromkeys(wanted)]

    report = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "cleaning": cleaning, "eda": eda, "results": summary,
        "anomaly_count": len(found),
        "anomalies": [{**{k: v for k, v in a.items() if k != "row"},
                       "id": f"{a['window']}|{a['row']}"} for a in shown],
        "series": series,
        "final": final_prediction(data, latest),
    }
    path = data_dir / "report.js"
    path.write_text("window.REPORT = " + json.dumps(report, allow_nan=False) + ";\n")
    return path
