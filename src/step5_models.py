"""Step 5: two baselines, one global LightGBM, walk-forward backtest, intervals.

All predictions are on the log1p scale.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config
from src.config import HORIZON, METER_NAMES
from src.step4_features import CATEGORICAL, FEATURES

MODELS = ["seasonal_naive", "temperature_regression", "lightgbm"]


def meter_means(log_y, cutoff):
    """Each meter's average before the cutoff, the fallback when nothing else exists."""
    past = log_y[:, :cutoff]
    ok = np.isfinite(past)
    count = ok.sum(axis=1)
    return np.divide(np.where(ok, past, 0).sum(axis=1), count,
                     out=np.full(len(past), np.nan), where=count > 0)


def seasonal_naive(store, rows, cols, fallback):
    """Same hour last week, or the week before if that reading is missing."""
    pred = store.past(store.log_y, rows, cols, HORIZON)
    older = store.past(store.log_y, rows, cols, 2 * HORIZON)
    pred = np.where(np.isfinite(pred), pred, older)
    return np.where(np.isfinite(pred), pred, fallback[rows])


def temperature_regression(store, rows, cols, cutoff, fallback):
    """One straight line per meter: load = a + b * temperature."""
    temp = store.weather["air_temperature"]
    a, b = fallback.copy(), np.zeros(len(fallback))
    for i in range(len(fallback)):
        x, y = temp[store.site[i], :cutoff], store.log_y[i, :cutoff]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() > 48 and np.ptp(x[ok]) > 1:
            b[i], a[i] = np.polyfit(x[ok].astype(float), y[ok].astype(float), 1)
    t = temp[store.site[rows], cols]
    return np.where(np.isfinite(t), a[rows] + b[rows] * t, fallback[rows])


def sample_rows(store, start, stop, n, rng):
    """Random (meter, hour) pairs with a usable reading, start <= hour < stop."""
    block = np.isfinite(store.log_y[:, start:stop])
    flat = np.flatnonzero(block)
    if flat.size > n:
        flat = rng.choice(flat, n, replace=False)
    rows, cols = np.unravel_index(flat, block.shape)
    return rows, cols + start


def train_lightgbm(store, cutoff, train_rows):
    """Early stopping uses the last week before the cutoff, never the test week."""
    rng = np.random.default_rng(config.SEED)
    valid_start = cutoff - HORIZON
    datasets = []
    for start, stop, n in ((2 * HORIZON, valid_start, train_rows),
                           (valid_start, cutoff, train_rows // 8)):
        rows, cols = sample_rows(store, start, stop, n, rng)
        datasets.append(lgb.Dataset(store.build(rows, cols), label=store.log_y[rows, cols],
                                    feature_name=FEATURES, categorical_feature=CATEGORICAL,
                                    reference=datasets[0] if datasets else None))
    return lgb.train(config.LGB_PARAMS, datasets[0], num_boost_round=config.MAX_ROUNDS,
                     valid_sets=[datasets[1]],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def window_index(hours, date, n_meters):
    cutoff = int(hours.searchsorted(pd.Timestamp(date)))
    if cutoff + HORIZON > len(hours):
        raise SystemExit(f"Test window {date} goes past the end of the data.")
    rows = np.repeat(np.arange(n_meters), HORIZON)
    cols = np.tile(np.arange(cutoff, cutoff + HORIZON), n_meters)
    return cutoff, rows, cols


def score(actual_log, pred_log):
    """RMSLE is the headline. WAPE = total absolute error / total actual."""
    ok = np.isfinite(actual_log) & np.isfinite(pred_log)
    a, p = actual_log[ok].astype(float), np.maximum(pred_log[ok], 0).astype(float)
    if not a.size:
        return {"rmsle": None, "mae": None, "wape": None}
    real, guess = np.expm1(a), np.expm1(p)
    total = real.sum()
    return {"rmsle": round(float(np.sqrt(np.mean((a - p) ** 2))), 4),
            "mae": round(float(np.mean(np.abs(real - guess))), 2),
            "wape": round(float(np.abs(real - guess).sum() / total), 4) if total else None}


def interval_offsets(residuals, types):
    """10th and 90th percentile of past errors, per meter. Meters with little history
    borrow the figures of their meter type."""
    stacked = np.concatenate(residuals, axis=1)  # [meters, hours]
    out = np.zeros((2, len(types)))
    for kind in np.unique(types):
        pool = stacked[types == kind]
        pool = pool[np.isfinite(pool)]
        shared = np.quantile(pool, config.INTERVAL) if pool.size else (0.0, 0.0)
        for i in np.flatnonzero(types == kind):
            own = stacked[i][np.isfinite(stacked[i])]
            out[:, i] = np.quantile(own, config.INTERVAL) if own.size >= 100 else shared
    return out


def backtest(data, store, train_rows=config.TRAIN_ROWS):
    n = len(data.meters)
    types = data.meters.meter.to_numpy()
    residuals = {m: [] for m in MODELS}
    windows = []
    for k, date in enumerate([config.CALIBRATION_WINDOW] + config.TEST_WINDOWS):
        cutoff, rows, cols = window_index(data.hours, date, n)
        fallback = meter_means(store.log_y, cutoff)
        model = train_lightgbm(store, cutoff, train_rows)
        preds = {
            "seasonal_naive": seasonal_naive(store, rows, cols, fallback),
            "temperature_regression": temperature_regression(store, rows, cols, cutoff, fallback),
            "lightgbm": model.predict(store.build(rows, cols)),
        }
        preds = {m: np.maximum(p, 0).reshape(n, HORIZON) for m, p in preds.items()}
        actual = store.log_y[:, cutoff:cutoff + HORIZON]
        # Score every model on exactly the same points.
        usable = np.isfinite(actual) & np.logical_and.reduce([np.isfinite(p) for p in preds.values()])
        actual = np.where(usable, actual, np.nan)
        for m in MODELS:
            residuals[m].append(actual - preds[m])
        if k:  # the calibration window is not reported
            windows.append({"start": date, "cutoff": cutoff, "preds": preds, "actual": actual,
                            "scores": {m: score(actual, preds[m]) for m in MODELS}})
        print(f"  {date}  " + ("(calibration)" if not k else "  ".join(
            f"{m}={windows[-1]['scores'][m]['rmsle']}" for m in MODELS))
            + f"  trees={model.best_iteration}", flush=True)

    champion = min(MODELS, key=lambda m: np.mean([w["scores"][m]["rmsle"] for w in windows]))
    for i, w in enumerate(windows):
        # only errors from earlier windows: calibration plus previous test windows
        lo, hi = interval_offsets(residuals[champion][:i + 1], types)
        w["forecast"] = w["preds"][champion]
        w["lower"] = np.maximum(w["forecast"] + lo[:, None], 0)
        w["upper"] = np.maximum(w["forecast"] + hi[:, None], 0)

    return {"windows": windows, "champion": champion, "model": model,
            "weather_check": weather_sensitivity(store, model, windows[-1], n)}


def weather_sensitivity(store, model, window, n, noise=2.0):
    """What if the weather forecast is wrong by about 2 degrees?"""
    cutoff = window["cutoff"]
    rows = np.repeat(np.arange(n), HORIZON)
    cols = np.tile(np.arange(cutoff, cutoff + HORIZON), n)
    x = store.build(rows, cols)
    rng = np.random.default_rng(config.SEED)
    error = rng.normal(0, noise, (int(store.site.max()) + 1, HORIZON))  # same error per site-hour
    x[:, FEATURES.index("air_temperature")] += error[store.site[rows], cols - cutoff]
    x[:, FEATURES.index("temp_mean_24h")] += error.mean()
    noisy = np.maximum(model.predict(x), 0).reshape(n, HORIZON)
    return {"noise_degrees": noise,
            "rmsle_perfect_weather": window["scores"]["lightgbm"]["rmsle"],
            "rmsle_noisy_weather": score(window["actual"], noisy)["rmsle"]}


def summarise(data, result):
    windows, types = result["windows"], data.meters.meter.to_numpy()
    actual = np.concatenate([w["actual"] for w in windows], axis=1)
    preds = {m: np.concatenate([w["preds"][m] for w in windows], axis=1) for m in MODELS}
    overall = {m: score(actual, preds[m]) for m in MODELS}
    by_type = [{"meter": METER_NAMES[int(k)],
                **{m: score(actual[types == k], preds[m][types == k]) for m in MODELS}}
               for k in np.unique(types)]
    inside = [(w["actual"] >= w["lower"]) & (w["actual"] <= w["upper"]) for w in windows]
    coverage = [round(float(i[np.isfinite(w["actual"])].mean()), 3)
                for i, w in zip(inside, windows)]
    wins = sum(w["scores"]["lightgbm"]["rmsle"] < w["scores"]["seasonal_naive"]["rmsle"]
               for w in windows)
    gain = result["model"].feature_importance("gain")
    top = sorted(zip(FEATURES, gain / gain.sum()), key=lambda p: -p[1])[:8]
    return {
        "champion": result["champion"],
        "windows": [{"start": w["start"], "scores": w["scores"], "coverage": c}
                    for w, c in zip(windows, coverage)],
        "overall": overall,
        "by_type": by_type,
        "coverage_target": round(config.INTERVAL[1] - config.INTERVAL[0], 2),
        "lightgbm_beats_naive_in": wins,
        "done_when_met": wins == len(windows),
        "weather_check": result["weather_check"],
        "importance": [{"feature": f, "share": round(float(s), 4)} for f, s in top],
    }
