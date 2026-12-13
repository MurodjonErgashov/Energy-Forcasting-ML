"""Step 2: clean the weather and mark bad meter readings.

Bad readings are not deleted. They become NaN in a clean copy used for training and
scoring, while the raw values stay available for anomaly detection.
"""

import numpy as np
import pandas as pd

from src import config


def clean_weather(weather):
    """Fill short gaps. Weather and meter timestamps are both local time already."""
    for grid in weather.values():
        for site in range(len(grid)):
            # Long gaps stay NaN, LightGBM handles them.
            grid[site] = pd.Series(grid[site]).interpolate(limit=6, limit_direction="both").to_numpy()


def runs(values):
    """Start and end (exclusive) of each block of identical consecutive values."""
    edges = np.flatnonzero(values[1:] != values[:-1]) + 1
    starts = np.r_[0, edges]
    return starts, np.r_[edges, len(values)]


def bad_reading_mask(y, meter_types, months):
    zero = np.zeros(y.shape, dtype=bool)
    stuck = np.zeros(y.shape, dtype=bool)
    spike = np.zeros(y.shape, dtype=bool)
    summer, winter = np.isin(months, [6, 7, 8]), np.isin(months, [12, 1, 2])
    for i, row in enumerate(y):
        kind = meter_types[i]
        for a, b in zip(*runs(row)):
            if not np.isfinite(row[a]):
                continue
            if row[a] == 0 and b - a >= config.ZERO_RUN:
                zero[i, a:b] = True
            elif row[a] != 0 and b - a >= config.STUCK_RUN:
                stuck[i, a:b] = True
        # Zero is normal for heating in summer and cooling in winter. Only zeros in
        # the season when the service should be running count as faults.
        if kind == 1:
            zero[i] &= summer
        elif kind in (2, 3):
            zero[i] &= winter
        positive = row[row > 0]
        if positive.size:
            spike[i] = row > config.SPIKE_FACTOR * np.quantile(positive, 0.995)
    return {"long zero run": zero, "stuck value": stuck, "spike": spike}


def clean(data):
    """Returns (clean readings, bad mask, report)."""
    clean_weather(data.weather)

    masks = bad_reading_mask(data.y, data.meters.meter.to_numpy(), data.hours.month.to_numpy())
    bad = np.logical_or.reduce(list(masks.values()))
    y_clean = np.where(bad, np.nan, data.y).astype(np.float32)

    present = int(np.isfinite(data.y).sum())
    report = {
        "grid_hours": int(data.y.size),
        "readings": present,
        "missing": int(data.y.size) - present,
        "removed": {name: int(m.sum()) for name, m in masks.items()},
        "removed_total": int(bad.sum()),
    }
    return y_clean, bad, report
