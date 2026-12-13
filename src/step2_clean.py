"""Step 2: clean the weather and mark bad meter readings.

Bad readings are not deleted. They become NaN in a clean copy used for training and
scoring, while the raw values stay available for anomaly detection.
"""

import numpy as np
import pandas as pd

from src import config


def utc_offsets(temperature, hours):
    """Weather timestamps are UTC, meter timestamps are local. Estimate each site's
    offset from the data: the warmest hour of an average day should be about 14:00."""
    hod = hours.hour.to_numpy()
    offsets = []
    for site in temperature:
        ok = np.isfinite(site)
        if ok.sum() < 24 * 7:
            offsets.append(0)
            continue
        total = np.bincount(hod[ok], weights=site[ok], minlength=24)
        count = np.bincount(hod[ok], minlength=24)
        peak = int(np.argmax(total / np.maximum(count, 1)))
        offsets.append(int((14 - peak + 12) % 24 - 12))
    return offsets


def shift(a, k):
    """Move values k hours later in time, filling the gap with NaN."""
    out = np.full_like(a, np.nan)
    if k > 0:
        out[k:] = a[:-k]
    elif k < 0:
        out[:k] = a[-k:]
    else:
        out[:] = a
    return out


def clean_weather(weather, hours):
    offsets = utc_offsets(weather["air_temperature"], hours)
    for name, grid in weather.items():
        for site, k in enumerate(offsets):
            aligned = pd.Series(shift(grid[site], k))
            # short gaps: interpolate. Long gaps stay NaN, LightGBM handles them.
            grid[site] = aligned.interpolate(limit=6, limit_direction="both").to_numpy()
    return offsets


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
    offsets = clean_weather(data.weather, data.hours)

    # Site 0 electricity is recorded in kBTU, everything else in kWh.
    kbtu = (data.meters.site_id == 0) & (data.meters.meter == 0)
    data.y[kbtu.to_numpy()] *= 0.2931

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
        "site_utc_offsets": offsets,
        "kbtu_meters_converted": int(kbtu.sum()),
    }
    return y_clean, bad, report
