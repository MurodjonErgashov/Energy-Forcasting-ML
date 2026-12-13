"""Step 3: exploratory analysis on the cleaned data. Returns small summary tables only."""

import numpy as np
import pandas as pd

from src.config import METER_NAMES


def rounded(a, n=3):
    return [None if not np.isfinite(v) else round(float(v), n) for v in a]


def column_mean(a):
    ok = np.isfinite(a)
    count = ok.sum(axis=0)
    total = np.where(ok, a, 0).sum(axis=0, dtype=np.float64)
    return np.divide(total, count, out=np.full(a.shape[1], np.nan), where=count > 0)


def eda(data, y_clean):
    ok = np.isfinite(y_clean)
    mean = np.where(ok, y_clean, 0).sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
    # Divide each meter by its own mean so large and small buildings are comparable.
    norm = y_clean / np.where(mean > 0, mean, np.nan)[:, None].astype(np.float32)

    types = data.meters.meter.to_numpy()
    hod, weekend = data.hours.hour.to_numpy(), data.hours.dayofweek.to_numpy() >= 5
    month = data.hours.month.to_numpy()
    by_type, profile, monthly = [], {}, {}
    for kind in np.unique(types):
        name = METER_NAMES[int(kind)]
        rows = norm[types == kind]
        hourly = column_mean(rows)
        series = pd.Series(hourly)
        profile[name] = {
            label: rounded(series[sel].groupby(hod[sel]).mean().reindex(range(24)))
            for label, sel in (("weekday", ~weekend), ("weekend", weekend))
        }
        monthly[name] = rounded(series.groupby(month).mean().reindex(range(1, 13)))
        by_type.append({
            "meter": name,
            "meters": int((types == kind).sum()),
            "median_reading": round(float(np.nanmedian(y_clean[types == kind])), 1),
            "usable_share": round(float(ok[types == kind].mean()), 3),
        })

    # Load against outdoor temperature, in 2 degree bins.
    temp = data.weather["air_temperature"][data.meters.site_id.to_numpy()]
    edges = np.arange(-10, 37, 2)
    temperature = {"bins": [int(e) + 1 for e in edges[:-1]]}
    for kind in np.unique(types):
        t, v = temp[types == kind].ravel(), norm[types == kind].ravel()
        keep = np.isfinite(t) & np.isfinite(v)
        means = pd.Series(v[keep]).groupby(np.digitize(t[keep], edges)).mean()
        temperature[METER_NAMES[int(kind)]] = rounded(means.reindex(range(1, len(edges))))

    use = data.meters.drop_duplicates("building_id").primary_use.value_counts().head(8)
    return {
        "buildings": int(data.meters.building_id.nunique()),
        "sites": int(data.meters.site_id.nunique()),
        "meters": int(len(data.meters)),
        "by_type": by_type,
        "profile": profile,
        "monthly": monthly,
        "temperature": temperature,
        "building_use": {str(k): int(v) for k, v in use.items()},
    }
