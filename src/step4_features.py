"""Step 4: features.

Leakage rule: a forecast for hour t is made up to 168 hours earlier, so every value
taken from the meter itself must come from hour t-168 or older.
Weather at hour t is used as if it were a perfect weather forecast.
"""

import numpy as np
import pandas as pd

from src.config import HORIZON

FEATURES = ["lag_168", "lag_336", "same_hour_4w", "mean_1w", "mean_4w",
            "air_temperature", "dew_temperature", "cloud_coverage", "wind_speed",
            "temp_mean_24h", "hour", "dayofweek", "meter", "site_id", "primary_use",
            "log_square_feet", "year_built", "floor_count"]
CATEGORICAL = ["meter", "site_id", "primary_use"]


def trailing_mean(a, window):
    """Mean of the last `window` hours up to and including t, ignoring NaN."""
    ok = np.isfinite(a)
    total = np.cumsum(np.where(ok, a, 0), axis=1, dtype=np.float64)
    count = np.cumsum(ok, axis=1, dtype=np.int32)
    total[:, window:] = total[:, window:] - total[:, :-window]
    count[:, window:] = count[:, window:] - count[:, :-window]
    return np.divide(total, count, out=np.full(a.shape, np.nan), where=count > 0).astype(np.float32)


class FeatureStore:
    def __init__(self, data, y_clean):
        self.log_y = np.log1p(y_clean)
        self.mean_1w = trailing_mean(self.log_y, 168)
        self.mean_4w = trailing_mean(self.log_y, 672)
        self.weather = dict(data.weather)
        self.weather["temp_mean_24h"] = trailing_mean(data.weather["air_temperature"], 24)
        self.hour = data.hours.hour.to_numpy()
        self.dayofweek = data.hours.dayofweek.to_numpy()
        m = data.meters
        self.site = m.site_id.to_numpy()
        self.static = {
            "meter": m.meter.to_numpy(),
            "site_id": self.site,
            "primary_use": pd.factorize(m.primary_use, sort=True)[0],
            "log_square_feet": np.log(m.square_feet.to_numpy()),
            "year_built": m.year_built.to_numpy(),
            "floor_count": m.floor_count.to_numpy(),
        }

    def past(self, matrix, rows, cols, back):
        out = np.full(len(rows), np.nan, dtype=np.float32)
        ok = cols >= back
        out[ok] = matrix[rows[ok], cols[ok] - back]
        return out

    def build(self, rows, cols):
        """Feature table for the (meter row, hour column) pairs."""
        x = np.empty((len(rows), len(FEATURES)), dtype=np.float32)
        put = lambda name, values: x.__setitem__((slice(None), FEATURES.index(name)), values)

        lags = [self.past(self.log_y, rows, cols, HORIZON * k) for k in (1, 2, 3, 4)]
        put("lag_168", lags[0])
        put("lag_336", lags[1])
        stack = np.stack(lags)
        count = np.isfinite(stack).sum(axis=0)
        put("same_hour_4w", np.divide(np.nansum(stack, axis=0), count,
                                      out=np.full(len(rows), np.nan), where=count > 0))
        put("mean_1w", self.past(self.mean_1w, rows, cols, HORIZON))
        put("mean_4w", self.past(self.mean_4w, rows, cols, HORIZON))
        sites = self.site[rows]
        for name, grid in self.weather.items():
            put(name, grid[sites, cols])
        put("hour", self.hour[cols])
        put("dayofweek", self.dayofweek[cols])
        for name, values in self.static.items():
            put(name, values[rows])
        return x
