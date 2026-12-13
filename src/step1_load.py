"""Step 1: load the three raw CSVs into memory.

Meter readings become a matrix Y[meter, hour] on a complete hourly grid (NaN = no
reading). On a full grid, "the value one week ago" is simply 168 columns to the left.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

WEATHER_COLS = ["air_temperature", "dew_temperature", "cloud_coverage", "wind_speed"]


@dataclass
class Dataset:
    hours: pd.DatetimeIndex
    meters: pd.DataFrame   # one row per meter, same order as the rows of y
    y: np.ndarray          # [n_meters, n_hours] float32
    weather: dict          # name -> [n_sites, n_hours] float32


def load(data_dir):
    data_dir = Path(data_dir)
    missing = [f for f in ("train.csv", "building_metadata.csv", "weather_train.csv")
               if not (data_dir / f).exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {data_dir}. "
                         "See 'Get the data' in README.md.")

    train = pd.read_csv(data_dir / "train.csv", parse_dates=["timestamp"],
                        dtype={"building_id": "int16", "meter": "int8",
                               "meter_reading": "float32"})
    buildings = pd.read_csv(data_dir / "building_metadata.csv")
    weather = pd.read_csv(data_dir / "weather_train.csv", parse_dates=["timestamp"])

    start = train.timestamp.min().normalize()
    hours = pd.date_range(start, train.timestamp.max(), freq="h")
    col = ((train.timestamp - start) // pd.Timedelta("1h")).to_numpy()

    key = train.building_id.to_numpy(np.int32) * 4 + train.meter.to_numpy()
    keys, row = np.unique(key, return_inverse=True)
    y = np.full((len(keys), len(hours)), np.nan, dtype=np.float32)
    y[row, col] = train.meter_reading.to_numpy()

    meters = pd.DataFrame({"building_id": keys // 4, "meter": keys % 4})
    meters = meters.merge(buildings, on="building_id", how="left", validate="many_to_one")

    n_sites = int(buildings.site_id.max()) + 1
    w_col = ((weather.timestamp - start) // pd.Timedelta("1h")).to_numpy()
    inside = (w_col >= 0) & (w_col < len(hours))
    w_row = weather.site_id.to_numpy()[inside]
    grids = {}
    for name in WEATHER_COLS:
        grid = np.full((n_sites, len(hours)), np.nan, dtype=np.float32)
        grid[w_row, w_col[inside]] = weather[name].to_numpy()[inside]
        grids[name] = grid
    return Dataset(hours, meters, y, grids)
