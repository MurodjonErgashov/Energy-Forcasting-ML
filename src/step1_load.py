"""Step 1: load the three raw CSVs into memory.

Meter readings become a matrix Y[meter, hour] on a complete hourly grid (NaN = no
reading). On a full grid, "the value one week ago" is simply 168 columns to the left.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# name used in this project -> column in weather.csv
WEATHER_COLS = {"air_temperature": "airTemperature", "dew_temperature": "dewTemperature",
                "cloud_coverage": "cloudCoverage", "wind_speed": "windSpeed"}
# meter id (see config.METER_NAMES) -> file of raw hourly readings, one column per building
METER_FILES = {0: "electricity.csv", 1: "chilledwater.csv", 2: "steam.csv", 3: "hotwater.csv"}


@dataclass
class Dataset:
    hours: pd.DatetimeIndex
    meters: pd.DataFrame   # one row per meter, same order as the rows of y
    y: np.ndarray          # [n_meters, n_hours] float32
    weather: dict          # name -> [n_sites, n_hours] float32


def load(data_dir):
    data_dir = Path(data_dir)
    needed = [*METER_FILES.values(), "metadata.csv", "weather.csv"]
    missing = [f for f in needed if not (data_dir / f).exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {data_dir}. "
                         "See 'Get the data' in README.md.")

    readings = {kind: pd.read_csv(data_dir / f, parse_dates=["timestamp"], index_col="timestamp")
                for kind, f in METER_FILES.items()}
    start = min(r.index.min() for r in readings.values()).normalize()
    hours = pd.date_range(start, max(r.index.max() for r in readings.values()), freq="h")

    blocks, ids = [], []
    for kind, table in readings.items():
        table = table.dropna(axis=1, how="all")  # meters with no readings at all
        blocks.append(table.reindex(hours).to_numpy(np.float32).T)
        ids += [(building, kind) for building in table.columns]
    y = np.concatenate(blocks)

    buildings = pd.read_csv(data_dir / "metadata.csv")
    sites = sorted(buildings.site_id.unique())
    buildings = pd.DataFrame({
        "building_id": buildings.building_id,
        "site_id": buildings.site_id.map({name: i for i, name in enumerate(sites)}),
        "primary_use": buildings.primaryspaceusage.fillna("Unknown"),
        "square_feet": buildings.sqft,
        "year_built": buildings.yearbuilt,
        "floor_count": buildings.numberoffloors,
    })
    meters = pd.DataFrame(ids, columns=["building_id", "meter"])
    meters = meters.merge(buildings, on="building_id", how="left", validate="many_to_one")

    weather = pd.read_csv(data_dir / "weather.csv", parse_dates=["timestamp"])
    weather = weather[weather.site_id.isin(sites)
                      & weather.timestamp.between(hours[0], hours[-1])]
    w_row = weather.site_id.map({name: i for i, name in enumerate(sites)}).to_numpy()
    w_col = ((weather.timestamp - start) // pd.Timedelta("1h")).to_numpy()
    grids = {}
    for name, column in WEATHER_COLS.items():
        grid = np.full((len(sites), len(hours)), np.nan, dtype=np.float32)
        grid[w_row, w_col] = weather[column].to_numpy()
        grids[name] = grid
    return Dataset(hours, meters, y, grids)
