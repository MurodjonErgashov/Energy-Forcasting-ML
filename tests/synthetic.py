"""A tiny invented dataset with the same columns as ASHRAE. For tests only."""

import numpy as np
import pandas as pd


def make(folder, buildings=24, seed=0):
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2016-01-01", "2016-12-31 23:00", freq="h")
    n = len(hours)
    doy, hod = hours.day_of_year.to_numpy(), hours.hour.to_numpy()
    offsets = {0: -5, 1: 0}

    meta, weather, readings = [], [], []
    temps = {}
    for site, off in offsets.items():
        local = (12 - 11 * np.cos(2 * np.pi * (doy - 20) / 366)
                 + 6 * np.cos(2 * np.pi * (hod - 14) / 24) + rng.normal(0, 1.5, n))
        temps[site] = local
        weather.append(pd.DataFrame({
            "site_id": site, "timestamp": hours - pd.Timedelta(hours=off),  # UTC
            "air_temperature": local, "cloud_coverage": rng.integers(0, 9, n),
            "dew_temperature": local - 4, "wind_speed": rng.gamma(2, 2, n)}))
    for b in range(buildings):
        site, sqft = b % 2, int(rng.integers(2_000, 80_000))
        meta.append({"site_id": site, "building_id": b, "square_feet": sqft,
                     "primary_use": ["Education", "Office", "Lodging"][b % 3],
                     "year_built": 1990, "floor_count": 3})
        for meter in (0, 1 + b % 3):
            busy = 1 + 0.5 * ((hod >= 8) & (hod < 18) & (hours.day_of_week < 5))
            t = temps[site]
            drive = {0: busy, 1: np.maximum(t - 10, 0) / 10 * busy,
                     2: np.maximum(18 - t, 0) / 10, 3: np.maximum(18 - t, 0) / 12}[meter]
            value = drive * sqft / 1000 * rng.lognormal(0, 0.08, n)
            readings.append(pd.DataFrame({"building_id": b, "meter": meter,
                                          "timestamp": hours, "meter_reading": value.round(2)}))

    train = pd.concat(readings, ignore_index=True)
    # plant faults and one waste event for the cleaning and anomaly steps to find
    first = train.index[(train.building_id == 2) & (train.meter == 0)]
    train.loc[first[1000:1100], "meter_reading"] = 0.0
    train.loc[first[5000:5100], "meter_reading"] = 7.0
    week = train.index[(train.building_id == 4) & (train.meter == 0)
                       & (train.timestamp >= "2016-09-14") & (train.timestamp < "2016-09-16")]
    train.loc[week, "meter_reading"] *= 2.5

    folder.mkdir(parents=True, exist_ok=True)
    train.to_csv(folder / "train.csv", index=False)
    pd.DataFrame(meta).to_csv(folder / "building_metadata.csv", index=False)
    pd.concat(weather).to_csv(folder / "weather_train.csv", index=False)
    return folder
