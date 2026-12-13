"""A tiny invented dataset with the same layout as Building Data Genome Project 2. For tests only."""

import numpy as np
import pandas as pd


def make(folder, buildings=24, seed=0):
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h")
    n = len(hours)
    doy, hod = hours.day_of_year.to_numpy(), hours.hour.to_numpy()
    sites = ["Fox", "Rat"]
    names = [f"b{i}" for i in range(buildings)]

    meta, weather, columns = [], [], {0: {}, 1: {}, 2: {}, 3: {}}
    temps = {}
    for site in sites:
        local = (12 - 11 * np.cos(2 * np.pi * (doy - 20) / 366)
                 + 6 * np.cos(2 * np.pi * (hod - 14) / 24) + rng.normal(0, 1.5, n))
        temps[site] = local
        weather.append(pd.DataFrame({
            "timestamp": hours, "site_id": site,
            "airTemperature": local, "cloudCoverage": rng.integers(0, 9, n),
            "dewTemperature": local - 4, "windSpeed": rng.gamma(2, 2, n)}))
    for b, name in enumerate(names):
        site, sqft = sites[b % 2], int(rng.integers(2_000, 80_000))
        meta.append({"building_id": name, "site_id": site, "sqft": sqft,
                     "primaryspaceusage": ["Education", "Office", "Lodging"][b % 3],
                     "yearbuilt": 1990, "numberoffloors": 3})
        for meter in (0, 1 + b % 3):
            busy = 1 + 0.5 * ((hod >= 8) & (hod < 18) & (hours.day_of_week < 5))
            t = temps[site]
            drive = {0: busy, 1: np.maximum(t - 10, 0) / 10 * busy,
                     2: np.maximum(18 - t, 0) / 10, 3: np.maximum(18 - t, 0) / 12}[meter]
            value = drive * sqft / 1000 * rng.lognormal(0, 0.08, n)
            columns[meter][name] = value.round(2)

    # plant faults and one waste event for the cleaning and anomaly steps to find
    columns[0]["b2"][1000:1100] = 0.0
    columns[0]["b2"][5000:5100] = 7.0
    columns[0]["b4"][(hours >= "2017-09-13") & (hours < "2017-09-15")] *= 2.5

    folder.mkdir(parents=True, exist_ok=True)
    for meter, filename in {0: "electricity", 1: "chilledwater", 2: "steam", 3: "hotwater"}.items():
        frame = pd.DataFrame({"timestamp": hours, **columns[meter]})
        frame.to_csv(folder / f"{filename}.csv", index=False)
    pd.DataFrame(meta).to_csv(folder / "metadata.csv", index=False)
    pd.concat(weather).to_csv(folder / "weather.csv", index=False)
    return folder
