# Building energy forecasting (ASHRAE GEPIII)

Forecast each building meter's hourly use one week ahead, and flag readings that
fall outside the expected range (waste or bad data).

## Pipeline

```
raw CSVs -> 1 load -> 2 clean -> 3 EDA -> 4 features -> 5 models + backtest -> 6 export
                          all in memory                                          |
                                               outputs/  and  app/data/report.js -> app/index.html
```

| File | What it does |
|---|---|
| `src/config.py` | every setting that changes a result |
| `src/step1_load.py` | reads the CSVs into a meter x hour matrix |
| `src/step2_clean.py` | weather time zones and gaps, unit fix, faulty readings |
| `src/step3_eda.py` | daily, seasonal and temperature patterns |
| `src/step4_features.py` | lags, rolling means, weather, calendar, building |
| `src/step5_models.py` | two baselines, LightGBM, backtest, intervals |
| `src/step6_export.py` | anomalies and the output files |
| `run.py` | runs the six steps in order |

No intermediate data is saved.

## Setup

```bash
uv sync
```
On macOS, if `import lightgbm` fails on `libomp.dylib`:
`uv run python scripts/fix_lightgbm_mac.py`

## Get the data

1. Accept the rules: https://www.kaggle.com/competitions/ashrae-energy-prediction/rules
2. `uv run kaggle auth login`
3. `uv run python scripts/download_data.py`

This puts `train.csv`, `building_metadata.csv` and `weather_train.csv` in `data/raw`.
The competition's `test.csv` has no meter readings, so it is not used.

## Run

```bash
uv run python run.py
open app/index.html
uv run pytest
```

Running `run.py` again on newer data is the weekly retraining job. It is not
scheduled; use cron or Airflow for that.

| Output | Contents |
|---|---|
| `app/data/report.js` | everything the website shows |
| `outputs/forecasts_latest.csv` | latest week, every meter, with 80% range |
| `outputs/anomalies.csv` | every flagged period |
| `outputs/lightgbm_model.txt` | the last trained model |

"Latest week" is the last week of 2016 in the backtest, where actual readings
exist. It is not a forecast of the present.

## Decisions to review

These set whether the results can be trusted. Be ready to defend each one.

**Backtest.** Six one-week windows from July to December 2016, each trained only on
earlier data. An extra June window sizes the first prediction intervals. Random
splits would let the model learn from the future.

**No leakage.** The forecast is up to 168 hours ahead, so meter features come from
hour t-168 or older. `tests/test_pipeline.py` checks this.

**Cleaning.**

| Rule | Why |
|---|---|
| zeros for 48 h or more (chilled water: summer only; steam and hot water: winter only) | a dead meter, not real zero demand |
| same non-zero value for 48 h or more | stuck meter |
| above 5 x the meter's 99.5th percentile | spike |

**Metric.** RMSLE on log1p, because meters differ in size by orders of magnitude.
MAE and WAPE are shown per meter type. MAPE is left out: it breaks near zero.

**Verdict.** The project is "done" if LightGBM beats seasonal naive in every window.
The website states whether it did.

## Limits

* Weather is treated as perfectly known. The website shows the effect of a 2 °C error.
* One year of data, so the model forecasts some seasons it has never seen.
* Spike and stuck-value rules look at the whole series, including the backtest weeks.
* No deep model (N-HiTS or TFT) yet, so "when is deep learning worth it" is still open.
