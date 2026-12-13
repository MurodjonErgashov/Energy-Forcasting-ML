# Building energy forecasting (Building Data Genome Project 2)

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

```bash
uv run python scripts/download_data.py
```

No account or login. This puts about 350 MB into `data/raw`: hourly electricity,
chilled water, steam and hot water readings for 2016 and 2017, building metadata
and weather.

## Data licence and credit

The data is from the
[Building Data Genome Project 2](https://github.com/buds-lab/building-data-genome-project-2):
Miller, C. et al. "The Building Data Genome Project 2, energy meter data from the
ASHRAE Great Energy Predictor III competition." Sci Data 7, 368 (2020).
https://doi.org/10.1038/s41597-020-00712-x

The repository's LICENSE file is CC BY-SA 4.0 (its Zenodo v1.0 record says CC BY 4.0).
This project follows the stricter one: if you publish the data or results made from
it, such as `app/data/report.js`, give credit and share them under CC BY-SA 4.0.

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

"Latest week" is the last week of 2017 in the backtest, where actual readings
exist. It is not a forecast of the present.

## Decisions to review

These set whether the results can be trusted. Be ready to defend each one.

**Backtest.** Six one-week windows from July to December 2017, each trained only on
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
* Two years of data, so each season has been seen only once before it is forecast.
* Spike and stuck-value rules look at the whole series, including the backtest weeks.
* No deep model (N-HiTS or TFT) yet, so "when is deep learning worth it" is still open.
