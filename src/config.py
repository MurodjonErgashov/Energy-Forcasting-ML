"""Every setting that changes a result lives here, so it can be reviewed in one place."""

HORIZON = 168  # forecast one week ahead, so no feature may use data newer than t-168

# Walk-forward backtest: each date is a Monday. The model sees only data before it
# and forecasts the following 7 days.
CALIBRATION_WINDOW = "2016-06-13"  # only used to size the first prediction intervals
TEST_WINDOWS = ["2016-07-11", "2016-08-08", "2016-09-12",
                "2016-10-10", "2016-11-14", "2016-12-12"]

# Cleaning rules (hours)
ZERO_RUN = 48         # zeros this long are treated as a meter fault, see step2_clean
STUCK_RUN = 48        # the same non-zero value repeated this long
SPIKE_FACTOR = 5.0    # reading above factor x the meter's 99.5th percentile

# Model
TRAIN_ROWS = 2_000_000   # random rows per training run; raise it if you have time and RAM
MAX_ROUNDS = 1500
SEED = 42
LGB_PARAMS = {
    "objective": "regression",   # on log1p(reading), so RMSE here is RMSLE
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": SEED,
    "verbosity": -1,
}

# Intervals and anomalies
INTERVAL = (0.10, 0.90)  # 80% prediction interval
ANOMALY_HOURS = 6        # consecutive hours outside the interval
ANOMALY_MIN_GAP = 0.20   # and at least 20% away from the forecast in total

METER_NAMES = {0: "electricity", 1: "chilled water", 2: "steam", 3: "hot water"}
