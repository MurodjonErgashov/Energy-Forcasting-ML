"""Run the whole pipeline: load -> clean -> EDA -> features -> models -> export.

Everything stays in memory between steps. Only the final results are written.
Running it again with newer data is the weekly retraining job.

    uv run python run.py
"""

import argparse
import time

from src import config
from src.step1_load import load
from src.step2_clean import clean
from src.step3_eda import eda
from src.step4_features import FeatureStore
from src.step5_models import backtest, summarise
from src.step6_export import export


def step(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--app-dir", default="app")
    p.add_argument("--train-rows", type=int, default=config.TRAIN_ROWS)
    args = p.parse_args()

    step("1/6 load")
    data = load(args.data_dir)
    print(f"  {len(data.meters):,} meters x {len(data.hours):,} hours")
    step("2/6 clean")
    y_clean, bad, cleaning = clean(data)
    print(f"  removed {cleaning['removed']}")
    step("3/6 explore")
    exploration = eda(data, y_clean)
    step("4/6 features")
    store = FeatureStore(data, y_clean)
    step("5/6 train and backtest (the slow step)")
    result = backtest(data, store, args.train_rows)
    summary = summarise(data, result)
    step("6/6 export")
    path = export(data, bad, cleaning, exploration, result, summary, args.out_dir, args.app_dir)

    print(f"\nBest model: {summary['champion']}")
    print(f"LightGBM beat seasonal naive in {summary['lightgbm_beats_naive_in']}"
          f" of {len(summary['windows'])} windows")
    print(f"Wrote {path}. Open {args.app_dir}/index.html")


if __name__ == "__main__":
    main()
