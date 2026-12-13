"""Download the three ASHRAE files this project needs into data/raw.

Before the first run:
  1. Accept the rules: https://www.kaggle.com/competitions/ashrae-energy-prediction/rules
  2. Log in:           uv run kaggle auth login
Then:                  uv run python scripts/download_data.py
"""

import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

COMPETITION = "ashrae-energy-prediction"
FILES = ["building_metadata.csv", "weather_train.csv", "train.csv"]
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def fetch(name):
    target = RAW / name
    if target.exists():
        print(f"skip      {name} (already there)")
        return
    # Download to a temporary folder so an interrupted run never leaves half a file.
    with tempfile.TemporaryDirectory(dir=RAW.parent) as tmp:
        kaggle = Path(sys.executable).with_name("kaggle")
        done = subprocess.run([str(kaggle), "competitions", "download", "-c", COMPETITION,
                               "-f", name, "-p", tmp])
        if done.returncode:
            sys.exit("\nDownload failed. Have you accepted the competition rules and run "
                     "'uv run kaggle auth login'? See the top of this file.")
        for archive in Path(tmp).glob("*.zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(tmp)
        found = Path(tmp) / name
        if not found.exists():
            sys.exit(f"{name} was not inside the download.")
        shutil.move(found, target)
        print(f"ready     {name} ({target.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        fetch(f)
