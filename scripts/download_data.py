"""Download the Building Data Genome Project 2 files into data/raw. No account needed.

    uv run python scripts/download_data.py

Source:  https://github.com/buds-lab/building-data-genome-project-2
Licence: CC BY-SA 4.0 (the repository's LICENSE file). Credit the authors, see README.md.
"""

import shutil
import urllib.request
from pathlib import Path

BASE = "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/"
FILES = ["metadata/metadata.csv", "weather/weather.csv", "meters/raw/electricity.csv",
         "meters/raw/chilledwater.csv", "meters/raw/steam.csv", "meters/raw/hotwater.csv"]
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def fetch(path):
    target = RAW / Path(path).name
    if target.exists():
        print(f"skip      {target.name} (already there)")
        return
    # Write to a temporary name so an interrupted run never leaves half a file.
    part = target.with_suffix(".part")
    with urllib.request.urlopen(BASE + path, timeout=60) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out)
    part.replace(target)
    print(f"ready     {target.name} ({target.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        fetch(f)
