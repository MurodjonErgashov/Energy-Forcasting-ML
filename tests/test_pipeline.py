import json

import numpy as np
import pytest

from src import config
from src.step1_load import load
from src.step2_clean import clean
from src.step3_eda import eda
from src.step4_features import FeatureStore
from src.step5_models import backtest, summarise
from src.step6_export import export
from tests.synthetic import make


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    return make(tmp_path_factory.mktemp("raw"))


@pytest.fixture(scope="module")
def cleaned(raw):
    data = load(raw)
    y_clean, bad, report = clean(data)
    return data, y_clean, bad, report


def test_cleaning_finds_planted_faults(cleaned):
    data, y_clean, bad, report = cleaned
    i = data.meters.index[(data.meters.building_id == 2) & (data.meters.meter == 0)][0]
    assert bad[i, 1000:1100].all() and bad[i, 5000:5100].all()
    assert report["site_utc_offsets"] == [-5, 0]


def test_features_never_see_the_last_week(cleaned):
    """Change everything newer than t-168: the features for hour t must not move."""
    data, y_clean, _, _ = cleaned
    t = 5000
    rows = np.arange(len(data.meters))
    cols = np.full(len(rows), t)
    before = FeatureStore(data, y_clean).build(rows, cols)
    changed = y_clean.copy()
    changed[:, t - config.HORIZON + 1:] = 123456.0
    after = FeatureStore(data, changed).build(rows, cols)
    np.testing.assert_array_equal(before, after)


def test_end_to_end(cleaned, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_ROUNDS", 60)
    data, y_clean, bad, report = cleaned
    result = backtest(data, FeatureStore(data, y_clean), train_rows=20_000)
    summary = summarise(data, result)
    assert len(summary["windows"]) == len(config.TEST_WINDOWS)
    path = export(data, bad, report, eda(data, y_clean), result, summary,
                  tmp_path / "outputs", tmp_path / "app")
    payload = json.loads(path.read_text().removeprefix("window.REPORT = ").rstrip(";\n"))
    assert payload["series"] and (tmp_path / "outputs" / "forecasts_latest.csv").exists()
    for t in payload["final"]["by_type"]:
        assert len(t["actual"]) == len(t["forecast"]) == config.HORIZON
    assert any(a["building_id"] == 4 and a["direction"] == "above" for a in payload["anomalies"])
