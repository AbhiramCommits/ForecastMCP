"""Chronos sampling settings, the M5 sample and look-back ensemble scores."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from forecastmcp.data.loaders import sample_m5
from forecastmcp.eval.runner import EVAL_GRID, _add_metric_rows, prior_window_scores
from forecastmcp.forecasters.base import ForecastRequest
from forecastmcp.forecasters.chronos_fm import ChronosForecaster
from forecastmcp.forecasters.registry import model_configs

SCRIPT = Path(__file__).parents[1] / "scripts" / "chronos_calibration.py"


@pytest.fixture(scope="module")
def calibration():
    spec = importlib.util.spec_from_file_location("chronos_calibration", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Pipeline:
    def __init__(self):
        self.calls = []

    def predict_quantiles(self, contexts, prediction_length, quantile_levels, **sampling):
        self.calls.append(sampling)
        n, levels = len(contexts), len(quantile_levels)
        q = torch.arange(levels, dtype=torch.float32).expand(n, prediction_length, levels)
        return q, torch.zeros(n, prediction_length)


def _predict(checkpoint: str, **config) -> dict:
    model = ChronosForecaster("chronos", {"checkpoint": checkpoint, "device": "cpu", **config})
    model._pipeline = _Pipeline()
    model.predict(ForecastRequest(series_id="s", context=[1.0] * 30, horizon=4))
    return model._pipeline.calls[0]


def test_top_k_reaches_the_t5_pipeline():
    sampling = _predict("amazon/chronos-t5-tiny", top_k=4096, num_samples=100)
    assert sampling == {"num_samples": 100, "temperature": 1.0, "top_k": 4096}


def test_bolt_gets_no_sampling_arguments():
    assert _predict("amazon/chronos-bolt-tiny", top_k=4096) == {}


def test_large_requests_are_split_and_keep_their_order():
    class Echo:
        sizes: list[int] = []

        def predict_quantiles(self, contexts, prediction_length, quantile_levels, **sampling):
            self.sizes.append(len(contexts))
            last = torch.stack([c[-1] for c in contexts])
            mean = last[:, None].expand(-1, prediction_length)
            return mean[..., None].expand(-1, -1, len(quantile_levels)), mean

    model = ChronosForecaster(
        "chronos", {"checkpoint": "amazon/chronos-t5-tiny", "device": "cpu", "num_samples": 100}
    )
    model._pipeline = Echo()
    requests = [
        ForecastRequest(series_id=str(i), context=[float(i)] * 30, horizon=4) for i in range(5)
    ]
    results = model.predict_many(requests)
    assert Echo.sizes == [2, 2, 1]
    assert [r.point[0] for r in results] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_registry_does_not_cut_the_chronos_vocabulary():
    for name in ("chronos", "chronos-small", "chronos-lora-v1"):
        assert model_configs()[name]["top_k"] == 4096


def test_m5_sample_only_looks_at_sales_before_the_holdout():
    rng = np.random.default_rng(0)
    days = [f"d_{i}" for i in range(1, 601)]
    sales = rng.poisson(3, (20, 600)).astype(float)
    sales[:10, :-168] = 0.0  # sold only during the holdout: must not qualify
    wide = pd.DataFrame(sales, columns=days)
    wide.insert(0, "id", [f"P{i:02d}" for i in range(20)])
    picked = sample_m5(wide, 5, holdout_days=168, seed=1)
    assert len(picked) == 5
    assert (picked["id"] >= "P10").all()
    changed = wide.copy()
    changed[days[-168:]] = 0.0
    assert sample_m5(changed, 5, 168, 1)["id"].tolist() == picked["id"].tolist()


def test_ensemble_scores_only_use_earlier_windows():
    rows: list[dict] = []
    for window, (a, b) in enumerate([(1.0, 2.0), (3.0, 1.0), (100.0, 0.0)], start=1):
        for model, value in (("a", a), ("b", b)):
            _add_metric_rows(rows, {"WQL": value}, dataset="d", model=model, window_id=window)
    assert prior_window_scores(rows, "d", ["a", "b"], 1) is None
    assert prior_window_scores(rows, "d", ["a", "b"], 2) == {"a": 1.0, "b": 2.0}
    assert prior_window_scores(rows, "d", ["a", "b"], 3) == {"a": 2.0, "b": 1.5}


def test_undefined_metrics_are_left_out():
    rows: list[dict] = []
    _add_metric_rows(rows, {"WQL": np.nan, "MASE": 0.5}, model="a")
    assert [r["metric"] for r in rows] == ["MASE"]


def test_conformal_restores_coverage_without_looking_ahead(calibration):
    rng = np.random.default_rng(3)
    windows, series, steps = 6, 60, 28
    y = rng.normal(size=(windows, series, steps))
    # Intervals of a forecaster that is far too sure of itself.
    q = np.asarray(EVAL_GRID)[None, None, :, None] - 0.5
    q = np.broadcast_to(q, (windows, series, len(EVAL_GRID), steps)).copy()
    scale = np.ones((windows, series))
    raw_lo, raw_hi = calibration.bounds(q, 0.8)
    lo, hi = calibration.conformal(y, q, scale, 0.8)
    assert ((y >= raw_lo) & (y <= raw_hi))[1:].mean() < 0.4
    assert abs(((y >= lo) & (y <= hi))[1:].mean() - 0.8) < 0.03
    future = y.copy()
    future[3:] += 50.0
    again, _ = calibration.conformal(future, q, scale, 0.8)
    assert np.array_equal(again[:4], lo[:4])
