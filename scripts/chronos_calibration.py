"""Why are Chronos' prediction intervals too narrow, and does a fix hold up?

1. Sampling: coverage of the 50/80/90% intervals for different ``top_k`` and sample
   counts on the frozen windows.
2. Conformal: widen the intervals by how far past windows missed. Window ``w`` only uses
   windows before it, so the first window has no correction and is left out for both arms.

Writes ``results/chronos_calibration.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from forecastmcp.config import RESULTS_DIR, dataset_spec
from forecastmcp.data.loaders import load_dataset
from forecastmcp.data.requests import build_window_request
from forecastmcp.data.splits import eligible_series, holdout_windows
from forecastmcp.eval.bootstrap import bootstrap_ci
from forecastmcp.eval.metrics import inside_interval
from forecastmcp.eval.runner import EVAL_GRID
from forecastmcp.forecasters.chronos_fm import ChronosForecaster
from forecastmcp.forecasters.registry import model_configs

LEVELS = (0.5, 0.8, 0.9)
#: (label, top_k, num_samples); top_k=4096 is the whole vocabulary, so nothing is cut.
ARMS = [
    ("top_k 50, 20 samples (before)", 50, 20),
    ("top_k 50, 100 samples", 50, 100),
    ("all bins, 20 samples", 4096, 20),
    ("all bins, 100 samples", 4096, 100),
]


def bounds(quantiles: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper rows of a central interval; ``quantiles`` ends in [level, step]."""
    lo = EVAL_GRID.index(round((1 - level) / 2, 4))
    hi = EVAL_GRID.index(round((1 + level) / 2, 4))
    return quantiles[..., lo, :], quantiles[..., hi, :]


def forecast(requests: list[list], top_k: int, num_samples: int) -> tuple[np.ndarray, float]:
    """Quantiles with shape [window, series, level, step], and seconds per series."""
    config = dict(model_configs()["chronos"], top_k=top_k, num_samples=num_samples)
    model = ChronosForecaster("chronos", config)
    started = time.perf_counter()
    out = [[r.quantiles for r in model.predict_many([w.request for w in ws])] for ws in requests]
    return np.asarray(out), (time.perf_counter() - started) / sum(map(len, requests))


def intervals(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, level: float) -> dict:
    """Coverage with a series-level bootstrap CI, mean width and Winkler score."""
    inside = inside_interval(y, lo, hi).mean(axis=(0, 2))
    alpha = 1 - level
    winkler = hi - lo + 2 / alpha * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    ci = bootstrap_ci(inside, n_resamples=1000, seed=42)
    return {
        "coverage": round(float(inside.mean()), 4),
        "ci": [round(ci["ci_low"], 4), round(ci["ci_high"], 4)],
        "mean_width": round(float((hi - lo).mean()), 3),
        "winkler": round(float(winkler.mean()), 3),
    }


def conformal(y: np.ndarray, q: np.ndarray, scale: np.ndarray, level: float) -> tuple:
    """Shift both bounds by the ``level`` quantile of past misses, in units of ``scale``."""
    lo, hi = bounds(q, level)
    miss = np.maximum(lo - y, y - hi) / scale[..., None]
    new_lo, new_hi = lo.copy(), hi.copy()
    for w in range(1, len(y)):
        past = miss[:w].ravel()
        rank = min(1.0, np.ceil((past.size + 1) * level) / past.size)
        shift = np.quantile(past, rank, method="higher") * scale[w][:, None]
        new_lo[w], new_hi[w] = lo[w] - shift, hi[w] + shift
        crossed = new_lo[w] > new_hi[w]
        middle = (new_lo[w] + new_hi[w]) / 2
        new_lo[w][crossed] = new_hi[w][crossed] = middle[crossed]
    return new_lo, new_hi


def study(dataset: str, max_series: int) -> dict:
    df = load_dataset(dataset)
    windows = holdout_windows(dataset)
    series = eligible_series(df, windows)[:max_series]
    if not series:
        raise SystemExit(f"{dataset}: no series covers the windows (is FORECASTMCP_OFFLINE set?)")
    requests = [
        [
            build_window_request(
                df, dataset, sid, horizon=w.horizon, window_id=w.window_id,
                covariates=False, quantiles=EVAL_GRID,
            )
            for sid in series
        ]
        for w in windows
    ]
    y = np.asarray([[r.actual for r in ws] for ws in requests], dtype=float)
    # Seasonal naive error of the context: the same scale MASE uses.
    scale = np.asarray(
        [
            [max(np.mean(np.abs(np.subtract(r.request.context[7:], r.request.context[:-7]))), 1e-9)
             for r in ws]
            for ws in requests
        ]
    )
    result: dict = {"n_series": len(series), "n_windows": len(windows), "sampling": {}}
    for label, top_k, num_samples in ARMS:
        q, seconds = forecast(requests, top_k, num_samples)
        entry = {f"{level:.0%}": intervals(y, *bounds(q, level), level) for level in LEVELS}
        entry["seconds_per_series"] = round(seconds, 3)
        result["sampling"][label] = entry
        print(dataset, label, {k: v["coverage"] for k, v in entry.items() if "%" in k}, flush=True)
        if label in (ARMS[0][0], ARMS[-1][0]):
            result.setdefault("conformal", {})[label] = {
                f"{level:.0%}": {
                    "raw": intervals(y[1:], *(b[1:] for b in bounds(q, level)), level),
                    "conformal": intervals(
                        y[1:], *(b[1:] for b in conformal(y, q, scale, level)), level
                    ),
                }
                for level in LEVELS
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["m5_items", "m4_daily", "synthetic_supply"])
    parser.add_argument("--max-series", type=int, default=50)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "chronos_calibration.json")
    args = parser.parse_args()
    path = args.output
    out = json.loads(path.read_text()) if path.exists() else {}
    for name in args.datasets:
        dataset_spec(name)
        out[name] = study(name, args.max_series)
        path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
