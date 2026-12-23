"""M5 questions, look-back ensemble weights and windows without sales."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecastmcp.agent.planner import detect_dataset, rule_based_plan
from forecastmcp.config import CONFIGS_DIR, read_yaml
from forecastmcp.data.splits import holdout_windows
from forecastmcp.eval.summary import planner_comparison
from forecastmcp.mcp import tools


def test_m5_questions_reach_the_m5_dataset():
    question = "Forecast foods_3_080_wi_2 for the next 2 weeks"
    assert detect_dataset(question) == "m5_items"
    assert detect_dataset("Walmart hobby item 341") == "m5_items"
    assert detect_dataset("Forecast S001") == "synthetic_supply"
    plan = rule_based_plan(question, "m5_items", ["FOODS_1_018_CA_3", "FOODS_3_080_WI_2"])
    assert plan.series_id == "FOODS_3_080_WI_2"


def test_agent_tasks_are_well_formed():
    tasks = read_yaml(CONFIGS_DIR / "agent_tasks.yaml")["tasks"]
    windows = {w.window_id for w in holdout_windows("m5_items")}
    assert len({t["id"] for t in tasks}) == len(tasks)
    assert {t["phrasing"] for t in tasks} == {"id", "described"}
    for task in tasks:
        assert detect_dataset(task["question"]) == task["dataset"] == "m5_items"
        assert task["window_id"] in windows
        assert (task["series_id"] in task["question"]) == (task["phrasing"] == "id")


def test_ensemble_weights_ignore_the_scored_window(monkeypatch):
    seen = {}

    class Store:
        def query(self, sql, params):
            seen.update(sql=sql, params=params)
            return pd.DataFrame({"model": ["a", "b"], "wql": [1.0, 2.0]})

    monkeypatch.setattr(tools, "get_store", Store)
    scores = tools.ForecastTools()._backtest_scores("m5_items", "x", ["a"], 4)
    assert scores == {"a": 1.0}
    assert "window_id < ?" in seen["sql"] and seen["params"][-1] == 4


def test_backtest_leaves_out_wql_of_windows_without_sales(monkeypatch):
    runtime_tools = tools.ForecastTools()
    real = runtime_tools._request

    def request(dataset, series_id, horizon, window_id, quantiles, covariates):
        wr = real(dataset, series_id, horizon, window_id, quantiles, covariates)
        if window_id == 1:
            wr.actual = [0.0] * len(wr.actual)
        return wr

    monkeypatch.setattr(runtime_tools, "_request", request)
    out = runtime_tools.backtest("seasonal_naive", "S001", 6)
    wql = [row["WQL"] for row in out["per_window"]]
    assert wql[0] is None
    assert out["metrics"]["WQL"]["value"] == pytest.approx(np.mean(wql[1:]))


def test_planner_comparison_reports_both_question_styles():
    base = {
        "n_runs": 3, "planner_models": [], "success_rate": 1.0, "answered_rate": 0.6,
        "n_oracle_scored_runs": 2, "planner_fallback_rate": 0.0,
        "selection_regret": None, "ensemble_regret": 0.1, "mean_latency_seconds": 2.0,
        "llm_cost_usd": 0.0, "fallback_reasons": [], "stopped_early": "",
        "plan_accuracy_by_phrasing": {"id": 1.0, "described": 0.0},
    }
    llm = base | {
        "planner_models": ["m"], "llm_cost_usd": 0.25, "fallback_reasons": ["invalid plan"],
        "plan_accuracy_by_phrasing": {"id": 1.0, "described": 0.875},
    }
    text = "\n".join(planner_comparison(base, llm))
    assert "| plan accuracy, product described in words | 0.0000 | 0.8750 |" in text
    assert "| selection regret (WQL vs oracle) | n/a | n/a |" in text
    assert "0.2500" in text and "invalid plan" in text
