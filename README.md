# ForecastMCP

ForecastMCP is an MCP server and agent harness that exposes a pretrained time-series model (Chronos T5) and classical baselines as typed, budgeted, permissioned and traced forecasting tools.
An agent plans a question with an LLM or with rules, runs several forecasters, reconciles them, and writes a report in which every number cites the trace call behind it.
Models and agent are scored on real retail demand (M5), with frozen test windows and paired bootstrap intervals.

Everything runs on a CPU; the results below were produced on a 16 GB laptop. The LLM planner needs an API key.

## Results

Test windows are six consecutive 28-day periods, fixed in `configs/holdout.yaml`. Lower CRPS, MASE and WQL are better.
Brackets are 95% bootstrap intervals over series. CRPS scores the whole predicted distribution, MASE the point forecast.

### M5: real retail demand

100 randomly drawn Walmart products that sold at least one unit a day in the year before the test period. M5 was not in
Chronos' training data ([paper](https://arxiv.org/abs/2403.07815), appendix B).

| Model | CRPS | MASE | 80% interval covers | 90% interval covers |
|---|---|---|---:|---:|
| `chronos-lora-v1` (fine-tuned) | **1.49** [1.29, 1.70] | 0.894 [0.838, 0.958] | 0.826 | 0.905 |
| `chronos` (zero-shot) | 1.51 [1.31, 1.71] | 0.916 [0.860, 0.978] | 0.818 | 0.896 |
| `autoets` | 1.60 [1.40, 1.83] | 0.869 [0.812, 0.929] | 0.854 | 0.917 |
| `autotheta` | 1.63 [1.42, 1.86] | 0.875 [0.819, 0.936] | 0.854 | 0.916 |
| `seasonal_naive` | 2.22 [1.96, 2.50] | 1.066 [0.992, 1.142] | 0.916 | 0.960 |
| `ensemble_best_on_backtest` | 1.51 [1.30, 1.72] | 0.871 [0.811, 0.936] | 0.838 | 0.914 |
| `ensemble_inverse_error` | 1.54 [1.35, 1.76] | **0.856** [0.801, 0.918] | 0.885 | 0.938 |
| `ensemble_vincentization` | 1.57 [1.38, 1.79] | 0.859 [0.804, 0.921] | 0.893 | 0.943 |

- **Chronos is best at the distribution, AutoETS at the point forecast** among these single models. TimesFM, tested separately
  below, beats both.
- **Ensembles trade one for the other.** All three have a worse CRPS and a better MASE than the fine-tuned model, and the
  paired intervals exclude zero.

### TimesFM and Moirai

Same 100 products and windows, in a separate environment because Moirai needs an older PyTorch. Chronos and AutoETS were run again
there as controls and gave the same scores as above. The MASE here scores the median of every model, because Chronos and Moirai
report a mean as their point forecast and TimesFM a median.

| Model | CRPS | MASE of the median | 80% interval covers | 90% interval covers |
|---|---|---|---:|---:|
| `timesfm` (1.0, 200M) | **1.40** [1.23, 1.59] | **0.831** [0.776, 0.889] | 0.801 | 0.802 |
| `moirai` (1.0-R small) | 1.50 [1.31, 1.70] | 0.872 [0.813, 0.936] | 0.771 | 0.900 |
| `chronos` (control) | 1.51 [1.31, 1.71] | 0.881 [0.820, 0.950] | 0.818 | 0.896 |
| `autoets` (control) | 1.60 [1.40, 1.83] | 0.869 [0.812, 0.929] | 0.854 | 0.917 |

- **TimesFM is the best single model here.** Paired difference in CRPS: -0.100 [-0.144, -0.062] against Chronos and
  -0.085 [-0.129, -0.050] against the fine-tuned Chronos.
- **TimesFM has no real 90% interval.** It returns quantiles from 10% to 90% only, so its 90% interval equals its 80% one.
- **Moirai's result is not zero-shot.** M5 is in [LOTSA](https://huggingface.co/datasets/Salesforce/lotsa_data), the collection it was
  trained on. It is still no better than Chronos. The [TimesFM paper](https://arxiv.org/abs/2310.10688) does not list M5 as training data.
- Moirai's weights are licensed for non-commercial use only (CC BY-NC 4.0).

Tables: [`results/fm/`](results/fm/).

### Fine-tuning

A LoRA adapter (98,304 trainable parameters) trained for four minutes on M5 sales from before the first test window. Paired
differences on the same 100 products, fine-tuned minus zero-shot:

| Metric | Difference | 95% interval |
|---|---:|---|
| CRPS | -0.015 | [-0.027, -0.003] |
| MASE | -0.021 | [-0.030, -0.013] |
| WQL | -0.285 | [-0.492, -0.129] |

The gain is small (1% to 3.5%) but consistent.

### LLM planner against rules

20 questions about real M5 products, three runs each. Twelve name the series id. Eight describe the product in words ("food
department 3, item 462, store WI_1"), which the rules were never written to parse. The LLM is DeepSeek `deepseek-v4-pro`.

| | Rules | LLM |
|---|---:|---:|
| Correct plan, series id given | 36 of 36 | 36 of 36 |
| Correct plan, product described in words | 0 of 24 | 24 of 24 |
| Selection regret, series id given (WQL) | **0.044** | 0.294 |
| Tool-call validity | 1.0 | 1.0 |
| Report numbers without a source | 0 | 0 |
| Recovered from an injected tool failure | 15 of 15 | 15 of 15 |
| Mean latency per question | 7.1 s | 7.4 s |
| API cost, all 60 runs | none | at most $0.20 |

The LLM understands every question, but it picks forecasters worse than the fixed rule does. It often leaves out Chronos, and
it is not told how the models have performed. Selection regret is the error of the member the agent trusts most, minus that of
the best single model.

### Calibration of Chronos

Share of actual values inside the 80% interval (50 M5, 23 M4 and 50 synthetic series):

| | M5 | M4 daily | Synthetic |
|---|---:|---:|---:|
| Checkpoint defaults, 20 samples | 0.761 | 0.602 | 0.613 |
| All value bins, 100 samples (used here) | 0.811 | 0.661 | 0.812 |
| The same plus a conformal correction (windows 2 to 6) | 0.834 | 0.820 | 0.813 |

- The checkpoint samples only its 50 likeliest value bins, which cuts off the tails. That and too few samples explain the
  narrow intervals on M5 and the synthetic series.
- On M4 the intervals are too narrow even so. The conformal correction restores coverage with intervals about 40% wider and a
  slightly worse Winkler score, so it stays an option in the study and is not applied to the forecasts.
- Coverage ignores float rounding. Chronos returns about 1e-7 for zero, and a strict comparison counted days without sales as
  misses, which made M5 look far worse (0.50).

### Other datasets

M4 daily was part of Chronos' training data, so its result there is not zero-shot. The synthetic series are a sanity check.

| Model | M4 CRPS | M4 MASE | Synthetic CRPS | Synthetic MASE |
|---|---:|---:|---:|---:|
| `chronos` | 120.3 | 1.801 | 49.9 | 0.945 |
| `autoets` | 146.7 | 1.702 | 50.3 | 0.885 |
| `autotheta` | 161.3 | 1.797 | 50.8 | 0.912 |
| `seasonal_naive` | 174.5 | 2.123 | 72.4 | 1.155 |

All tables, intervals and ensembles: [`results/summary.md`](results/summary.md),
[`results/chronos_calibration.json`](results/chronos_calibration.json). What did not help:
[`results/NEGATIVE_RESULTS.md`](results/NEGATIVE_RESULTS.md).

![Calibration on M5](results/figures/calibration_m5_items.png)

### What is validated and what is not

- **Validated:** forecasts (including TimesFM and Moirai), fine-tuning and calibration on real M5 products over six test windows; the agent with a real LLM;
  budgets, permissions, tracing and replay in the test suite.
- **Not validated:** TimesFM and Moirai on the other datasets, in ensembles or with the agent; larger Chronos checkpoints;
  products that sell less than one unit a day; and LLMs other than DeepSeek.

## Architecture

```
                    ┌──────────────────────────────────────────────┐
                    │ Agent loop (forecastmcp/agent)               │
                    │  planner (LLM or deterministic fallback)     │
                    │  -> MCP client session                       │
                    │  -> context compaction (2500-token budget)   │
                    │  -> reconcile -> report.md with citations    │
                    └──────────────────────┬───────────────────────┘
                                           │ MCP (stdio or Streamable HTTP)
                    ┌──────────────────────▼───────────────────────┐
                    │ MCP server (forecastmcp/mcp/server.py)       │
                    │  list_series describe_series forecast        │
                    │  ensemble_forecast backtest model_card sql   │
                    └──────────────────────┬───────────────────────┘
                                           │
                    ┌──────────────────────▼───────────────────────┐
                    │ ToolRuntime                                  │
                    │  Pydantic input/output schemas               │
                    │  permissions (analyst | admin)               │
                    │  BudgetGuard: calls, wall clock, cost,       │
                    │    per-call timeout -> typed BudgetExceeded  │
                    │  OpenTelemetry spans -> trace.jsonl          │
                    │  call outputs -> calls/<call_id>.json        │
                    └───────┬─────────────────────────┬────────────┘
                            │                         │
              ┌─────────────▼────────────┐  ┌─────────▼─────────────┐
              │ Forecaster registry      │  │ DuckDB                │
              │  Chronos T5 (+ LoRA)     │  │  series runs          │
              │  TimesFM / Moirai (opt)  │  │  forecasts metrics    │
              │  SeasonalNaive AutoETS   │  └───────────────────────┘
              │  AutoTheta promo-naive   │
              └──────────────────────────┘
                            │
              artifacts/runs/<run_id>/{trace.jsonl, calls/*.json, report.md}
```

- **Typed tools.** Every tool has a strict Pydantic input and output model; unknown fields and malformed horizons, quantile levels, weights, or covariate lengths are rejected before any model runs.
- **Budgets.** `BudgetGuard` enforces a per-call timeout, per-run call ceiling, wall-clock ceiling, and cost ceiling. Violations raise `BudgetExceeded` with a machine-readable reason; the agent retries with a cheaper model and records the downgrade as an `agent.downgrade` span.
- **Permissions.** `analyst` may inspect, forecast, backtest, ensemble, and run read-only SQL; `admin` additionally may trigger fine-tuning. Denials raise `PermissionDenied` and are logged as spans, never silently ignored.
- **Tracing.** A custom `SpanExporter` appends one JSON line per span to `artifacts/runs/<run_id>/trace.jsonl` with tool name, validated-input SHA-256, model and checkpoint revision, latency, estimated cost, success/error, and the output path/SHA-256. The serialized tool output lives in `calls/<call_id>.json`.
- **Replay.** `forecastmcp replay <run_id>` re-executes every successful call from `trace.jsonl`, normalizes wall-clock-dependent fields, and asserts byte-identical output against the cached call files. Failed calls are re-executed and must fail again.
- **Context compaction.** The agent's `ContextWindow` approximates tokens at four characters per token; when older tool outputs push the context past 2500 tokens it replaces the middle with a summary that preserves call IDs and tool names, and emits an `agent.compaction` span.
- **Freezing.** `configs/holdout.yaml` is written once and committed. Every benchmark, backtest, and agent task reads those exact boundaries; no experiment derives its own splits.

## How to run

Requires Python 3.11.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,llm]"

forecastmcp data prepare --dataset m5_items
forecastmcp forecast --model chronos --dataset m5_items --series FOODS_1_018_CA_3 --horizon 28
forecastmcp ask "Forecast FOODS_1_018_CA_3 for the next 2 weeks with an 80% interval" --run-id demo
forecastmcp replay demo

scripts/reproduce.sh                   # data, fine-tuning, benchmark, rule-based agent eval, report
scripts/run_all.sh --fast              # offline smoke run on synthetic data, as in CI
python scripts/chronos_calibration.py  # calibration study
```

TimesFM and Moirai need their own virtual environment:

```bash
pip install -e ".[fm]"
FORECASTMCP_RESULTS=results/fm forecastmcp bench --config configs/benchmark_fm.yaml --run-id fm
```

`forecastmcp ask` uses the LLM planner when `DEEPSEEK_API_KEY` is set and falls back to the rules otherwise, recording why. Set
`FORECASTMCP_LLM_PROVIDER=anthropic` to use Claude. The paid evaluation has a spending cap:

```bash
forecastmcp eval agents --planner llm --prefix agenteval-llm --benchmark-run benchmark --max-llm-usd 1
```

Serve the MCP server over stdio (for an MCP client configured as a subprocess):

```bash
forecastmcp serve
```

Or over Streamable HTTP:

```bash
forecastmcp serve --transport streamable-http --host 0.0.0.0 --port 8000
```

An MCP-compatible client configuration for the stdio server:

```json
{
  "mcpServers": {
    "forecastmcp": {
      "command": "/absolute/path/to/ForecastMCP/.venv/bin/forecastmcp",
      "args": ["serve"]
    }
  }
}
```

For the HTTP container, point the client at `http://localhost:8000/mcp`.

Docker:

```bash
docker build -t forecastmcp:latest .
docker run --rm forecastmcp:latest version
docker run --rm forecastmcp:latest forecast --model chronos --series S001 --horizon 3  # synthetic series
docker compose up --build
```

The image runs as a non-root user and the Compose service exposes port 8000.

Tool surface and roles:

| tool | purpose | analyst | admin |
|---|---|---:|---:|
| `list_series` | paginated series metadata with prefix/category filters | yes | yes |
| `describe_series` | stats, covariates, recent values, frozen windows | yes | yes |
| `forecast` | quantile forecast at a frozen origin | yes | yes |
| `ensemble_forecast` | reconcile 2+ models by vincentization, inverse error, or best-on-backtest | yes | yes |
| `backtest` | WQL/CRPS/MASE/coverage on the frozen windows | yes | yes |
| `model_card` | availability, params, context length, training domain | yes | yes |
| `sql` | guarded read-only SELECT against metrics/forecasts (max 500 rows) | yes | yes |

## Limitations

- The M5 sample leaves out slow-moving products, so the results do not cover them.
- WQL divides by total sales and swings widely when a product barely sells, so CRPS and MASE lead here. It is undefined for the
  29 of 600 product windows without sales, which are left out of WQL only.
- The questions were written for this project, and three runs per question say little about rare failures.
- Chronos T5 cannot use covariates such as promotions. Per-call costs of the forecasters are estimates from `configs/costs.yaml`.

## What I learned

- **A perfect score can mean the test is too easy.** My first agent evaluation scored 100% because a rule-based planner was
  answering questions written in the format it expected. When I added questions that describe a product in words, the rules got
  0 of 24 right and the LLM got 24 of 24.
- **Understanding a question and choosing a model are separate skills.** The LLM planned every question correctly but chose
  forecasters worse than my fixed rule did. I never told it how each model had performed, so that is what I would try next.
- **I should check the metric before blaming the model.** Chronos looked badly calibrated on M5 at 50% coverage, but much of that
  was my code counting a rounding error of 1e-7 as a miss. The real problem was smaller: too few samples and cut-off tails.
- **Leakage can hide in small places.** My ensemble weights were using the same window I was scoring. I now compute them from
  earlier windows only.
- **"Best model" depends on the metric.** On M5, Chronos had a better CRPS than AutoETS and a worse MASE, so I report both.
- **Code that was never run is not a feature.** My TimesFM adapter could not load its model, and it read the mean as the 10%
  quantile. I only found out when I ran the benchmark, and TimesFM turned out to be the best model.
