"""LLM-backed planner plus a deterministic rule-based fallback."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from forecastmcp.config import CONFIGS_DIR, is_offline, read_yaml
from forecastmcp.forecasters.registry import availability

DEFAULT_MODELS = ["seasonal_naive", "autoets", "chronos"]


class LLMPlan(BaseModel):
    """Strict schema for a plan returned by the LLM planner."""

    model_config = ConfigDict(extra="forbid")

    series_id: str = Field(min_length=1)
    dataset: str = "synthetic_supply"
    horizon: int = Field(ge=1, le=365)
    quantile_levels: list[float] = Field(min_length=3)
    models: list[str] = Field(min_length=2)
    method: Literal["vincentization", "inverse_error", "best_on_backtest"] = "inverse_error"
    window_id: int | None = None


@dataclass
class LLMUsage:
    """What one planner call used. ``model`` is the model that answered."""

    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0


@dataclass
class Plan:
    """A resolved plan for one agent question."""

    question: str
    dataset: str
    series_id: str
    horizon: int
    quantile_levels: list[float]
    models: list[str]
    method: str
    window_id: int | None = None
    source: str = "rules"
    run_id: str = ""
    notes: list[str] = field(default_factory=list)
    llm: LLMUsage = field(default_factory=LLMUsage)
    fallback_reason: str = ""  # why the rules ran although the LLM was asked first


def detect_dataset(question: str) -> str:
    """Infer the dataset name from the question text."""
    q = question.lower()
    if "m4" in q:
        return "m4_daily"
    if "electric" in q:
        return "electricity"
    if "traffic" in q:
        return "traffic"
    return "synthetic_supply"


def detect_horizon(question: str) -> int:
    """Parse a horizon in weeks/days/months from natural language."""
    q = question.lower()
    match = re.search(r"(\d+)\s*(week|day|month)s?", q)
    if match:
        n = int(match.group(1))
        unit = match.group(2)
        return n * 7 if unit == "week" else n * 28 if unit == "month" else n
    if "fortnight" in q:
        return 14
    return 28


def detect_window(question: str) -> int | None:
    """Parse an explicit frozen split id from the question ("split 4")."""
    match = re.search(r"(?:split|window)\s*(\d+)", question, re.IGNORECASE)
    return int(match.group(1)) if match else None


def detect_quantiles(question: str) -> list[float]:
    """Map a requested interval to a quantile grid."""
    match = re.search(r"(\d{2})\s*%", question)
    if match:
        coverage = int(match.group(1)) / 100.0
        alpha = round((1 - coverage) / 2, 3)
        return [alpha, 0.5, round(1 - alpha, 3)]
    return [0.1, 0.5, 0.9]


def pick_models(question: str, dataset: str) -> list[str]:
    """Choose two or more currently available candidate forecasters."""
    candidates = list(DEFAULT_MODELS)
    if re.search(r"\b(compare|all|every)\b", question, re.IGNORECASE):
        candidates.insert(1, "autoets")
    available = []
    for name in candidates:
        ok, _ = availability(name)
        if ok:
            available.append(name)
    for fallback in ("autoets", "autotheta", "seasonal_naive_cov"):
        if len(available) >= 2:
            break
        ok, _ = availability(fallback)
        if ok and fallback not in available:
            available.append(fallback)
    if not available:
        available = ["seasonal_naive"]
    return available


def rule_based_plan(
    question: str,
    dataset: str,
    series_ids: list[str],
    default_series: str | None = None,
) -> Plan:
    """Deterministic planner that always works without an API key."""
    series_id = default_series
    match = re.search(r"\bS\d{3}\b", question, re.IGNORECASE)
    if match:
        candidate = match.group(0).upper()
        if not series_ids or candidate in series_ids:
            series_id = candidate
    if series_id is None and series_ids:
        series_id = series_ids[0]
    if series_id is None:
        raise ValueError("no series available in the dataset")
    return Plan(
        question=question,
        dataset=dataset,
        series_id=series_id,
        horizon=detect_horizon(question),
        quantile_levels=detect_quantiles(question),
        models=pick_models(question, dataset),
        method="inverse_error",
        window_id=detect_window(question),
        source="rules",
    )


class PlannerError(RuntimeError):
    """The LLM planner gave no usable plan; ``usage`` is what the attempt cost."""

    def __init__(self, reason: str, usage: LLMUsage | None = None):
        super().__init__(reason)
        self.usage = usage or LLMUsage()


def llm_config() -> dict[str, Any]:
    return (read_yaml(CONFIGS_DIR / "costs.yaml", default={}) or {}).get("llm", {})


def _client(timeout: float) -> Any:
    """Anthropic client; credentials come from the environment or an ``ant`` sign-in."""
    if is_offline():
        raise PlannerError("offline mode")
    try:
        import anthropic
    except ImportError as exc:
        raise PlannerError("anthropic is not installed; install the [llm] extra") from exc
    try:
        return anthropic.Anthropic(timeout=timeout)
    except anthropic.AnthropicError as exc:
        raise PlannerError(f"no client: {type(exc).__name__}") from exc


def llm_plan(
    question: str,
    dataset: str,
    series_ids: list[str],
    available_models: list[str],
    timeout: float = 60.0,
) -> Plan:
    """Ask Claude for a plan. Raises :class:`PlannerError` with the reason on any failure."""
    client = _client(timeout)
    import anthropic

    cfg = llm_config()
    model = str(cfg["model"])
    prompt = (
        "You plan one run of a forecasting agent. Turn the question into a plan.\n"
        f"Question: {question}\nDataset: {dataset}\n"
        f"Series ids (first 50): {series_ids[:50]}\n"
        f"Available models: {available_models}\n"
        "horizon is in days. quantile_levels are the bounds of the requested central interval "
        "plus the median, in ascending order. models: choose at least two from the available "
        "list. method is vincentization, inverse_error or best_on_backtest. Set window_id to "
        "the split the question names, or null."
    )
    started = time.perf_counter()
    try:
        response = client.messages.parse(
            model=model,
            max_tokens=int(cfg.get("max_tokens", 4000)),
            output_config={"effort": str(cfg.get("effort", "low"))},
            messages=[{"role": "user", "content": prompt}],
            output_format=LLMPlan,
        )
    except ValueError as exc:  # pydantic.ValidationError and JSON errors are ValueErrors
        raise PlannerError(f"invalid plan: {type(exc).__name__}") from exc
    except anthropic.APIStatusError as exc:
        raise PlannerError(f"API status {exc.status_code}: {type(exc).__name__}") from exc
    except (anthropic.AnthropicError, TypeError) as exc:  # TypeError: no credentials found
        raise PlannerError(f"API call failed: {type(exc).__name__}") from exc
    usage = LLMUsage(
        model=response.model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cost_usd=(
            response.usage.input_tokens * float(cfg["input_per_1k_usd"])
            + response.usage.output_tokens * float(cfg["output_per_1k_usd"])
        )
        / 1000,
        seconds=time.perf_counter() - started,
    )
    if response.stop_reason != "end_turn" or response.parsed_output is None:
        raise PlannerError(f"no usable output: {response.stop_reason}", usage)
    parsed = response.parsed_output
    if parsed.series_id not in series_ids:
        raise PlannerError(f"unknown series {parsed.series_id!r}", usage)
    unknown = [m for m in parsed.models if m not in available_models]
    if unknown:
        raise PlannerError(f"unknown models {unknown}", usage)
    return Plan(
        question=question, source="llm", llm=usage, **parsed.model_dump(),
    )


def make_plan(
    question: str,
    dataset: str,
    series_ids: list[str],
    available_models: list[str],
    prefer_llm: bool = True,
) -> Plan:
    """Try the LLM planner first; fall back to the rules and record why."""
    failure: PlannerError | None = None
    if prefer_llm:
        try:
            return llm_plan(question, dataset, series_ids, available_models)
        except PlannerError as exc:
            failure = exc
    plan = rule_based_plan(question, dataset, series_ids)
    if failure is not None:
        plan.fallback_reason, plan.llm = str(failure), failure.usage
    plan.models = [m for m in plan.models if m in available_models][:3]
    if len(plan.models) < 2:
        for fallback in available_models:
            if fallback not in plan.models and fallback != "chronos-lora-v1":
                plan.models.append(fallback)
            if len(plan.models) >= 2:
                break
    return plan
