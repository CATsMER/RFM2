from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import pandas as pd


RAW_TXN_COLS = ["customer_id", "order_time", "order_amount"]

BASE_COLS = [
    "customer_id",
    "origin_policy",
    "origin_quality",
    "possible_left_censored",
    "first_observed_order_time",
    "origin_time",
    "first_order_time",
    "last_order_time",
    "F",
    "M",
    "avg_order_amount",
    "A",
    "R",
    "rho",
    "x",
    "tx",
    "T",
    "avg_repeat_amount",
    "C",
]

LAYER_COLS = ["customer_id", "layer", "layer_reason"]

SEGMENT_COLS = ["customer_id", "cluster_id", "segment", "segment_mode"]

FORECAST_COLS = [
    "customer_id",
    "expected_orders_h",
    "expected_avg_order_amount",
    "expected_revenue_h",
    "order_model_source",
    "amount_model_source",
]

TRUTH_COLS = ["customer_id", "actual_orders_h", "actual_revenue_h"]

STANDARD_LAYER_VALUES = ("new", "growth", "mature_active", "risk")
LAYER_VALUES = (*STANDARD_LAYER_VALUES, "legacy_unknown")
SEGMENTATION_STRATEGIES = ("rfm_baseline", "hybrid_rfmc")
FORECAST_MODES = ("global", "stratified")
ORIGIN_POLICIES = (
    "cohort_first_observed",
    "provided_true_first_purchase",
    "provided_registration_proxy",
    "observed_with_washout",
)
ORIGIN_QUALITIES = (
    "observed_true_first_purchase",
    "provided_true_first_purchase",
    "provided_registration_proxy",
    "observed_after_washout",
    "possible_left_censored",
    "unknown",
)
BGNBD_ELIGIBLE_ORIGIN_QUALITIES = (
    "observed_true_first_purchase",
    "provided_true_first_purchase",
    "observed_after_washout",
)


@dataclass(frozen=True)
class SplitBundle:
    calib_txn: pd.DataFrame
    holdout_txn: pd.DataFrame
    customer_universe: pd.Index
    calib_start: pd.Timestamp
    calib_end: pd.Timestamp
    holdout_end: pd.Timestamp
    horizon_days: int


@dataclass(frozen=True)
class LayerOutput:
    data: pd.DataFrame
    thresholds: dict[str, float]
    diagnostics: pd.DataFrame


@dataclass(frozen=True)
class SegmentOutput:
    data: pd.DataFrame
    diagnostics: pd.DataFrame
    artifacts: dict[str, Any]


@dataclass(frozen=True)
class ForecastOutput:
    data: pd.DataFrame
    diagnostics: pd.DataFrame
    artifacts: dict[str, Any]


@dataclass(frozen=True)
class RunSpec:
    name: str
    segmentation_strategy: str
    forecast_mode: str


@dataclass(frozen=True)
class RunResult:
    spec: RunSpec
    result_df: pd.DataFrame
    layer_output: LayerOutput
    segment_output: SegmentOutput
    forecast_output: ForecastOutput
    truth_df: pd.DataFrame
    metrics: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FrontendInput:
    payload: pd.DataFrame | Sequence[Mapping[str, Any]] | Mapping[str, Any]
    spec: RunSpec
    cfg: Any | None = None


@dataclass(frozen=True)
class PlotPayload:
    name: str
    chart_type: str
    data: list[dict[str, Any]]
    x: str | None = None
    y: str | None = None
    series: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def assert_has_columns(df: pd.DataFrame, cols: Sequence[str], name: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def assert_unique_customer_id(df: pd.DataFrame, name: str) -> None:
    assert_has_columns(df, ["customer_id"], name)
    if df["customer_id"].isna().any():
        raise ValueError(f"{name}.customer_id contains missing values")
    if df["customer_id"].duplicated().any():
        duplicated = df.loc[df["customer_id"].duplicated(), "customer_id"].head(5).tolist()
        raise ValueError(f"{name}.customer_id must be unique; examples: {duplicated}")


def assert_schema(
    df: pd.DataFrame,
    cols: Sequence[str],
    name: str,
    *,
    unique_customer: bool = False,
) -> None:
    assert_has_columns(df, cols, name)
    if unique_customer:
        assert_unique_customer_id(df, name)
