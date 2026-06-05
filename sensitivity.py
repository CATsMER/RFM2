from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable

import numpy as np
import pandas as pd

from config import LayeringConfig, PipelineConfig
from contracts import RunResult, RunSpec
from pipeline import CustomerValuePipeline


_DEFAULT_SPEC = RunSpec(
    name="sensitivity_hybrid_stratified",
    segmentation_strategy="hybrid_rfmc",
    forecast_mode="stratified",
)
_METRIC_COLUMNS = (
    "MAE_orders",
    "RMSE_orders",
    "MAE_revenue",
    "RMSE_revenue",
    "predicted_actual_orders_ratio",
    "predicted_actual_revenue_ratio",
    "orders_calibration_error",
    "revenue_calibration_error",
    "Spearman_revenue",
    "RepeatAUC",
    "RepeatPRAUC",
    "RepeatBrier",
    "RepeatCalibrationMAE",
    "Lift@10%",
    "Lift@20%",
    "RevenueCapture@10%",
    "RevenueCapture@20%",
    "MAE_orders_strict_origin",
    "predicted_actual_revenue_ratio_strict_origin",
    "RepeatPRAUC_strict_origin",
    "Lift@10%_strict_origin",
    "RevenueCapture@10%_strict_origin",
)


def run_washout_sensitivity(
    raw_txn_df: pd.DataFrame,
    cfg: PipelineConfig,
    washout_days: Iterable[int] = (30, 60, 90, 180),
    spec: RunSpec | None = None,
) -> pd.DataFrame:
    """Evaluate strict-origin robustness under several washout assumptions.

    The table is intended for finite-window transaction data where the first
    observed purchase may not be the true first purchase.  Each row reruns the
    standard pipeline with ``origin_policy='observed_with_washout'`` and reports
    both dataset diagnostics and the metrics most useful for sparse-repeat CLV:
    ranking, top-k revenue capture, aggregate calibration, and repeat
    probability quality.
    """
    rows: list[dict[str, Any]] = []
    run_spec = spec or _DEFAULT_SPEC
    for days in washout_days:
        run_cfg = _with_washout_policy(cfg, int(days))
        run = CustomerValuePipeline(run_cfg).fit_predict(raw_txn_df, run_spec)
        rows.append(_sensitivity_row(run, label=f"washout_{int(days)}d", washout_days=int(days)))
    return pd.DataFrame(rows)


def run_monetary_sensitivity(
    raw_txn_df: pd.DataFrame,
    cfg: PipelineConfig,
    winsorize_quantiles: Iterable[float | None] = (None, 0.99, 0.995),
    spec: RunSpec | None = None,
) -> pd.DataFrame:
    """Compare raw and winsorized monetary modelling under the same split.

    This is the lightweight robust-monetary check recommended by the literature
    review: it does not change the order model, only the amount transformation,
    and makes heavy-tail effects visible through revenue calibration and top-k
    capture metrics.
    """
    rows: list[dict[str, Any]] = []
    run_spec = spec or _DEFAULT_SPEC
    for quantile in winsorize_quantiles:
        run_cfg = replace(
            cfg,
            forecasting=replace(cfg.forecasting, amount_winsorize_quantile=quantile),
        )
        label = "raw_amounts" if quantile is None else f"winsor_p{float(quantile) * 100:g}"
        run = CustomerValuePipeline(run_cfg).fit_predict(raw_txn_df, run_spec)
        rows.append(_sensitivity_row(run, label=label, amount_winsorize_quantile=quantile))
    return pd.DataFrame(rows)


def _with_washout_policy(cfg: PipelineConfig, washout_days: int) -> PipelineConfig:
    window = replace(
        cfg.window,
        origin_policy="observed_with_washout",
        washout_days=int(washout_days),
    )
    layering = cfg.layering
    if not isinstance(layering, LayeringConfig) or layering.left_censored_handling != "legacy_unknown":
        layering = replace(layering, left_censored_handling="legacy_unknown")
    return replace(cfg, window=window, layering=layering)


def _sensitivity_row(run: RunResult, *, label: str, **params: Any) -> dict[str, Any]:
    dataset = run.diagnostics.get("dataset", {})
    origin = dataset.get("origin", {}) if isinstance(dataset, dict) else {}
    repeat = dataset.get("repeat_purchase", {}) if isinstance(dataset, dict) else {}
    monetary = dataset.get("monetary", {}) if isinstance(dataset, dict) else {}
    route = dataset.get("recommended_route", {}) if isinstance(dataset, dict) else {}
    run_origin = run.diagnostics.get("origin", {})

    row: dict[str, Any] = {
        "label": label,
        **params,
        "primary_route": route.get("primary_route"),
        "route_flags": ",".join(route.get("route_flags", [])) if isinstance(route.get("route_flags"), list) else "",
        "n_customers_total": run_origin.get("n_customers_total"),
        "strict_origin_customer_share": origin.get("strict_origin_customer_share"),
        "possible_left_censored_share": origin.get("possible_left_censored_share"),
        "n_customers_used_for_bgnbd": run_origin.get("n_customers_used_for_bgnbd"),
        "n_customers_in_legacy_unknown": run_origin.get("n_customers_in_legacy_unknown"),
        "repeat_customer_share": repeat.get("repeat_customer_share"),
        "holdout_active_customer_share": repeat.get("holdout_active_customer_share"),
        "aov_p99_p50_ratio": monetary.get("aov_p99_p50_ratio"),
        "top_1pct_customer_revenue_share": monetary.get("top_1pct_customer_revenue_share"),
    }
    row.update({metric: _finite_or_nan(run.metrics.get(metric)) for metric in _METRIC_COLUMNS})
    return row


def _finite_or_nan(value: Any) -> Any:
    if isinstance(value, (int, str)) or value is None:
        return value
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return value
    return numeric if np.isfinite(numeric) else np.nan
