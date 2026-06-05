from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd

from config import PipelineConfig
from contracts import RunResult, RunSpec
from bgbb import run_bgbb_from_dataframe
from diagnostics import build_dataset_diagnostics
from hurdle import run_hurdle_from_dataframe
from pipeline import CustomerValuePipeline
from preprocessing import build_customer_base, build_holdout_truth, prepare_transactions, split_transactions


def run_routed_analysis_from_dataframe(raw_txn_df: pd.DataFrame, cfg: PipelineConfig) -> RunResult:
    routing_diagnostics = _pre_model_diagnostics(raw_txn_df, cfg)
    route = routing_diagnostics.get("recommended_route", {})
    flags = set(route.get("route_flags", [])) if isinstance(route, dict) else set()
    primary_route = route.get("primary_route") if isinstance(route, dict) else None

    routed_cfg = cfg
    if "B_robust_monetary" in flags:
        routed_cfg = replace(
            cfg,
            forecasting=replace(cfg.forecasting, amount_winsorize_quantile=cfg.forecasting.amount_winsorize_quantile or 0.99),
        )

    if primary_route == "D_high_left_censoring":
        spec = RunSpec(name="routed_left_censoring_empirical_fallback", segmentation_strategy="hybrid_rfmc", forecast_mode="stratified")
        run = CustomerValuePipeline(routed_cfg).fit_predict(raw_txn_df, spec)
        return _with_routing_metadata(run, routing_diagnostics, "left_censoring_empirical_fallback", "Route D: strict-origin BG/NBD with empirical fallback")

    if primary_route == "C_sparse_repeat":
        run = run_hurdle_from_dataframe(raw_txn_df, routed_cfg, name="routed_sparse_repeat_hurdle")
        return _with_routing_metadata(run, routing_diagnostics, "sparse_repeat_hurdle", "Route C: sparse-repeat hurdle")

    if primary_route == "F_discrete_time":
        period_days = int(routing_diagnostics.get("discrete_time", {}).get("selected_period_days") or 30)
        model_name = "discrete_time_bgbb_robust_monetary" if "B_robust_monetary" in flags else "discrete_time_bgbb"
        route_name = "Route F: discrete-time BG/BB orders with routed monetary model"
        run = run_bgbb_from_dataframe(raw_txn_df, routed_cfg, name=f"routed_{model_name}", period_days=period_days)
        return _with_routing_metadata(run, routing_diagnostics, model_name, route_name)

    model_name = "robust_monetary_bgnbd_gamma_gamma" if "B_robust_monetary" in flags else "standard_bgnbd_gamma_gamma"
    route_name = "Route B: robust monetary BG/NBD + Gamma-Gamma" if "B_robust_monetary" in flags else "Route A: standard repeat-purchase CLV"
    spec = RunSpec(name=f"routed_{model_name}", segmentation_strategy="hybrid_rfmc", forecast_mode="stratified")
    run = CustomerValuePipeline(routed_cfg).fit_predict(raw_txn_df, spec)
    return _with_routing_metadata(run, routing_diagnostics, model_name, route_name)


def _pre_model_diagnostics(raw_txn_df: pd.DataFrame, cfg: PipelineConfig) -> dict[str, Any]:
    txn = prepare_transactions(raw_txn_df, cfg.preprocessing)
    split = split_transactions(txn, cfg.window)
    base_df = build_customer_base(
        split.calib_txn,
        split.calib_end,
        cfg.preprocessing.eps,
        window_cfg=cfg.window,
        calib_start=split.calib_start,
    )
    truth_df = build_holdout_truth(split.holdout_txn, split.customer_universe)
    return build_dataset_diagnostics(txn, split, base_df, truth_df)


def _with_routing_metadata(
    run: RunResult,
    dataset_diagnostics: dict[str, Any],
    selected_model: str,
    route_name: str,
) -> RunResult:
    diagnostics = dict(run.diagnostics)
    diagnostics.setdefault("dataset", dataset_diagnostics)
    diagnostics["routing"] = {
        "selected_model": selected_model,
        "route_name": route_name,
        "route_flags": dataset_diagnostics.get("recommended_route", {}).get("route_flags", []),
        "interpretation": "BG/NBD + Gamma-Gamma is used only when diagnostics support its assumptions; otherwise the routed method is treated as the primary analysis.",
    }
    return RunResult(
        spec=RunSpec(name=f"routed_{selected_model}", segmentation_strategy=run.spec.segmentation_strategy, forecast_mode=run.spec.forecast_mode),
        result_df=run.result_df,
        layer_output=run.layer_output,
        segment_output=run.segment_output,
        forecast_output=run.forecast_output,
        truth_df=run.truth_df,
        metrics=run.metrics,
        diagnostics=diagnostics,
    )
