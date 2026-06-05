from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from config import PipelineConfig
from contracts import ForecastOutput, LayerOutput, RunResult, RunSpec, SegmentOutput, FORECAST_COLS
from evaluation import evaluate_run
from preprocessing import build_customer_base, build_holdout_truth, prepare_transactions, split_transactions

BaselineName = Literal["zero", "global_average", "customer_historical_average"]


def run_baseline_from_dataframe(raw_txn_df: pd.DataFrame, cfg: PipelineConfig, baseline_name: BaselineName) -> RunResult:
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
    forecast_df = _build_baseline_forecast(base_df, split.horizon_days, baseline_name, cfg.preprocessing.eps)
    result_df = _build_baseline_result(base_df, forecast_df, baseline_name)

    layer_output = LayerOutput(
        data=pd.DataFrame(
            {
                "customer_id": base_df["customer_id"].to_numpy(),
                "layer": baseline_name,
                "layer_reason": "baseline forecast without lifecycle layering",
            }
        ),
        thresholds={},
        diagnostics=pd.DataFrame(
            [{"layer": baseline_name, "n_customers": int(len(base_df)), "proportion": 1.0 if len(base_df) else 0.0}]
        ),
    )
    segment_output = SegmentOutput(
        data=result_df.loc[:, ["customer_id", "cluster_id", "segment", "segment_mode"]].copy(),
        diagnostics=pd.DataFrame(columns=["layer", "segment_mode", "is_clustered", "k_selected", "n_customers", "silhouette"]),
        artifacts={},
    )
    forecast_output = ForecastOutput(data=forecast_df, diagnostics=pd.DataFrame(), artifacts={"baseline_name": baseline_name})
    run = RunResult(
        spec=RunSpec(name=baseline_name, segmentation_strategy="baseline", forecast_mode=baseline_name),
        result_df=result_df,
        layer_output=layer_output,
        segment_output=segment_output,
        forecast_output=forecast_output,
        truth_df=truth_df,
        diagnostics={"baseline": {"name": baseline_name}},
    )
    metrics = evaluate_run(run)
    return RunResult(
        spec=run.spec,
        result_df=run.result_df,
        layer_output=run.layer_output,
        segment_output=run.segment_output,
        forecast_output=run.forecast_output,
        truth_df=run.truth_df,
        metrics=metrics,
        diagnostics=run.diagnostics,
    )


def _build_baseline_forecast(base_df: pd.DataFrame, horizon_days: int, baseline_name: BaselineName, eps: float) -> pd.DataFrame:
    n_customers = len(base_df)
    if baseline_name == "zero":
        expected_orders = np.zeros(n_customers, dtype=float)
        expected_amount = np.zeros(n_customers, dtype=float)
    else:
        exposure = base_df["T"].astype(float).clip(lower=0.0)
        orders = base_df["F"].astype(float).clip(lower=0.0)
        amount_sum = base_df["M"].astype(float).clip(lower=0.0)
        total_exposure = float(exposure.sum())
        total_orders = float(orders.sum())
        global_rate = total_orders / total_exposure if total_exposure > eps else 0.0
        global_amount = float(amount_sum.sum() / total_orders) if total_orders > eps else 0.0

        if baseline_name == "global_average":
            expected_orders = np.full(n_customers, global_rate * float(horizon_days), dtype=float)
            expected_amount = np.full(n_customers, global_amount, dtype=float)
        elif baseline_name == "customer_historical_average":
            prior_days = 30.0
            prior_orders = 3.0
            customer_rate = (orders + global_rate * prior_days) / (exposure + prior_days).replace(0.0, np.nan)
            customer_rate = customer_rate.fillna(global_rate).to_numpy(dtype=float)
            avg_amount = base_df["avg_order_amount"].astype(float).replace([np.inf, -np.inf], np.nan)
            customer_amount = ((avg_amount.fillna(global_amount) * orders) + global_amount * prior_orders) / (orders + prior_orders).replace(0.0, np.nan)
            expected_orders = customer_rate * float(horizon_days)
            expected_amount = customer_amount.fillna(global_amount).to_numpy(dtype=float)
        else:
            raise ValueError(f"Unsupported baseline_name: {baseline_name!r}")

    expected_orders = np.nan_to_num(expected_orders, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0)
    expected_amount = np.nan_to_num(expected_amount, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0)
    forecast = pd.DataFrame(
        {
            "customer_id": base_df["customer_id"].to_numpy(),
            "expected_orders_h": expected_orders,
            "expected_avg_order_amount": expected_amount,
            "expected_revenue_h": expected_orders * expected_amount,
            "order_model_source": f"Baseline:{baseline_name}",
            "amount_model_source": f"Baseline:{baseline_name}",
        }
    )
    return forecast.loc[:, FORECAST_COLS]


def _build_baseline_result(base_df: pd.DataFrame, forecast_df: pd.DataFrame, baseline_name: BaselineName) -> pd.DataFrame:
    origin_cols = [
        "customer_id",
        "origin_policy",
        "origin_quality",
        "possible_left_censored",
        "first_observed_order_time",
        "origin_time",
    ]
    result = base_df.loc[:, origin_cols].copy()
    result["layer"] = baseline_name
    result["layer_reason"] = "baseline forecast without lifecycle layering"
    result["cluster_id"] = 1
    result["segment"] = baseline_name
    result["segment_mode"] = "baseline"
    return result.merge(forecast_df, on="customer_id", how="inner", validate="one_to_one")
