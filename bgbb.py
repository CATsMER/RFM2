from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, logsumexp

from config import PipelineConfig
from contracts import FORECAST_COLS, ForecastOutput, RunResult, RunSpec, assert_schema
from evaluation import evaluate_run
from forecasting import Forecaster
from layering import LayerAssigner
from pipeline import _build_diagnostics, _merge_outputs
from preprocessing import build_customer_base, build_holdout_truth, prepare_transactions, split_transactions
from segmentation import Segmenter


@dataclass(frozen=True)
class _BGBBParams:
    alpha: float
    beta: float
    gamma: float
    delta: float


@dataclass(frozen=True)
class _BGBBFit:
    params: _BGBBParams
    success: bool
    message: str
    n_customers: int
    n_patterns: int
    period_days: int


def run_bgbb_from_dataframe(
    raw_txn_df: pd.DataFrame,
    cfg: PipelineConfig,
    *,
    name: str = "discrete_time_bgbb",
    period_days: int = 30,
) -> RunResult:
    txn = prepare_transactions(raw_txn_df, cfg.preprocessing)
    split = split_transactions(txn, cfg.window)
    base_df = build_customer_base(
        split.calib_txn,
        split.calib_end,
        cfg.preprocessing.eps,
        window_cfg=cfg.window,
        calib_start=split.calib_start,
    )

    spec = RunSpec(name=name, segmentation_strategy="hybrid_rfmc", forecast_mode="stratified")
    layer_output = LayerAssigner(cfg.layering).fit_transform(base_df)
    segmenter = Segmenter(cfg.segmentation).fit(base_df, layer_output.data, spec)
    segment_output = segmenter.transform(base_df, layer_output.data)

    baseline_forecaster = Forecaster(cfg.forecasting).fit(base_df, layer_output.data, spec)
    baseline_forecast = baseline_forecaster.predict(base_df, layer_output.data, split.horizon_days)

    history_df = _build_bgbb_histories(split.calib_txn, base_df, split.calib_end, period_days)
    fit = _fit_bgbb(history_df, period_days)
    forecast_df = baseline_forecast.data.copy()

    if fit.success and not history_df.empty:
        n_future = max(1, int(np.ceil(float(split.horizon_days) / float(period_days))))
        history_index = history_df.set_index("customer_id")
        forecast_index = forecast_df.set_index("customer_id")
        eligible_ids = history_index.index.intersection(forecast_index.index)
        if len(eligible_ids) > 0:
            expected_orders = _predict_bgbb_expected_orders(history_index.loc[eligible_ids], fit.params, n_future)
            forecast_index.loc[eligible_ids, "expected_orders_h"] = expected_orders
            forecast_index.loc[eligible_ids, "order_model_source"] = f"BG/BB:global:{int(period_days)}d"
            forecast_index["expected_revenue_h"] = (
                pd.to_numeric(forecast_index["expected_orders_h"], errors="coerce").fillna(0.0)
                * pd.to_numeric(forecast_index["expected_avg_order_amount"], errors="coerce").fillna(0.0)
            )
        forecast_df = forecast_index.reset_index().loc[:, FORECAST_COLS]

    forecast_diagnostics = pd.concat(
        [
            baseline_forecast.diagnostics.reset_index(drop=True),
            pd.DataFrame(
                [
                    {
                        "component": "BG/BB",
                        "scope": "global",
                        "source": f"BG/BB:global:{int(period_days)}d",
                        "n_customers": fit.n_customers,
                        "n_patterns": fit.n_patterns,
                        "period_days": fit.period_days,
                        "success": fit.success,
                        "message": fit.message,
                    }
                ]
            ),
        ],
        ignore_index=True,
        sort=False,
    )
    forecast_output = ForecastOutput(
        data=forecast_df,
        diagnostics=forecast_diagnostics,
        artifacts={
            **dict(baseline_forecast.artifacts),
            "bgbb": {
                "period_days": int(period_days),
                "fit": fit,
                "n_future_periods": max(1, int(np.ceil(float(split.horizon_days) / float(period_days)))),
            },
        },
    )

    truth_df = build_holdout_truth(split.holdout_txn, split.customer_universe)
    result_df = _merge_outputs(base_df, layer_output.data, segment_output.data, forecast_output.data)
    diagnostics = _build_diagnostics(txn, split, base_df, truth_df, layer_output, segment_output, forecast_output)
    diagnostics["routing"] = {
        "selected_model": "discrete_time_bgbb",
        "period_days": int(period_days),
        "interpretation": "BG/BB replaces the continuous-time order model when repeat behavior is better represented as binary incidence over regular opportunities.",
    }

    run = RunResult(
        spec=RunSpec(name=name, segmentation_strategy=spec.segmentation_strategy, forecast_mode=f"discrete_time_bgbb_{int(period_days)}d"),
        result_df=result_df,
        layer_output=layer_output,
        segment_output=segment_output,
        forecast_output=forecast_output,
        truth_df=truth_df,
        diagnostics=diagnostics,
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
        diagnostics=diagnostics,
    )


def _build_bgbb_histories(
    calib_txn_df: pd.DataFrame,
    base_df: pd.DataFrame,
    calib_end: pd.Timestamp,
    period_days: int,
) -> pd.DataFrame:
    if period_days <= 0:
        raise ValueError("period_days must be positive")

    eligible = base_df.loc[
        base_df["origin_quality"].isin({"observed_true_first_purchase", "provided_true_first_purchase", "observed_after_washout"})
        & (~base_df["possible_left_censored"].astype(bool)),
        ["customer_id", "origin_time"],
    ].copy()
    if eligible.empty:
        return pd.DataFrame(columns=["customer_id", "x_periods", "tx_period", "n_periods"])

    merged = calib_txn_df.merge(eligible, on="customer_id", how="inner", validate="many_to_one")
    merged["order_time"] = pd.to_datetime(merged["order_time"])
    merged["origin_time"] = pd.to_datetime(merged["origin_time"])
    merged["days_since_origin"] = (merged["order_time"] - merged["origin_time"]).dt.total_seconds() / 86_400.0
    merged = merged.loc[merged["days_since_origin"] > 0].copy()
    if merged.empty:
        base = eligible.copy()
        base["x_periods"] = 0
        base["tx_period"] = 0
        base["n_periods"] = np.floor((pd.Timestamp(calib_end) - pd.to_datetime(base["origin_time"])).dt.total_seconds() / 86_400.0 / float(period_days)).clip(lower=0).astype(int)
        return base.loc[:, ["customer_id", "x_periods", "tx_period", "n_periods"]]

    merged["period_index"] = np.ceil(merged["days_since_origin"] / float(period_days)).astype(int)
    period_counts = merged.groupby(["customer_id", "period_index"], sort=False).size().reset_index(name="orders_in_period")
    summary = period_counts.groupby("customer_id", sort=False).agg(
        x_periods=("period_index", "nunique"),
        tx_period=("period_index", "max"),
        max_orders_in_period=("orders_in_period", "max"),
    ).reset_index()

    result = eligible.merge(summary, on="customer_id", how="left", validate="one_to_one")
    result["x_periods"] = result["x_periods"].fillna(0).astype(int)
    result["tx_period"] = result["tx_period"].fillna(0).astype(int)
    result["n_periods"] = np.floor((pd.Timestamp(calib_end) - pd.to_datetime(result["origin_time"])).dt.total_seconds() / 86_400.0 / float(period_days)).clip(lower=0).astype(int)
    result["x_periods"] = np.minimum(result["x_periods"], result["n_periods"])
    result["tx_period"] = np.minimum(result["tx_period"], result["n_periods"])
    return result.loc[:, ["customer_id", "x_periods", "tx_period", "n_periods"]]


def _fit_bgbb(history_df: pd.DataFrame, period_days: int) -> _BGBBFit:
    if history_df.empty:
        return _BGBBFit(
            params=_BGBBParams(alpha=1.0, beta=1.0, gamma=2.0, delta=1.0),
            success=False,
            message="no origin-eligible customers for BG/BB fit",
            n_customers=0,
            n_patterns=0,
            period_days=int(period_days),
        )

    patterns = (
        history_df.loc[:, ["x_periods", "tx_period", "n_periods"]]
        .value_counts(sort=False)
        .rename("n_customers")
        .reset_index()
        .sort_values(["n_periods", "tx_period", "x_periods"], kind="mergesort")
        .reset_index(drop=True)
    )
    counts = patterns["n_customers"].to_numpy(dtype=float)
    x = patterns["x_periods"].to_numpy(dtype=int)
    tx = patterns["tx_period"].to_numpy(dtype=int)
    n = patterns["n_periods"].to_numpy(dtype=int)

    def objective(raw: np.ndarray) -> float:
        params = _unpack_params(raw)
        loglik = _bgbb_loglikelihood_by_pattern(x, tx, n, params)
        if not np.all(np.isfinite(loglik)):
            return 1e12
        return float(-(counts * loglik).sum())

    start = np.log(np.array([1.0, 3.0, 1.0, 1.0], dtype=float))
    result = minimize(objective, x0=start, method="L-BFGS-B")
    params = _unpack_params(result.x if np.isfinite(result.fun) else start)
    return _BGBBFit(
        params=params,
        success=bool(result.success),
        message=str(result.message),
        n_customers=int(history_df.shape[0]),
        n_patterns=int(patterns.shape[0]),
        period_days=int(period_days),
    )


def _predict_bgbb_expected_orders(history_df: pd.DataFrame, params: _BGBBParams, n_future: int) -> np.ndarray:
    x = history_df["x_periods"].to_numpy(dtype=int)
    tx = history_df["tx_period"].to_numpy(dtype=int)
    n = history_df["n_periods"].to_numpy(dtype=int)
    log_l = _bgbb_loglikelihood_by_pattern(x, tx, n, params)
    log_purchase = betaln(params.alpha + x + 1.0, params.beta + n - x) - betaln(params.alpha, params.beta)
    log_survival_gap = _log_beta_difference(params.gamma - 1.0, params.delta + n, params.delta + n + n_future)
    expected = np.exp(log_purchase + log_survival_gap - log_l - betaln(params.gamma, params.delta))
    return np.nan_to_num(expected, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0)


def _bgbb_loglikelihood_by_pattern(x: np.ndarray, tx: np.ndarray, n: np.ndarray, params: _BGBBParams) -> np.ndarray:
    x = np.asarray(x, dtype=int)
    tx = np.asarray(tx, dtype=int)
    n = np.asarray(n, dtype=int)

    log_first = (
        betaln(params.alpha + x, params.beta + n - x)
        - betaln(params.alpha, params.beta)
        + betaln(params.gamma, params.delta + n)
        - betaln(params.gamma, params.delta)
    )
    out = np.empty(len(x), dtype=float)
    for idx in range(len(x)):
        terms = [log_first[idx]]
        horizon = int(n[idx] - tx[idx])
        for i in range(max(horizon, 0)):
            terms.append(
                betaln(params.alpha + x[idx], params.beta + tx[idx] - x[idx] + i)
                - betaln(params.alpha, params.beta)
                + betaln(params.gamma + 1.0, params.delta + tx[idx] + i)
                - betaln(params.gamma, params.delta)
            )
        out[idx] = logsumexp(terms)
    return out


def _log_beta_difference(alpha: float, beta_left: np.ndarray | float, beta_right: np.ndarray | float) -> np.ndarray:
    left = betaln(alpha, beta_left)
    right = betaln(alpha, beta_right)
    return left + np.log1p(-np.exp(right - left))


def _unpack_params(raw: np.ndarray) -> _BGBBParams:
    positive = np.exp(np.asarray(raw, dtype=float))
    return _BGBBParams(
        alpha=float(positive[0]),
        beta=float(positive[1]),
        gamma=float(1.0 + positive[2]),
        delta=float(positive[3]),
    )
