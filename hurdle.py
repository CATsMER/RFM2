from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import PipelineConfig, WindowConfig
from contracts import FORECAST_COLS, ForecastOutput, LayerOutput, RunResult, RunSpec, SegmentOutput
from evaluation import evaluate_run
from preprocessing import build_customer_base, build_holdout_truth, prepare_transactions, split_transactions


@dataclass(frozen=True)
class _ConstantModel:
    value: float

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.full(len(x), self.value, dtype=float)


@dataclass(frozen=True)
class _HurdleArtifacts:
    repeat_model: Any
    order_model: Any
    revenue_model: Any
    feature_cols: list[str]
    validation_horizon_days: int
    n_train_customers: int
    n_train_repeat_customers: int
    repeat_rate: float
    fallback_conditional_orders: float
    fallback_conditional_revenue: float
    order_calibration_scale: float
    revenue_calibration_scale: float


def run_hurdle_from_dataframe(raw_txn_df: pd.DataFrame, cfg: PipelineConfig, name: str = "sparse_repeat_hurdle") -> RunResult:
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
    artifacts = _fit_hurdle_artifacts(txn, split.calib_start, split.calib_end, cfg)
    forecast_df = _predict_hurdle(base_df, split.horizon_days, artifacts)
    result_df = _build_hurdle_result(base_df, forecast_df)

    layer_output = LayerOutput(
        data=result_df.loc[:, ["customer_id", "layer", "layer_reason"]].copy(),
        thresholds={},
        diagnostics=pd.DataFrame(
            [{"layer": "sparse_repeat_hurdle", "n_customers": int(len(result_df)), "proportion": 1.0 if len(result_df) else 0.0}]
        ),
    )
    segment_output = SegmentOutput(
        data=result_df.loc[:, ["customer_id", "cluster_id", "segment", "segment_mode"]].copy(),
        diagnostics=pd.DataFrame(columns=["layer", "segment_mode", "is_clustered", "k_selected", "n_customers", "silhouette"]),
        artifacts={},
    )
    forecast_output = ForecastOutput(data=forecast_df, diagnostics=_hurdle_diagnostics(artifacts), artifacts=artifacts.__dict__)
    run = RunResult(
        spec=RunSpec(name=name, segmentation_strategy="hurdle", forecast_mode="sparse_repeat_hurdle"),
        result_df=result_df,
        layer_output=layer_output,
        segment_output=segment_output,
        forecast_output=forecast_output,
        truth_df=truth_df,
        diagnostics={"hurdle": {"name": name, "validation_horizon_days": artifacts.validation_horizon_days}},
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


def _fit_hurdle_artifacts(
    txn: pd.DataFrame,
    calib_start: pd.Timestamp,
    calib_end: pd.Timestamp,
    cfg: PipelineConfig,
) -> _HurdleArtifacts:
    span_days = max(1, int((pd.Timestamp(calib_end) - pd.Timestamp(calib_start)).days))
    validation_horizon = min(int(cfg.window.horizon_days), max(14, span_days // 5))
    inner_calib_end = pd.Timestamp(calib_end) - pd.Timedelta(days=validation_horizon)
    if inner_calib_end <= pd.Timestamp(calib_start):
        inner_calib_end = pd.Timestamp(calib_start) + pd.Timedelta(days=max(1, span_days // 2))
        validation_horizon = max(1, int((pd.Timestamp(calib_end) - inner_calib_end).days))

    inner_window = WindowConfig(
        calib_start=calib_start,
        calib_end=inner_calib_end,
        horizon_days=validation_horizon,
        origin_policy=cfg.window.origin_policy,
        origin_col=cfg.window.origin_col,
        washout_days=cfg.window.washout_days,
    )
    inner_split = split_transactions(txn, inner_window)
    inner_base = build_customer_base(
        inner_split.calib_txn,
        inner_split.calib_end,
        cfg.preprocessing.eps,
        window_cfg=inner_window,
        calib_start=inner_split.calib_start,
    )
    inner_truth = build_holdout_truth(inner_split.holdout_txn, inner_split.customer_universe)
    train = inner_base.merge(inner_truth, on="customer_id", how="inner", validate="one_to_one")
    x = _feature_matrix(train)
    y_repeat = (train["actual_orders_h"].astype(float) > 0).astype(int).to_numpy()
    n_repeat = int(y_repeat.sum())
    repeat_rate = float(y_repeat.mean()) if len(y_repeat) else 0.0

    if len(np.unique(y_repeat)) < 2:
        repeat_model: Any = _ConstantModel(repeat_rate)
    else:
        repeat_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
        )
        repeat_model.fit(x, y_repeat)

    positive = train.loc[y_repeat.astype(bool)].copy()
    fallback_conditional_orders = float(positive["actual_orders_h"].mean()) if not positive.empty else 1.0
    fallback_conditional_revenue = float(positive["actual_revenue_h"].mean()) if not positive.empty else _global_positive_aov(train)
    if len(positive) >= 10:
        x_pos = _feature_matrix(positive)
        order_model: Any = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        revenue_model: Any = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        order_model.fit(x_pos, np.log1p(positive["actual_orders_h"].astype(float).clip(lower=0.0)))
        revenue_model.fit(x_pos, np.log1p(positive["actual_revenue_h"].astype(float).clip(lower=0.0)))
    else:
        order_model = _ConstantModel(np.log1p(max(fallback_conditional_orders, 1.0)))
        revenue_model = _ConstantModel(np.log1p(max(fallback_conditional_revenue, 0.0)))

    p_train = _predict_repeat_probability(repeat_model, x)
    pred_orders_train = p_train * np.expm1(order_model.predict(x)).clip(min=1.0)
    pred_revenue_train = p_train * np.expm1(revenue_model.predict(x)).clip(min=0.0)
    order_scale = _calibration_scale(float(train["actual_orders_h"].sum()), float(pred_orders_train.sum()))
    revenue_scale = _calibration_scale(float(train["actual_revenue_h"].sum()), float(pred_revenue_train.sum()))

    return _HurdleArtifacts(
        repeat_model=repeat_model,
        order_model=order_model,
        revenue_model=revenue_model,
        feature_cols=list(x.columns),
        validation_horizon_days=int(validation_horizon),
        n_train_customers=int(len(train)),
        n_train_repeat_customers=n_repeat,
        repeat_rate=repeat_rate,
        fallback_conditional_orders=max(fallback_conditional_orders, 1.0),
        fallback_conditional_revenue=max(fallback_conditional_revenue, 0.0),
        order_calibration_scale=order_scale,
        revenue_calibration_scale=revenue_scale,
    )


def _predict_hurdle(base_df: pd.DataFrame, horizon_days: int, artifacts: _HurdleArtifacts) -> pd.DataFrame:
    x = _feature_matrix(base_df).loc[:, artifacts.feature_cols]
    repeat_probability = _predict_repeat_probability(artifacts.repeat_model, x)

    conditional_orders = np.expm1(artifacts.order_model.predict(x)).clip(min=1.0)
    conditional_revenue = np.expm1(artifacts.revenue_model.predict(x)).clip(min=0.0)
    horizon_scale = float(horizon_days) / max(float(artifacts.validation_horizon_days), 1.0)
    repeat_probability_h = 1.0 - np.power(1.0 - repeat_probability, horizon_scale)
    expected_orders = repeat_probability * conditional_orders * horizon_scale * artifacts.order_calibration_scale
    expected_revenue = repeat_probability * conditional_revenue * horizon_scale * artifacts.revenue_calibration_scale
    expected_amount = np.divide(
        expected_revenue,
        np.maximum(expected_orders, 1e-8),
        out=np.zeros_like(expected_revenue, dtype=float),
        where=expected_orders > 1e-8,
    )

    forecast = pd.DataFrame(
        {
            "customer_id": base_df["customer_id"].to_numpy(),
            "expected_orders_h": np.nan_to_num(expected_orders, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0),
            "expected_avg_order_amount": np.nan_to_num(expected_amount, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0),
            "expected_revenue_h": np.nan_to_num(expected_revenue, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0),
            "order_model_source": "Hurdle:repeat_probability_x_conditional_orders",
            "amount_model_source": "Hurdle:conditional_revenue",
            "expected_repeat_probability_h": np.nan_to_num(repeat_probability_h, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0),
        }
    )
    return forecast.loc[:, [*FORECAST_COLS, "expected_repeat_probability_h"]]


def _predict_repeat_probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    if isinstance(model, _ConstantModel):
        probability = model.predict(x)
    else:
        probability = model.predict_proba(x)[:, 1]
    return np.nan_to_num(probability, nan=0.0, posinf=1.0, neginf=0.0).clip(0.0, 1.0)


def _calibration_scale(actual_total: float, predicted_total: float) -> float:
    if actual_total <= 0.0:
        return 1.0
    if predicted_total <= 1e-8 or not np.isfinite(predicted_total):
        return 1.0
    return float(np.clip(actual_total / predicted_total, 0.05, 20.0))


def _build_hurdle_result(base_df: pd.DataFrame, forecast_df: pd.DataFrame) -> pd.DataFrame:
    origin_cols = [
        "customer_id",
        "origin_policy",
        "origin_quality",
        "possible_left_censored",
        "first_observed_order_time",
        "origin_time",
    ]
    result = base_df.loc[:, origin_cols].copy()
    result["layer"] = "sparse_repeat_hurdle"
    result["layer_reason"] = "routed to sparse-repeat hurdle model"
    result["cluster_id"] = 1
    result["segment"] = "sparse_repeat_hurdle"
    result["segment_mode"] = "hurdle"
    return result.merge(forecast_df, on="customer_id", how="inner", validate="one_to_one")


def _feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=df.index)
    features["log_F"] = np.log1p(pd.to_numeric(df["F"], errors="coerce").fillna(0.0).clip(lower=0.0))
    features["log_M"] = np.log1p(pd.to_numeric(df["M"], errors="coerce").fillna(0.0).clip(lower=0.0))
    features["log_A"] = np.log1p(pd.to_numeric(df["A"], errors="coerce").fillna(0.0).clip(lower=0.0))
    features["log_R"] = np.log1p(pd.to_numeric(df["R"], errors="coerce").fillna(0.0).clip(lower=0.0))
    features["rho"] = pd.to_numeric(df["rho"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=10.0)
    features["log_avg_order_amount"] = np.log1p(pd.to_numeric(df["avg_order_amount"], errors="coerce").fillna(0.0).clip(lower=0.0))
    features["C"] = pd.to_numeric(df["C"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)
    features["log_x"] = np.log1p(pd.to_numeric(df["x"], errors="coerce").fillna(0.0).clip(lower=0.0))
    features["relative_tx"] = (
        pd.to_numeric(df["tx"], errors="coerce").fillna(0.0).clip(lower=0.0)
        / np.maximum(pd.to_numeric(df["T"], errors="coerce").fillna(0.0).clip(lower=0.0), 1.0)
    ).clip(lower=0.0, upper=1.0)
    return features.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def _global_positive_aov(df: pd.DataFrame) -> float:
    orders = pd.to_numeric(df["F"], errors="coerce").fillna(0.0).clip(lower=0.0)
    revenue = pd.to_numeric(df["M"], errors="coerce").fillna(0.0).clip(lower=0.0)
    total_orders = float(orders.sum())
    return float(revenue.sum() / total_orders) if total_orders > 0 else 0.0


def _hurdle_diagnostics(artifacts: _HurdleArtifacts) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "component": "HurdleRepeatClassifier",
                "n_customers": artifacts.n_train_customers,
                "n_repeat_customers": artifacts.n_train_repeat_customers,
                "repeat_rate": artifacts.repeat_rate,
                "validation_horizon_days": artifacts.validation_horizon_days,
            },
            {
                "component": "HurdleConditionalRegressors",
                "n_customers": artifacts.n_train_customers,
                "n_repeat_customers": artifacts.n_train_repeat_customers,
                "fallback_conditional_orders": artifacts.fallback_conditional_orders,
                "fallback_conditional_revenue": artifacts.fallback_conditional_revenue,
                "order_calibration_scale": artifacts.order_calibration_scale,
                "revenue_calibration_scale": artifacts.revenue_calibration_scale,
            },
        ]
    )
