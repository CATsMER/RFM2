from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from config import PipelineConfig
from contracts import (
    BGNBD_ELIGIBLE_ORIGIN_QUALITIES,
    FORECAST_COLS,
    LAYER_COLS,
    SEGMENT_COLS,
    PlotPayload,
    RunResult,
    RunSpec,
    assert_schema,
)
from diagnostics import build_dataset_diagnostics
from evaluation import build_experiment_report, compare_runs, evaluate_run
from forecasting import Forecaster
from layering import LayerAssigner
from preprocessing import (
    build_customer_base,
    build_holdout_truth,
    prepare_transactions,
    split_transactions,
)
from segmentation import Segmenter


class CustomerValuePipeline:
    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.spec_: RunSpec | None = None
        self.layer_assigner_: LayerAssigner | None = None
        self.segmenter_: Segmenter | None = None
        self.forecaster_: Forecaster | None = None

    def fit(self, raw_txn_df: pd.DataFrame, spec: RunSpec) -> "CustomerValuePipeline":
        txn, split, base_df = self._prepare_base(raw_txn_df)

        layer_assigner = LayerAssigner(self.cfg.layering)
        layer_output = layer_assigner.fit_transform(base_df)

        segmenter = Segmenter(self.cfg.segmentation)
        segmenter.fit(base_df, layer_output.data, spec)

        calibration_artifact = self._fit_forecast_validation_calibration(txn, split, spec)
        forecaster = Forecaster(self.cfg.forecasting)
        forecaster.fit(base_df, layer_output.data, spec, calibration_artifact=calibration_artifact)

        self.spec_ = spec
        self.layer_assigner_ = layer_assigner
        self.segmenter_ = segmenter
        self.forecaster_ = forecaster
        self._last_fit_base_df = base_df
        self._last_fit_split = split
        self._last_fit_txn = txn
        return self

    def predict(self, raw_txn_df: pd.DataFrame) -> RunResult:
        if self.spec_ is None or self.layer_assigner_ is None or self.segmenter_ is None or self.forecaster_ is None:
            raise RuntimeError("CustomerValuePipeline must be fitted before predict")

        txn, split, base_df = self._prepare_base(raw_txn_df)
        layer_output = self.layer_assigner_.transform(base_df)
        segment_output = self.segmenter_.transform(base_df, layer_output.data)
        forecast_output = self.forecaster_.predict(base_df, layer_output.data, split.horizon_days)
        truth_df = build_holdout_truth(split.holdout_txn, split.customer_universe)
        result_df = _merge_outputs(base_df, layer_output.data, segment_output.data, forecast_output.data)
        diagnostics = _build_diagnostics(txn, split, base_df, truth_df, layer_output, segment_output, forecast_output)

        run = RunResult(
            spec=self.spec_,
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

    def fit_predict(self, raw_txn_df: pd.DataFrame, spec: RunSpec) -> RunResult:
        self.fit(raw_txn_df, spec)
        return self.predict(raw_txn_df)

    def run_standard_suite(self, raw_txn_df: pd.DataFrame) -> list[RunResult]:
        specs = [
            RunSpec(name="rfm_global", segmentation_strategy="rfm_baseline", forecast_mode="global"),
            RunSpec(name="rfm_stratified", segmentation_strategy="rfm_baseline", forecast_mode="stratified"),
            RunSpec(name="hybrid_global", segmentation_strategy="hybrid_rfmc", forecast_mode="global"),
            RunSpec(name="hybrid_stratified", segmentation_strategy="hybrid_rfmc", forecast_mode="stratified"),
        ]
        return [CustomerValuePipeline(self.cfg).fit_predict(raw_txn_df, spec) for spec in specs]

    def fit_evaluate(self, raw_txn_df: pd.DataFrame, specs: list[RunSpec] | None = None) -> dict[str, Any]:
        if specs is None:
            runs = self.run_standard_suite(raw_txn_df)
        else:
            runs = [CustomerValuePipeline(self.cfg).fit_predict(raw_txn_df, spec) for spec in specs]
        return {
            "runs": runs,
            "comparison": compare_runs(runs),
            "report": build_experiment_report(runs),
        }

    def _prepare_base(self, raw_txn_df: pd.DataFrame) -> tuple[pd.DataFrame, Any, pd.DataFrame]:
        txn = prepare_transactions(raw_txn_df, self.cfg.preprocessing)
        split = split_transactions(txn, self.cfg.window)
        base_df = build_customer_base(
            split.calib_txn,
            split.calib_end,
            self.cfg.preprocessing.eps,
            window_cfg=self.cfg.window,
            calib_start=split.calib_start,
        )
        return txn, split, base_df

    def _fit_forecast_validation_calibration(self, txn: pd.DataFrame, split: Any, spec: RunSpec) -> dict[str, Any]:
        forecast_cfg = self.cfg.forecasting
        if not forecast_cfg.enable_validation_calibration:
            return _disabled_validation_calibration("disabled_by_config")

        span_days = int((pd.Timestamp(split.calib_end) - pd.Timestamp(split.calib_start)).days)
        validation_days = min(
            int(split.horizon_days),
            max(14, int(round(span_days * float(forecast_cfg.validation_calibration_fraction)))),
        )
        inner_calib_end = pd.Timestamp(split.calib_end) - pd.Timedelta(days=validation_days)
        if validation_days <= 0 or inner_calib_end <= pd.Timestamp(split.calib_start):
            return _disabled_validation_calibration("calibration_window_too_short")

        inner_window = replace(self.cfg.window, calib_end=inner_calib_end, horizon_days=validation_days)
        try:
            inner_split = split_transactions(txn, inner_window)
            inner_base = build_customer_base(
                inner_split.calib_txn,
                inner_split.calib_end,
                self.cfg.preprocessing.eps,
                window_cfg=inner_window,
                calib_start=inner_split.calib_start,
            )
        except ValueError as exc:
            return _disabled_validation_calibration(f"inner_window_unusable:{exc}")

        if len(inner_base) < forecast_cfg.min_validation_customers_for_calibration:
            return _disabled_validation_calibration("too_few_validation_customers")

        inner_layer = LayerAssigner(self.cfg.layering).fit_transform(inner_base)
        inner_truth = build_holdout_truth(inner_split.holdout_txn, inner_split.customer_universe)
        inner_forecast = (
            Forecaster(forecast_cfg)
            .fit(inner_base, inner_layer.data, spec, calibration_artifact=_disabled_validation_calibration("inner_fit"))
            .predict(inner_base, inner_layer.data, validation_days)
        )
        joined = (
            inner_forecast.data.merge(inner_truth, on="customer_id", how="inner", validate="one_to_one")
            .merge(inner_layer.data[["customer_id", "layer"]], on="customer_id", how="inner", validate="one_to_one")
        )
        return _build_validation_calibration(joined, validation_days, forecast_cfg)


def _disabled_validation_calibration(reason: str) -> dict[str, Any]:
    return {
        "enabled": False,
        "reason": reason,
        "method": "none",
        "global": {"order_scale": 1.0, "amount_scale": 1.0},
        "layers": {},
    }


def _build_validation_calibration(joined: pd.DataFrame, validation_days: int, forecast_cfg: Any) -> dict[str, Any]:
    global_stats = _calibration_stats(joined, forecast_cfg)
    if not _calibration_stats_is_usable(global_stats, forecast_cfg.min_validation_actual_orders_for_calibration):
        return _disabled_validation_calibration("insufficient_validation_signal")

    layer_stats: dict[str, dict[str, Any]] = {}
    if forecast_cfg.validation_calibration_scope == "layer":
        for layer, layer_df in joined.groupby("layer", sort=False):
            stats = _calibration_stats(layer_df, forecast_cfg)
            if (
                int(stats["n_customers"]) >= forecast_cfg.min_validation_customers_per_layer
                and _calibration_stats_is_usable(stats, forecast_cfg.min_validation_actual_orders_for_calibration)
            ):
                layer_stats[str(layer)] = stats

    return {
        "enabled": True,
        "method": "inner_validation_ratio",
        "scope": forecast_cfg.validation_calibration_scope,
        "validation_horizon_days": int(validation_days),
        "clip_bounds": list(forecast_cfg.calibration_scale_clip),
        "global": global_stats,
        "layers": layer_stats,
    }


def _calibration_stats(df: pd.DataFrame, forecast_cfg: Any) -> dict[str, Any]:
    actual_orders = float(pd.to_numeric(df["actual_orders_h"], errors="coerce").fillna(0.0).sum())
    predicted_orders = float(pd.to_numeric(df["expected_orders_h"], errors="coerce").fillna(0.0).sum())
    actual_revenue = float(pd.to_numeric(df["actual_revenue_h"], errors="coerce").fillna(0.0).sum())
    predicted_revenue = float(pd.to_numeric(df["expected_revenue_h"], errors="coerce").fillna(0.0).sum())
    raw_order_scale = _safe_ratio(actual_orders, predicted_orders, forecast_cfg.eps)
    order_scale = _bounded_scale(actual_orders, predicted_orders, forecast_cfg) if forecast_cfg.calibrate_orders_with_validation else 1.0
    actual_aov = actual_revenue / actual_orders if actual_orders > forecast_cfg.eps else np.nan
    predicted_aov = predicted_revenue / predicted_orders if predicted_orders > forecast_cfg.eps else np.nan
    raw_amount_scale = _safe_ratio(actual_aov, predicted_aov, forecast_cfg.eps)
    amount_scale = _bounded_scale(actual_aov, predicted_aov, forecast_cfg) if forecast_cfg.calibrate_amounts_with_validation else 1.0
    return {
        "n_customers": int(len(df)),
        "actual_orders": actual_orders,
        "predicted_orders": predicted_orders,
        "actual_revenue": actual_revenue,
        "predicted_revenue": predicted_revenue,
        "raw_order_scale": raw_order_scale,
        "raw_amount_scale": raw_amount_scale,
        "order_scale": order_scale,
        "amount_scale": amount_scale,
    }


def _calibration_stats_is_usable(stats: dict[str, Any], min_actual_orders: int) -> bool:
    return (
        int(stats.get("n_customers", 0)) > 0
        and float(stats.get("actual_orders", 0.0)) >= float(min_actual_orders)
        and np.isfinite(float(stats.get("predicted_orders", np.nan)))
        and float(stats.get("predicted_orders", 0.0)) > 0.0
    )


def _bounded_scale(numerator: float, denominator: float, forecast_cfg: Any) -> float:
    ratio = _safe_ratio(numerator, denominator, forecast_cfg.eps)
    if not np.isfinite(ratio):
        return 1.0
    lo, hi = forecast_cfg.calibration_scale_clip
    return float(np.clip(ratio, float(lo), float(hi)))


def _safe_ratio(numerator: float, denominator: float, eps: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= eps:
        return float("nan")
    return float(numerator / denominator)


def run_from_dataframe(df: pd.DataFrame, spec: RunSpec, cfg: PipelineConfig) -> RunResult:
    return CustomerValuePipeline(cfg).fit_predict(df, spec)


def run_from_records(
    records: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    spec: RunSpec,
    cfg: PipelineConfig,
) -> RunResult:
    return run_from_dataframe(_records_to_dataframe(records), spec, cfg)


def to_frontend_response(run_result: RunResult) -> dict[str, Any]:
    return {
        "spec": asdict(run_result.spec),
        "result": _jsonable(run_result.result_df),
        "metrics": _jsonable(run_result.metrics),
        "diagnostics": _jsonable(run_result.diagnostics),
        "plots": {name: _jsonable(payload) for name, payload in build_plot_payloads(run_result).items()},
    }


def build_plot_payloads(run_result: RunResult) -> dict[str, PlotPayload]:
    result_df = run_result.result_df.copy()
    truth_df = run_result.truth_df.copy()
    joined = result_df.merge(truth_df, on="customer_id", how="inner", validate="one_to_one")

    layer_distribution = (
        result_df.groupby("layer", sort=False)
        .agg(n_customers=("customer_id", "size"))
        .reset_index()
    )
    layer_distribution["proportion"] = layer_distribution["n_customers"] / max(len(result_df), 1)

    segment_distribution = (
        result_df.groupby(["layer", "segment"], sort=False)
        .agg(n_customers=("customer_id", "size"))
        .reset_index()
    )
    segment_distribution["proportion"] = segment_distribution["n_customers"] / max(len(result_df), 1)

    forecast_vs_actual = joined.loc[
        :,
        [
            "customer_id",
            "expected_orders_h",
            "actual_orders_h",
            "expected_revenue_h",
            "actual_revenue_h",
            "layer",
            "segment",
        ],
    ]

    topk_lift = pd.DataFrame(run_result.metrics.get("topk_lift_curve", []))
    if topk_lift.empty:
        topk_lift = _compute_lift_curve(joined)

    segment_revenue_comparison = (
        joined.groupby(["layer", "segment"], sort=False)
        .agg(
            n_customers=("customer_id", "size"),
            expected_revenue_mean=("expected_revenue_h", "mean"),
            actual_revenue_mean=("actual_revenue_h", "mean"),
            expected_orders_mean=("expected_orders_h", "mean"),
            actual_orders_mean=("actual_orders_h", "mean"),
        )
        .reset_index()
    )

    return {
        "layer_distribution": PlotPayload(
            name="layer_distribution",
            chart_type="bar",
            data=layer_distribution.to_dict(orient="records"),
            x="layer",
            y="n_customers",
            metadata={"proportion_field": "proportion"},
        ),
        "segment_distribution": PlotPayload(
            name="segment_distribution",
            chart_type="bar",
            data=segment_distribution.to_dict(orient="records"),
            x="segment",
            y="n_customers",
            series="layer",
            metadata={"proportion_field": "proportion"},
        ),
        "forecast_vs_actual": PlotPayload(
            name="forecast_vs_actual",
            chart_type="scatter",
            data=forecast_vs_actual.to_dict(orient="records"),
            x="expected_revenue_h",
            y="actual_revenue_h",
            series="layer",
            metadata={"secondary_pairs": [["expected_orders_h", "actual_orders_h"]]},
        ),
        "topk_lift": PlotPayload(
            name="topk_lift",
            chart_type="line",
            data=topk_lift.to_dict(orient="records"),
            x="k",
            y="lift",
        ),
        "segment_revenue_comparison": PlotPayload(
            name="segment_revenue_comparison",
            chart_type="bar",
            data=segment_revenue_comparison.to_dict(orient="records"),
            x="segment",
            y="actual_revenue_mean",
            series="layer",
            metadata={"comparison_field": "expected_revenue_mean"},
        ),
    }


def _merge_outputs(
    base_df: pd.DataFrame,
    layer_df: pd.DataFrame,
    segment_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
) -> pd.DataFrame:
    origin_cols = [
        "customer_id",
        "origin_policy",
        "origin_quality",
        "possible_left_censored",
        "first_observed_order_time",
        "origin_time",
    ]
    assert_schema(base_df, origin_cols, "base_df", unique_customer=True)
    assert_schema(layer_df, LAYER_COLS, "layer_df", unique_customer=True)
    assert_schema(segment_df, SEGMENT_COLS, "segment_df", unique_customer=True)
    assert_schema(forecast_df, FORECAST_COLS, "forecast_df", unique_customer=True)

    result = base_df.loc[:, origin_cols].merge(layer_df, on="customer_id", how="inner", validate="one_to_one")
    result = result.merge(segment_df, on="customer_id", how="inner", validate="one_to_one")
    result = result.merge(forecast_df, on="customer_id", how="inner", validate="one_to_one")
    if len(result) != len(layer_df):
        raise ValueError("Final result merge lost customers")
    return result


def _build_diagnostics(
    txn: pd.DataFrame,
    split: Any,
    base_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    layer_output: Any,
    segment_output: Any,
    forecast_output: Any,
) -> dict[str, Any]:
    return {
        "split": {
            "calib_start": split.calib_start,
            "calib_end": split.calib_end,
            "holdout_end": split.holdout_end,
            "horizon_days": split.horizon_days,
            "n_calibration_transactions": len(split.calib_txn),
            "n_holdout_transactions": len(split.holdout_txn),
            "n_customers": len(split.customer_universe),
        },
        "dataset": build_dataset_diagnostics(txn, split, base_df, truth_df),
        "origin": _build_origin_diagnostics(base_df, layer_output.data),
        "layer": layer_output.diagnostics,
        "layer_thresholds": layer_output.thresholds,
        "segmentation": segment_output.diagnostics,
        "forecasting": forecast_output.diagnostics,
        "forecast_calibration": forecast_output.artifacts.get("calibration", _disabled_validation_calibration("not_available")),
    }


def _build_origin_diagnostics(base_df: pd.DataFrame, layer_df: pd.DataFrame) -> dict[str, Any]:
    eligible = base_df["origin_quality"].isin(BGNBD_ELIGIBLE_ORIGIN_QUALITIES) & (
        ~base_df["possible_left_censored"].astype(bool)
    )
    joined = base_df[["customer_id"]].merge(layer_df[["customer_id", "layer"]], on="customer_id", how="left")
    origin_policy = base_df["origin_policy"].dropna().astype(str)
    policy_value = origin_policy.iloc[0] if not origin_policy.empty and origin_policy.nunique() == 1 else "mixed"
    return {
        "origin_policy": policy_value,
        "n_customers_total": int(len(base_df)),
        "n_customers_by_origin_quality": base_df["origin_quality"].value_counts(dropna=False).to_dict(),
        "share_possible_left_censored": float(base_df["possible_left_censored"].astype(bool).mean()) if not base_df.empty else 0.0,
        "n_customers_used_for_bgnbd": int(eligible.sum()),
        "n_customers_excluded_from_bgnbd": int((~eligible).sum()),
        "n_customers_in_legacy_unknown": int((joined["layer"] == "legacy_unknown").sum()),
        "min_origin_time": base_df["origin_time"].min(),
        "max_origin_time": base_df["origin_time"].max(),
        "median_customer_age_days": float(base_df["A"].median()) if not base_df.empty else np.nan,
        "median_recency_days": float(base_df["R"].median()) if not base_df.empty else np.nan,
        "median_relative_recency": float(base_df["rho"].median()) if not base_df.empty else np.nan,
    }


def _records_to_dataframe(records: Sequence[Mapping[str, Any]] | Mapping[str, Any]) -> pd.DataFrame:
    if isinstance(records, Mapping):
        if "records" in records:
            return pd.DataFrame(records["records"])
        if "data" in records:
            return pd.DataFrame(records["data"])
        return pd.DataFrame(records)
    return pd.DataFrame(records)


def _jsonable(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return [_jsonable(record) for record in value.to_dict(orient="records")]
    if isinstance(value, pd.Series):
        return _jsonable(value.to_dict())
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    return value


def _compute_lift_curve(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    overall_mean = float(df["actual_revenue_h"].mean()) if not df.empty else 0.0
    for fraction in (0.05, 0.10, 0.20, 0.30, 0.50):
        if df.empty or overall_mean <= 0:
            lift = np.nan
        else:
            n_top = max(1, int(np.ceil(len(df) * fraction)))
            top_mean = float(df.nlargest(n_top, "expected_revenue_h")["actual_revenue_h"].mean())
            lift = top_mean / overall_mean
        rows.append({"k": fraction, "lift": lift})
    return pd.DataFrame(rows)
