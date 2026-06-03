from __future__ import annotations

from dataclasses import asdict, is_dataclass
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

        forecaster = Forecaster(self.cfg.forecasting)
        forecaster.fit(base_df, layer_output.data, spec)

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

        _, split, base_df = self._prepare_base(raw_txn_df)
        layer_output = self.layer_assigner_.transform(base_df)
        segment_output = self.segmenter_.transform(base_df, layer_output.data)
        forecast_output = self.forecaster_.predict(base_df, layer_output.data, split.horizon_days)
        truth_df = build_holdout_truth(split.holdout_txn, split.customer_universe)
        result_df = _merge_outputs(base_df, layer_output.data, segment_output.data, forecast_output.data)
        diagnostics = _build_diagnostics(split, base_df, layer_output, segment_output, forecast_output)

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
    split: Any,
    base_df: pd.DataFrame,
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
        "origin": _build_origin_diagnostics(base_df, layer_output.data),
        "layer": layer_output.diagnostics,
        "layer_thresholds": layer_output.thresholds,
        "segmentation": segment_output.diagnostics,
        "forecasting": forecast_output.diagnostics,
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
