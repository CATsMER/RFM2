from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from baselines import run_baseline_from_dataframe
from config import ForecastingConfig, LayeringConfig, PipelineConfig, SegmentationConfig, WindowConfig
from contracts import RunSpec
from pipeline import CustomerValuePipeline
from routed import run_routed_analysis_from_dataframe

from experiments.screening_loaders import DatasetUnavailable
from experiments.screening_specs import DatasetSpec

def run_pipeline_for_dataset(
    *,
    spec: DatasetSpec,
    raw: pd.DataFrame,
    out_dir: Path,
    horizon_days: int,
    washout_days: int,
    maxiter: int,
    include_baselines: bool = True,
    include_routed_analysis: bool = True,
) -> list[dict[str, object]]:
    calib_end, adjusted_horizon = infer_window(raw, preferred_horizon_days=horizon_days)
    specs = [
        (
            "cohort_first_observed",
            PipelineConfig(
                window=WindowConfig(calib_end=calib_end, horizon_days=adjusted_horizon),
                segmentation=SegmentationConfig(min_customers_to_cluster=120, min_cluster_size=30),
                forecasting=ForecastingConfig(min_customers_per_layer_bg=120, min_repeat_customers_per_layer_gg=40, maxiter=maxiter),
            ),
        ),
        (
            f"observed_with_washout_{washout_days}d",
            PipelineConfig(
                window=WindowConfig(
                    calib_end=calib_end,
                    horizon_days=adjusted_horizon,
                    origin_policy="observed_with_washout",
                    washout_days=washout_days,
                ),
                layering=LayeringConfig(left_censored_handling="legacy_unknown"),
                segmentation=SegmentationConfig(min_customers_to_cluster=120, min_cluster_size=30),
                forecasting=ForecastingConfig(min_customers_per_layer_bg=120, min_repeat_customers_per_layer_gg=40, maxiter=maxiter),
            ),
        ),
    ]
    run_spec = RunSpec(name=f"{spec.key}_hybrid_stratified", segmentation_strategy="hybrid_rfmc", forecast_mode="stratified")
    rows: list[dict[str, object]] = []
    for label, cfg in specs:
        print(f"running {spec.key}/{label} ...", flush=True)
        run = CustomerValuePipeline(cfg).fit_predict(raw, run_spec)
        run.result_df.to_csv(out_dir / f"{label}_result.csv", index=False)
        run.truth_df.to_csv(out_dir / f"{label}_truth.csv", index=False)
        run.forecast_output.diagnostics.to_csv(out_dir / f"{label}_forecast_diagnostics.csv", index=False)
        (out_dir / f"{label}_diagnostics.json").write_text(json.dumps(_jsonable(run.diagnostics), ensure_ascii=False, indent=2), encoding="utf-8")
        rows.append(
            _summary_row(
                spec=spec,
                run_label=label,
                calib_end=calib_end,
                horizon_days=adjusted_horizon,
                n_raw_orders=int(len(raw)),
                model_family="bgnbd_gamma_gamma",
                model_name="hybrid_rfmc_stratified",
                diagnostics=run.diagnostics,
                metrics=run.metrics,
            )
        )
        if include_baselines:
            baseline_rows = []
            for baseline_name in ("zero", "global_average", "customer_historical_average"):
                baseline_run = run_baseline_from_dataframe(raw, cfg, baseline_name)  # type: ignore[arg-type]
                baseline_run.result_df.to_csv(out_dir / f"{label}_baseline_{baseline_name}_result.csv", index=False)
                baseline_rows.append(
                    _summary_row(
                        spec=spec,
                        run_label=label,
                        calib_end=calib_end,
                        horizon_days=adjusted_horizon,
                        n_raw_orders=int(len(raw)),
                        model_family="baseline",
                        model_name=baseline_name,
                        diagnostics=run.diagnostics,
                        metrics=baseline_run.metrics,
                    )
                )
            pd.DataFrame(baseline_rows).to_csv(out_dir / f"{label}_baseline_summary.csv", index=False)
            rows.extend(baseline_rows)
        if include_routed_analysis:
            routed_run = run_routed_analysis_from_dataframe(raw, cfg)
            routed_run.result_df.to_csv(out_dir / f"{label}_routed_result.csv", index=False)
            routed_run.forecast_output.diagnostics.to_csv(out_dir / f"{label}_routed_diagnostics.csv", index=False)
            routing = routed_run.diagnostics.get("routing", {}) if isinstance(routed_run.diagnostics.get("routing", {}), dict) else {}
            rows.append(
                _summary_row(
                    spec=spec,
                    run_label=label,
                    calib_end=calib_end,
                    horizon_days=adjusted_horizon,
                    n_raw_orders=int(len(raw)),
                    model_family="routed_analysis",
                    model_name=str(routing.get("selected_model", routed_run.spec.name)),
                    diagnostics=routed_run.diagnostics,
                    metrics=routed_run.metrics,
                )
            )
    pd.DataFrame(rows).to_csv(out_dir / "accuracy_summary.csv", index=False)
    return rows


def _summary_row(
    *,
    spec: DatasetSpec,
    run_label: str,
    calib_end: pd.Timestamp,
    horizon_days: int,
    n_raw_orders: int,
    model_family: str,
    model_name: str,
    diagnostics: dict[str, object],
    metrics: dict[str, object],
) -> dict[str, object]:
    origin = diagnostics.get("origin", {}) if isinstance(diagnostics.get("origin", {}), dict) else {}
    dataset_diag = diagnostics.get("dataset", {}) if isinstance(diagnostics.get("dataset", {}), dict) else {}
    repeat_diag = dataset_diag.get("repeat_purchase", {}) if isinstance(dataset_diag.get("repeat_purchase", {}), dict) else {}
    monetary_diag = dataset_diag.get("monetary", {}) if isinstance(dataset_diag.get("monetary", {}), dict) else {}
    route_diag = dataset_diag.get("recommended_route", {}) if isinstance(dataset_diag.get("recommended_route", {}), dict) else {}
    return {
        "dataset_key": spec.key,
        "dataset_name": spec.display_name,
        "run_label": run_label,
        "model_family": model_family,
        "model_name": model_name,
        "calib_end": pd.Timestamp(calib_end).date().isoformat(),
        "horizon_days": horizon_days,
        "n_raw_orders": n_raw_orders,
        "n_customers_total": origin.get("n_customers_total"),
        "share_possible_left_censored": origin.get("share_possible_left_censored"),
        "n_customers_used_for_bgnbd": origin.get("n_customers_used_for_bgnbd"),
        "n_customers_excluded_from_bgnbd": origin.get("n_customers_excluded_from_bgnbd"),
        "n_customers_in_legacy_unknown": origin.get("n_customers_in_legacy_unknown"),
        "recommended_route": route_diag.get("primary_route"),
        "route_flags": ";".join(route_diag.get("route_flags", [])),
        "repeat_customer_share": repeat_diag.get("repeat_customer_share"),
        "holdout_active_customer_share": repeat_diag.get("holdout_active_customer_share"),
        "aov_p99_p50_ratio": monetary_diag.get("aov_p99_p50_ratio"),
        "top_1pct_customer_revenue_share": monetary_diag.get("top_1pct_customer_revenue_share"),
        **_flat_metrics(metrics),
    }


def infer_window(raw: pd.DataFrame, *, preferred_horizon_days: int) -> tuple[pd.Timestamp, int]:
    dates = pd.to_datetime(raw["order_time"], errors="coerce").dropna()
    min_date = pd.Timestamp(dates.min())
    max_date = pd.Timestamp(dates.max())
    span_days = max(1, int((max_date - min_date).days))
    horizon = min(int(preferred_horizon_days), max(14, span_days // 5))
    calib_end = max_date - pd.Timedelta(days=horizon)
    return calib_end.normalize(), horizon


def _clean_screening_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.loc[:, ["customer_id", "order_time", "order_amount"]].copy()
    data["customer_id"] = data["customer_id"].astype(str)
    data["order_time"] = pd.to_datetime(data["order_time"], errors="coerce")
    data["order_amount"] = pd.to_numeric(data["order_amount"], errors="coerce")
    data = data.dropna(subset=["customer_id", "order_time", "order_amount"])
    data = data.loc[data["order_amount"] > 0].copy()
    data = data.sort_values(["order_time", "customer_id"], kind="mergesort").reset_index(drop=True)
    if data.empty:
        raise DatasetUnavailable("No positive transactions remained after normalization.")
    return data


def _limit_customers(raw: pd.DataFrame, limit: int) -> pd.DataFrame:
    customer_order = raw.groupby("customer_id", sort=False)["order_time"].min().sort_values(kind="mergesort")
    keep = set(customer_order.head(limit).index.astype(str))
    return raw.loc[raw["customer_id"].astype(str).isin(keep)].copy().reset_index(drop=True)

def _flat_metrics(metrics: dict[str, object]) -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in metrics.items():
        if isinstance(value, (str, int, float, np.integer, np.floating)) or value is None:
            flat[key] = value
    return flat

def _jsonable(value: object) -> object:
    if isinstance(value, pd.DataFrame):
        return [_jsonable(record) for record in value.to_dict(orient="records")]
    if isinstance(value, pd.Series):
        return _jsonable(value.to_dict())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return value
