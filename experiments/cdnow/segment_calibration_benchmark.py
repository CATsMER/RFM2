from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines import run_baseline_from_dataframe
from config import PipelineConfig
from contracts import ForecastOutput, RunResult, RunSpec
from evaluation import compare_runs, evaluate_run
from experiments.cdnow.common import DEFAULT_DATA_PATH, build_cdnow_config, load_cdnow
from experiments.reporting import as_float as _as_float, jsonable as _jsonable, to_markdown as _to_markdown
from pipeline import CustomerValuePipeline
from preprocessing import build_customer_base, prepare_transactions, split_transactions

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cdnow_segment_calibration_benchmark"

SUMMARY_METRICS = [
    "MAE_revenue",
    "RMSE_revenue",
    "predicted_actual_revenue_ratio",
    "Spearman_revenue",
    "Lift@10%",
    "RevenueCapture@10%",
    "RepeatAUC",
    "RepeatBrier",
    "segment_revenue_separation",
]

LOWER_IS_BETTER = {"MAE_revenue", "RMSE_revenue", "RepeatBrier"}
CLOSER_TO_ONE_IS_BETTER = {"predicted_actual_revenue_ratio"}

METHOD_METADATA: dict[str, dict[str, str]] = {
    "customer_historical_average": {
        "method_group": "simple_baseline",
        "method_label": "Customer historical average",
        "description": "Smoothed customer-level historical rate and average order value.",
    },
    "classic_bgnbd_gamma_gamma_global": {
        "method_group": "classic_method",
        "method_label": "Classic global BG/NBD + Gamma-Gamma",
        "description": "A single global BG/NBD order model and Gamma-Gamma monetary model.",
    },
    "rfm_layered_bgnbd_gamma_gamma": {
        "method_group": "classic_method",
        "method_label": "RFM layered BG/NBD + Gamma-Gamma",
        "description": "Lifecycle layers plus RFM segmentation, with stratified BG/NBD + Gamma-Gamma.",
    },
    "rfmc_layered_bgnbd_gamma_gamma": {
        "method_group": "project_method",
        "method_label": "RFMC layered BG/NBD + Gamma-Gamma",
        "description": "Lifecycle layers plus RFMC segmentation, with stratified BG/NBD + Gamma-Gamma.",
    },
    "rfm_segment_calibrated": {
        "method_group": "calibrated_ablation",
        "method_label": "RFM + segment revenue calibration",
        "description": "RFM layered forecast with inner-validation residual revenue scaling by segment.",
    },
    "rfmc_segment_calibrated": {
        "method_group": "project_method",
        "method_label": "RFMC + absolute segment revenue calibration",
        "description": "RFMC layered forecast with absolute inner-validation revenue scaling by segment.",
    },
    "rfm_relative_segment_calibrated": {
        "method_group": "calibrated_ablation",
        "method_label": "RFM + conservative relative segment calibration",
        "description": "RFM layered forecast with segment residual scaling relative to global validation bias.",
    },
    "rfmc_relative_segment_calibrated": {
        "method_group": "project_method",
        "method_label": "RFMC + conservative relative segment calibration",
        "description": "RFMC layered forecast with conservative segment residual scaling relative to global validation bias.",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test whether RFM/RFMC segments add forecasting value through segment-level validation calibration."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--calib-end", default="1997-12-31")
    parser.add_argument("--horizon-days", type=int, default=181)
    parser.add_argument("--min-segment-customers", type=int, default=80)
    parser.add_argument("--shrinkage-customers", type=float, default=160.0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    raw = load_cdnow(args.data)
    cfg = build_cdnow_config(args.calib_end, args.horizon_days)

    benchmark = run_benchmark(
        raw,
        cfg,
        min_segment_customers=args.min_segment_customers,
        shrinkage_customers=args.shrinkage_customers,
    )
    runs: list[RunResult] = benchmark["runs"]
    calibration_tables: dict[str, pd.DataFrame] = benchmark["calibration_tables"]

    comparison = _comparison_table(runs)
    slice_metrics = pd.concat([_slice_metrics(run) for run in runs], ignore_index=True)
    verdict = _build_verdict(comparison)
    context = _run_context(raw, cfg)

    comparison.to_csv(args.out / "method_comparison.csv", index=False)
    slice_metrics.to_csv(args.out / "slice_metrics.csv", index=False)
    for name, table in calibration_tables.items():
        table.to_csv(args.out / f"{name}_calibration_factors.csv", index=False)
    (args.out / "run_context.json").write_text(json.dumps(_jsonable(context), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "verdict.json").write_text(json.dumps(_jsonable(verdict), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "benchmark_report.md").write_text(_markdown_report(context, comparison, slice_metrics, verdict), encoding="utf-8")

    print("CDNOW segment calibration benchmark complete")
    print(f"outputs={args.out}")
    print(_console_summary(comparison, verdict))


def run_benchmark(
    raw: pd.DataFrame,
    cfg: PipelineConfig,
    *,
    min_segment_customers: int = 80,
    shrinkage_customers: float = 160.0,
) -> dict[str, Any]:
    runs: list[RunResult] = []
    calibration_tables: dict[str, pd.DataFrame] = {}

    print("running customer_historical_average ...", flush=True)
    runs.append(run_baseline_from_dataframe(raw, cfg, "customer_historical_average"))

    specs = {
        "classic_bgnbd_gamma_gamma_global": RunSpec(
            name="classic_bgnbd_gamma_gamma_global",
            segmentation_strategy="rfm_baseline",
            forecast_mode="global",
        ),
        "rfm_layered_bgnbd_gamma_gamma": RunSpec(
            name="rfm_layered_bgnbd_gamma_gamma",
            segmentation_strategy="rfm_baseline",
            forecast_mode="stratified",
        ),
        "rfmc_layered_bgnbd_gamma_gamma": RunSpec(
            name="rfmc_layered_bgnbd_gamma_gamma",
            segmentation_strategy="hybrid_rfmc",
            forecast_mode="stratified",
        ),
    }

    fitted_runs: dict[str, RunResult] = {}
    for name, spec in specs.items():
        print(f"running {name} ...", flush=True)
        run = CustomerValuePipeline(cfg).fit_predict(raw, spec)
        fitted_runs[name] = run
        runs.append(run)

    calibration_jobs = [
        ("rfm_segment_calibrated", specs["rfm_layered_bgnbd_gamma_gamma"], fitted_runs["rfm_layered_bgnbd_gamma_gamma"], "absolute", cfg.forecasting.calibration_scale_clip, shrinkage_customers),
        ("rfmc_segment_calibrated", specs["rfmc_layered_bgnbd_gamma_gamma"], fitted_runs["rfmc_layered_bgnbd_gamma_gamma"], "absolute", cfg.forecasting.calibration_scale_clip, shrinkage_customers),
        ("rfm_relative_segment_calibrated", specs["rfm_layered_bgnbd_gamma_gamma"], fitted_runs["rfm_layered_bgnbd_gamma_gamma"], "relative", (0.50, 2.00), max(shrinkage_customers, 1000.0)),
        ("rfmc_relative_segment_calibrated", specs["rfmc_layered_bgnbd_gamma_gamma"], fitted_runs["rfmc_layered_bgnbd_gamma_gamma"], "relative", (0.50, 2.00), max(shrinkage_customers, 1000.0)),
    ]
    for calibrated_name, spec, final_run, calibration_mode, clip_bounds, job_shrinkage in calibration_jobs:
        print(f"running {calibrated_name} inner validation calibration ...", flush=True)
        calibrated_run, factors = run_segment_calibrated_forecast(
            raw,
            cfg,
            spec,
            final_run=final_run,
            calibrated_name=calibrated_name,
            group_col="segment",
            min_group_customers=min_segment_customers,
            shrinkage_customers=job_shrinkage,
            calibration_mode=calibration_mode,
            clip_bounds=clip_bounds,
        )
        runs.append(calibrated_run)
        calibration_tables[calibrated_name] = factors

    return {"runs": runs, "calibration_tables": calibration_tables}


def run_segment_calibrated_forecast(
    raw: pd.DataFrame,
    cfg: PipelineConfig,
    spec: RunSpec,
    *,
    final_run: RunResult,
    calibrated_name: str,
    group_col: str = "segment",
    min_group_customers: int = 80,
    shrinkage_customers: float = 160.0,
    calibration_mode: str = "absolute",
    clip_bounds: tuple[float, float] | None = None,
) -> tuple[RunResult, pd.DataFrame]:
    inner_cfg = _inner_validation_config(raw, cfg)
    inner_run = CustomerValuePipeline(inner_cfg).fit_predict(raw, spec)
    factors = _fit_group_revenue_calibration(
        inner_run,
        group_col=group_col,
        min_group_customers=min_group_customers,
        shrinkage_customers=shrinkage_customers,
        clip_bounds=clip_bounds or cfg.forecasting.calibration_scale_clip,
        calibration_mode=calibration_mode,
    )
    calibrated_run = _apply_group_revenue_calibration(final_run, calibrated_name, factors, group_col=group_col)
    return calibrated_run, factors


def _inner_validation_config(raw: pd.DataFrame, cfg: PipelineConfig) -> PipelineConfig:
    txn = prepare_transactions(raw, cfg.preprocessing)
    split = split_transactions(txn, cfg.window)
    span_days = int((pd.Timestamp(split.calib_end) - pd.Timestamp(split.calib_start)).days)
    validation_days = min(int(split.horizon_days), max(14, int(round(span_days * float(cfg.forecasting.validation_calibration_fraction)))))
    inner_calib_end = pd.Timestamp(split.calib_end) - pd.Timedelta(days=validation_days)
    if inner_calib_end <= pd.Timestamp(split.calib_start):
        raise ValueError("Calibration window is too short for segment calibration inner validation.")
    inner_window = replace(cfg.window, calib_end=inner_calib_end, horizon_days=validation_days)
    return replace(cfg, window=inner_window)


def _fit_group_revenue_calibration(
    run: RunResult,
    *,
    group_col: str,
    min_group_customers: int,
    shrinkage_customers: float,
    clip_bounds: tuple[float, float],
    calibration_mode: str,
) -> pd.DataFrame:
    joined = run.result_df.merge(run.truth_df, on="customer_id", how="inner", validate="one_to_one")
    eps = 1e-8
    total_predicted = float(joined["expected_revenue_h"].sum())
    total_actual = float(joined["actual_revenue_h"].sum())
    global_raw_scale = _safe_ratio(total_actual, total_predicted, eps)
    if calibration_mode not in {"absolute", "relative"}:
        raise ValueError("calibration_mode must be 'absolute' or 'relative'")
    global_scale = _bounded_scale(global_raw_scale, clip_bounds)
    fallback_scale = global_scale if calibration_mode == "absolute" else 1.0

    rows: list[dict[str, Any]] = [
        {
            group_col: "__GLOBAL__",
            "calibration_mode": calibration_mode,
            "n_customers": int(len(joined)),
            "predicted_revenue": total_predicted,
            "actual_revenue": total_actual,
            "raw_scale": global_raw_scale,
            "raw_relative_scale": 1.0,
            "calibration_scale": fallback_scale,
            "used": True,
            "fallback_reason": None,
        }
    ]

    for group, group_df in joined.groupby(group_col, sort=False):
        predicted = float(group_df["expected_revenue_h"].sum())
        actual = float(group_df["actual_revenue_h"].sum())
        raw_scale = _safe_ratio(actual, predicted, eps)
        n_customers = int(len(group_df))
        raw_relative_scale = _safe_ratio(raw_scale, global_raw_scale, eps)
        if calibration_mode == "absolute":
            target_scale = raw_scale
            shrink_center = global_scale
        else:
            target_scale = raw_relative_scale
            shrink_center = 1.0

        if n_customers < min_group_customers:
            scale = fallback_scale
            used = False
            fallback_reason = "too_few_customers"
        elif not np.isfinite(target_scale):
            scale = fallback_scale
            used = False
            fallback_reason = "invalid_scale"
        else:
            weight = n_customers / max(n_customers + float(shrinkage_customers), eps)
            scale = _bounded_scale((weight * target_scale) + ((1.0 - weight) * shrink_center), clip_bounds)
            used = True
            fallback_reason = None
        rows.append(
            {
                group_col: str(group),
                "calibration_mode": calibration_mode,
                "n_customers": n_customers,
                "predicted_revenue": predicted,
                "actual_revenue": actual,
                "raw_scale": raw_scale,
                "raw_relative_scale": raw_relative_scale,
                "calibration_scale": scale,
                "used": used,
                "fallback_reason": fallback_reason,
            }
        )
    return pd.DataFrame(rows)


def _apply_group_revenue_calibration(run: RunResult, calibrated_name: str, factors: pd.DataFrame, *, group_col: str) -> RunResult:
    factor_map = dict(zip(factors[group_col].astype(str), factors["calibration_scale"].astype(float), strict=False))
    global_scale = float(factor_map.get("__GLOBAL__", 1.0))

    result_df = run.result_df.copy()
    scale = result_df[group_col].astype(str).map(factor_map).fillna(global_scale).astype(float).to_numpy()
    result_df["expected_avg_order_amount"] = result_df["expected_avg_order_amount"].astype(float).to_numpy() * scale
    result_df["expected_revenue_h"] = result_df["expected_revenue_h"].astype(float).to_numpy() * scale
    result_df["amount_model_source"] = result_df["amount_model_source"].astype(str) + ":segment_revenue_calibrated"

    forecast_df = run.forecast_output.data.copy()
    forecast_df = forecast_df.drop(columns=["expected_avg_order_amount", "expected_revenue_h", "amount_model_source"]).merge(
        result_df[["customer_id", "expected_avg_order_amount", "expected_revenue_h", "amount_model_source"]],
        on="customer_id",
        how="inner",
        validate="one_to_one",
    )
    forecast_df = forecast_df.loc[:, run.forecast_output.data.columns]

    diagnostics = pd.concat(
        [
            run.forecast_output.diagnostics.copy(),
            pd.DataFrame(
                [
                    {
                        "model": "SegmentRevenueCalibration",
                        "scope": group_col,
                        "source": calibrated_name,
                        "success": True,
                        "message": "Post-hoc inner-validation residual revenue scaling by segment.",
                        "n_customers": int(len(result_df)),
                        "n_repeat_customers": int((run.truth_df["actual_orders_h"].astype(float) > 0).sum()),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    forecast_output = ForecastOutput(data=forecast_df, diagnostics=diagnostics, artifacts={**run.forecast_output.artifacts, "segment_calibration": factors})
    calibrated = RunResult(
        spec=RunSpec(name=calibrated_name, segmentation_strategy=run.spec.segmentation_strategy, forecast_mode=f"{run.spec.forecast_mode}_segment_calibrated"),
        result_df=result_df,
        layer_output=run.layer_output,
        segment_output=run.segment_output,
        forecast_output=forecast_output,
        truth_df=run.truth_df,
        diagnostics={**run.diagnostics, "segment_calibration": {"group_col": group_col, "global_scale": global_scale}},
    )
    return RunResult(
        spec=calibrated.spec,
        result_df=calibrated.result_df,
        layer_output=calibrated.layer_output,
        segment_output=calibrated.segment_output,
        forecast_output=calibrated.forecast_output,
        truth_df=calibrated.truth_df,
        metrics=evaluate_run(calibrated),
        diagnostics=calibrated.diagnostics,
    )


def _comparison_table(runs: list[RunResult]) -> pd.DataFrame:
    table = compare_runs(runs)
    for run in runs:
        meta = METHOD_METADATA.get(run.spec.name, {})
        for key, value in meta.items():
            table.loc[table["run_name"] == run.spec.name, key] = value
    front_cols = ["run_name", "method_group", "method_label", "description", "segmentation_strategy", "forecast_mode"]
    metric_cols = [col for col in SUMMARY_METRICS if col in table.columns]
    return table.loc[:, front_cols + metric_cols]


def _slice_metrics(run: RunResult) -> pd.DataFrame:
    joined = run.result_df.merge(run.truth_df, on="customer_id", how="inner", validate="one_to_one")
    joined["holdout_repeat_status"] = np.where(joined["actual_orders_h"].astype(float) > 0.0, "repeat_in_holdout", "no_holdout_order")
    frames = [
        _group_metrics(joined, run.spec.name, "all", pd.Series("all", index=joined.index)),
        _group_metrics(joined, run.spec.name, "layer", joined["layer"].astype(str)) if "layer" in joined else pd.DataFrame(),
        _group_metrics(joined, run.spec.name, "segment", joined["segment"].astype(str)) if "segment" in joined else pd.DataFrame(),
        _group_metrics(joined, run.spec.name, "holdout_repeat_status", joined["holdout_repeat_status"].astype(str)),
    ]
    return pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)


def _group_metrics(df: pd.DataFrame, run_name: str, group_type: str, groups: pd.Series) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    work = df.copy()
    work["__group__"] = groups.to_numpy()
    for group, group_df in work.groupby("__group__", sort=False):
        error = group_df["expected_revenue_h"].astype(float) - group_df["actual_revenue_h"].astype(float)
        rows.append(
            {
                "run_name": run_name,
                "group_type": group_type,
                "group": str(group),
                "n_customers": int(len(group_df)),
                "actual_revenue": float(group_df["actual_revenue_h"].sum()),
                "predicted_revenue": float(group_df["expected_revenue_h"].sum()),
                "predicted_actual_revenue_ratio": _safe_ratio(float(group_df["expected_revenue_h"].sum()), float(group_df["actual_revenue_h"].sum()), 1e-8),
                "MAE_revenue": float(np.mean(np.abs(error))) if len(group_df) else np.nan,
                "RMSE_revenue": float(np.sqrt(np.mean(np.square(error)))) if len(group_df) else np.nan,
                "Spearman_revenue": _spearman(group_df, "expected_revenue_h", "actual_revenue_h"),
            }
        )
    return pd.DataFrame(rows)


def _build_verdict(table: pd.DataFrame) -> dict[str, Any]:
    project = _row_by_name(table, "rfmc_relative_segment_calibrated")
    rfm_calibrated = _row_by_name(table, "rfm_relative_segment_calibrated")
    rfmc_uncalibrated = _row_by_name(table, "rfmc_layered_bgnbd_gamma_gamma")
    classic = _row_by_name(table, "classic_bgnbd_gamma_gamma_global")
    simple = _row_by_name(table, "customer_historical_average")

    checks: dict[str, Any] = {}
    for metric in SUMMARY_METRICS:
        if metric not in table.columns:
            continue
        checks[metric] = {
            "rfmc_relative_segment_calibrated": _as_float(project.get(metric)),
            "rfm_relative_segment_calibrated": _as_float(rfm_calibrated.get(metric)),
            "rfmc_uncalibrated": _as_float(rfmc_uncalibrated.get(metric)),
            "classic_global": _as_float(classic.get(metric)),
            "customer_historical_average": _as_float(simple.get(metric)),
            "rfmc_calibration_beats_uncalibrated": _beats(_as_float(project.get(metric)), _as_float(rfmc_uncalibrated.get(metric)), metric),
            "rfmc_calibration_beats_rfm_calibration": _beats(_as_float(project.get(metric)), _as_float(rfm_calibrated.get(metric)), metric),
            "rfmc_calibration_beats_classic": _beats(_as_float(project.get(metric)), _as_float(classic.get(metric)), metric),
            "rfmc_calibration_beats_simple": _beats(_as_float(project.get(metric)), _as_float(simple.get(metric)), metric),
            "best_overall": _best_row(table, metric)[0],
        }

    key_metrics = ["MAE_revenue", "RMSE_revenue", "Spearman_revenue", "Lift@10%", "RevenueCapture@10%"]
    verdict = {
        "primary_project_variant": "rfmc_relative_segment_calibrated",
        "metric_checks": checks,
        "beats_uncalibrated_on_key_metrics": _count_true(checks, key_metrics, "rfmc_calibration_beats_uncalibrated"),
        "beats_rfm_calibration_on_key_metrics": _count_true(checks, key_metrics, "rfmc_calibration_beats_rfm_calibration"),
        "beats_classic_on_key_metrics": _count_true(checks, key_metrics, "rfmc_calibration_beats_classic"),
        "beats_simple_on_key_metrics": _count_true(checks, key_metrics, "rfmc_calibration_beats_simple"),
    }
    verdict["interpretation"] = _interpretation(verdict)
    return verdict


def _interpretation(verdict: dict[str, Any]) -> str:
    uncal = verdict["beats_uncalibrated_on_key_metrics"]
    rfm = verdict["beats_rfm_calibration_on_key_metrics"]
    classic = verdict["beats_classic_on_key_metrics"]
    simple = verdict["beats_simple_on_key_metrics"]
    if uncal["true"] >= 3 and rfm["true"] >= 3:
        return (
            "Conservative relative segment calibration gives RFMC a measurable contribution: RFMC-calibrated forecasting improves over its uncalibrated version "
            f"on {uncal['true']}/{uncal['total']} key metrics and over RFM-calibrated forecasting on {rfm['true']}/{rfm['total']}. "
            "Because the calibration is relative to global validation bias, it changes segment ordering without blindly inflating the whole revenue scale."
        )
    if simple["true"] >= 3 and classic["true"] < 3:
        return (
            "Conservative RFMC segment calibration helps mainly against simple baselines, but it still does not consistently beat the classic global BG/NBD + Gamma-Gamma comparator. "
            "The defensible claim should emphasize robustness, diagnostics, interpretability, and high-value targeting rather than universal accuracy dominance."
        )
    return (
        "The calibration ablation is mixed. RFMC should currently be presented cautiously: useful for diagnostics and segment interpretation, "
        "but not yet proven as a consistently stronger forecasting driver on CDNOW."
    )


def _run_context(raw: pd.DataFrame, cfg: PipelineConfig) -> dict[str, Any]:
    txn = prepare_transactions(raw, cfg.preprocessing)
    split = split_transactions(txn, cfg.window)
    base = build_customer_base(
        split.calib_txn,
        split.calib_end,
        cfg.preprocessing.eps,
        window_cfg=cfg.window,
        calib_start=split.calib_start,
    )
    return {
        "dataset": "CDNOW",
        "raw_transactions": int(len(raw)),
        "calibration_customers": int(len(base)),
        "holdout_transactions": int(len(split.holdout_txn)),
        "calib_start": pd.Timestamp(split.calib_start).date().isoformat(),
        "calib_end": pd.Timestamp(split.calib_end).date().isoformat(),
        "holdout_end": pd.Timestamp(split.holdout_end).date().isoformat(),
        "horizon_days": int(split.horizon_days),
        "origin_policy": cfg.window.origin_policy,
    }


def _markdown_report(context: dict[str, Any], comparison: pd.DataFrame, slice_metrics: pd.DataFrame, verdict: dict[str, Any]) -> str:
    display_cols = ["method_group", "method_label", *SUMMARY_METRICS]
    top_slice = slice_metrics.loc[
        slice_metrics["group_type"].isin(["all", "layer", "holdout_repeat_status"]),
        ["run_name", "group_type", "group", "n_customers", "MAE_revenue", "RMSE_revenue", "predicted_actual_revenue_ratio", "Spearman_revenue"],
    ]
    lines = [
        "# CDNOW Segment Calibration Benchmark",
        "",
        "## Run context",
        "",
        f"- Dataset: {context['dataset']}",
        f"- Raw transactions: {context['raw_transactions']:,}",
        f"- Calibration customers: {context['calibration_customers']:,}",
        f"- Holdout transactions: {context['holdout_transactions']:,}",
        f"- Calibration window: {context['calib_start']} to {context['calib_end']}",
        f"- Holdout end: {context['holdout_end']}",
        f"- Forecast horizon: {context['horizon_days']} days",
        "",
        "## Method comparison",
        "",
        _to_markdown(comparison.loc[:, display_cols]),
        "",
        "## Verdict",
        "",
        verdict["interpretation"],
        "",
        "## Key metric checks for RFMC + segment calibration",
        "",
        _metric_checks_markdown(verdict),
        "",
        "## Slice metrics",
        "",
        _to_markdown(top_slice),
        "",
        "Generated files:",
        "",
        "- `method_comparison.csv`",
        "- `slice_metrics.csv`",
        "- `rfm_segment_calibrated_calibration_factors.csv`",
        "- `rfmc_segment_calibrated_calibration_factors.csv`",
        "- `rfm_relative_segment_calibrated_calibration_factors.csv`",
        "- `rfmc_relative_segment_calibrated_calibration_factors.csv`",
        "- `verdict.json`",
        "- `run_context.json`",
        "- `benchmark_report.md`",
        "",
    ]
    return "\n".join(lines)


def _metric_checks_markdown(verdict: dict[str, Any]) -> str:
    rows = []
    for metric, check in verdict["metric_checks"].items():
        rows.append({"metric": metric, **check})
    return _to_markdown(pd.DataFrame(rows))


def _console_summary(comparison: pd.DataFrame, verdict: dict[str, Any]) -> str:
    cols = ["method_label", "MAE_revenue", "RMSE_revenue", "Spearman_revenue", "Lift@10%", "RevenueCapture@10%"]
    return "\n".join([verdict["interpretation"], "", _to_markdown(comparison.loc[:, cols])])


def _best_row(table: pd.DataFrame, metric: str) -> tuple[str | None, float]:
    values = pd.to_numeric(table[metric], errors="coerce") if metric in table.columns else pd.Series(dtype=float)
    valid = values.dropna()
    if valid.empty:
        return None, float("nan")
    if metric in LOWER_IS_BETTER:
        idx = valid.idxmin()
    elif metric in CLOSER_TO_ONE_IS_BETTER:
        idx = (valid - 1.0).abs().idxmin()
    else:
        idx = valid.idxmax()
    return str(table.loc[idx, "run_name"]), float(values.loc[idx])


def _row_by_name(table: pd.DataFrame, run_name: str) -> pd.Series:
    rows = table.loc[table["run_name"].eq(run_name)]
    if rows.empty:
        return pd.Series(dtype=object)
    return rows.iloc[0]


def _beats(left: float, right: float, metric: str) -> bool | None:
    if not np.isfinite(left) or not np.isfinite(right):
        return None
    if metric in LOWER_IS_BETTER:
        return bool(left < right)
    if metric in CLOSER_TO_ONE_IS_BETTER:
        return bool(abs(left - 1.0) < abs(right - 1.0))
    return bool(left > right)


def _count_true(checks: dict[str, Any], metrics: list[str], key: str) -> dict[str, int]:
    selected = [checks[metric].get(key) for metric in metrics if metric in checks]
    return {"true": int(sum(value is True for value in selected)), "total": int(len(selected))}


def _safe_ratio(numerator: float, denominator: float, eps: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= eps:
        return float("nan")
    return float(numerator / denominator)


def _bounded_scale(value: float, clip_bounds: tuple[float, float]) -> float:
    if not np.isfinite(value):
        return 1.0
    lo, hi = clip_bounds
    return float(np.clip(value, float(lo), float(hi)))


def _spearman(df: pd.DataFrame, predicted_col: str, actual_col: str) -> float:
    if df.empty or len(df) < 2:
        return float("nan")
    values = df[[predicted_col, actual_col]].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 2 or values[predicted_col].nunique() < 2 or values[actual_col].nunique() < 2:
        return float("nan")
    corr = values[predicted_col].corr(values[actual_col], method="spearman")
    return float(corr) if np.isfinite(corr) else float("nan")


if __name__ == "__main__":
    main()
