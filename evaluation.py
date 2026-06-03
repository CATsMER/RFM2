from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from contracts import BGNBD_ELIGIBLE_ORIGIN_QUALITIES, FORECAST_COLS, SEGMENT_COLS, TRUTH_COLS, RunResult, assert_has_columns, assert_schema


def evaluate_run(run: RunResult) -> dict[str, Any]:
    joined = _join_prediction_truth(run)

    order_error = joined["expected_orders_h"] - joined["actual_orders_h"]
    revenue_error = joined["expected_revenue_h"] - joined["actual_revenue_h"]
    lift_curve = _lift_curve(joined)

    metrics: dict[str, Any] = {
        "run_name": run.spec.name,
        "segmentation_strategy": run.spec.segmentation_strategy,
        "forecast_mode": run.spec.forecast_mode,
        "MAE_orders": float(np.mean(np.abs(order_error))),
        "RMSE_orders": float(np.sqrt(np.mean(np.square(order_error)))),
        "MAE_revenue": float(np.mean(np.abs(revenue_error))),
        "RMSE_revenue": float(np.sqrt(np.mean(np.square(revenue_error)))),
        "Lift@10%": _lift_at(joined, 0.10),
        "Lift@20%": _lift_at(joined, 0.20),
        "topk_lift_curve": lift_curve,
        "silhouette": _weighted_silhouette(run.segment_output.diagnostics),
        "segment_revenue_separation": _segment_revenue_separation(joined),
        "segment_revenue_summary": _segment_revenue_summary(joined),
    }
    metrics.update(_strict_origin_metrics(joined))
    return metrics


def compare_runs(runs: list[RunResult]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run in runs:
        metrics = run.metrics if run.metrics else evaluate_run(run)
        rows.append(
            {
                "run_name": run.spec.name,
                "segmentation_strategy": run.spec.segmentation_strategy,
                "forecast_mode": run.spec.forecast_mode,
                "MAE_orders": metrics.get("MAE_orders"),
                "RMSE_orders": metrics.get("RMSE_orders"),
                "MAE_revenue": metrics.get("MAE_revenue"),
                "RMSE_revenue": metrics.get("RMSE_revenue"),
                "Lift@10%": metrics.get("Lift@10%"),
                "Lift@20%": metrics.get("Lift@20%"),
                "silhouette": metrics.get("silhouette"),
                "segment_revenue_separation": metrics.get("segment_revenue_separation"),
            }
        )
    return pd.DataFrame(rows)


def build_experiment_report(runs: list[RunResult]) -> dict[str, Any]:
    comparison = compare_runs(runs)
    report: dict[str, Any] = {"comparison": comparison}
    if comparison.empty:
        report["best_runs"] = {}
        report["forecast_mode_comparison"] = pd.DataFrame()
        report["segmentation_strategy_comparison"] = pd.DataFrame()
        return report

    lower_is_better = ["MAE_orders", "RMSE_orders", "MAE_revenue", "RMSE_revenue"]
    higher_is_better = ["Lift@10%", "Lift@20%", "silhouette", "segment_revenue_separation"]
    best_runs: dict[str, str | None] = {}

    for metric in lower_is_better:
        best_runs[metric] = _best_run_name(comparison, metric, ascending=True)
    for metric in higher_is_better:
        best_runs[metric] = _best_run_name(comparison, metric, ascending=False)

    forecast_metrics = ["MAE_orders", "RMSE_orders", "MAE_revenue", "RMSE_revenue", "Lift@10%"]
    segmentation_metrics = ["silhouette", "segment_revenue_separation"]
    report["best_runs"] = best_runs
    report["forecast_mode_comparison"] = _mean_by(comparison, ["segmentation_strategy", "forecast_mode"], forecast_metrics)
    report["segmentation_strategy_comparison"] = _mean_by(
        comparison,
        ["segmentation_strategy"],
        segmentation_metrics,
    )
    return report


def _join_prediction_truth(run: RunResult) -> pd.DataFrame:
    assert_has_columns(run.result_df, ["customer_id", "layer", *SEGMENT_COLS[1:], *FORECAST_COLS[1:]], "run.result_df")
    assert_schema(run.truth_df, TRUTH_COLS, "run.truth_df", unique_customer=True)
    joined = run.result_df.merge(run.truth_df, on="customer_id", how="inner", validate="one_to_one")
    if len(joined) != len(run.result_df):
        raise ValueError("truth_df must contain one row for every customer in result_df")
    return joined


def _strict_origin_metrics(df: pd.DataFrame) -> dict[str, float | int]:
    required = {"origin_quality", "possible_left_censored"}
    if not required.issubset(df.columns):
        return {}
    strict = df.loc[
        df["origin_quality"].isin(BGNBD_ELIGIBLE_ORIGIN_QUALITIES) & (~df["possible_left_censored"].astype(bool))
    ]
    if strict.empty:
        return {
            "n_eval_customers_strict_origin": 0,
            "MAE_orders_strict_origin": float("nan"),
            "RMSE_orders_strict_origin": float("nan"),
            "MAE_revenue_strict_origin": float("nan"),
            "RMSE_revenue_strict_origin": float("nan"),
            "Lift@10%_strict_origin": float("nan"),
            "Lift@20%_strict_origin": float("nan"),
        }
    order_error = strict["expected_orders_h"] - strict["actual_orders_h"]
    revenue_error = strict["expected_revenue_h"] - strict["actual_revenue_h"]
    return {
        "n_eval_customers_strict_origin": int(len(strict)),
        "MAE_orders_strict_origin": float(np.mean(np.abs(order_error))),
        "RMSE_orders_strict_origin": float(np.sqrt(np.mean(np.square(order_error)))),
        "MAE_revenue_strict_origin": float(np.mean(np.abs(revenue_error))),
        "RMSE_revenue_strict_origin": float(np.sqrt(np.mean(np.square(revenue_error)))),
        "Lift@10%_strict_origin": _lift_at(strict, 0.10),
        "Lift@20%_strict_origin": _lift_at(strict, 0.20),
    }


def _lift_at(df: pd.DataFrame, fraction: float) -> float:
    if df.empty:
        return float("nan")
    overall_mean = float(df["actual_revenue_h"].mean())
    if overall_mean <= 0.0:
        return float("nan")
    n_top = max(1, int(np.ceil(len(df) * fraction)))
    top_mean = float(df.nlargest(n_top, "expected_revenue_h")["actual_revenue_h"].mean())
    return top_mean / overall_mean


def _lift_curve(df: pd.DataFrame) -> list[dict[str, float]]:
    return [
        {"k": fraction, "lift": _lift_at(df, fraction)}
        for fraction in (0.05, 0.10, 0.20, 0.30, 0.50)
    ]


def _weighted_silhouette(diagnostics: pd.DataFrame) -> float:
    if diagnostics.empty or "silhouette" not in diagnostics.columns:
        return float("nan")
    valid = diagnostics.loc[diagnostics["silhouette"].notna() & np.isfinite(diagnostics["silhouette"])]
    if valid.empty:
        return float("nan")
    weights = valid["n_customers"].astype(float).clip(lower=0.0)
    if weights.sum() <= 0:
        return float("nan")
    return float(np.average(valid["silhouette"].astype(float), weights=weights))


def _segment_revenue_separation(df: pd.DataFrame) -> float:
    if df.empty or "segment" not in df.columns:
        return float("nan")
    overall_mean = float(df["actual_revenue_h"].mean())
    total_ss = float(np.square(df["actual_revenue_h"] - overall_mean).sum())
    if total_ss <= 0:
        return float("nan")
    grouped = df.groupby("segment", sort=False)["actual_revenue_h"].agg(["mean", "size"])
    between_ss = float((grouped["size"] * np.square(grouped["mean"] - overall_mean)).sum())
    return between_ss / total_ss


def _segment_revenue_summary(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty or "segment" not in df.columns:
        return []
    summary = (
        df.groupby(["layer", "segment"], sort=False)
        .agg(
            n_customers=("customer_id", "size"),
            actual_revenue_mean=("actual_revenue_h", "mean"),
            expected_revenue_mean=("expected_revenue_h", "mean"),
            actual_orders_mean=("actual_orders_h", "mean"),
        )
        .reset_index()
    )
    return summary.to_dict(orient="records")


def _best_run_name(df: pd.DataFrame, metric: str, *, ascending: bool) -> str | None:
    valid = df.loc[df[metric].notna()]
    if valid.empty:
        return None
    row = valid.sort_values(metric, ascending=ascending).iloc[0]
    return str(row["run_name"])


def _mean_by(df: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    available_metrics = [metric for metric in metrics if metric in df.columns]
    if not available_metrics:
        return pd.DataFrame(columns=keys)
    return df.groupby(keys, dropna=False, sort=False)[available_metrics].mean().reset_index()
