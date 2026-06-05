from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from contracts import BGNBD_ELIGIBLE_ORIGIN_QUALITIES, FORECAST_COLS, SEGMENT_COLS, TRUTH_COLS, RunResult, assert_has_columns, assert_schema


_TOPK_FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.50)


def evaluate_run(run: RunResult) -> dict[str, Any]:
    joined = _join_prediction_truth(run)

    lift_curve = _lift_curve(joined)
    capture_curve = _topk_revenue_capture_curve(joined)
    repeat_calibration_curve = _repeat_probability_calibration_curve(joined)
    metrics: dict[str, Any] = {
        "run_name": run.spec.name,
        "segmentation_strategy": run.spec.segmentation_strategy,
        "forecast_mode": run.spec.forecast_mode,
        **_forecast_error_metrics(joined),
        **_aggregate_calibration_metrics(joined),
        **_rank_quality_metrics(joined),
        **_repeat_classification_metrics(joined),
        "Lift@10%": _lift_at(joined, 0.10),
        "Lift@20%": _lift_at(joined, 0.20),
        "RevenueCapture@10%": _topk_revenue_capture_at(joined, 0.10),
        "RevenueCapture@20%": _topk_revenue_capture_at(joined, 0.20),
        "topk_lift_curve": lift_curve,
        "topk_revenue_capture_curve": capture_curve,
        "repeat_probability_calibration_curve": repeat_calibration_curve,
        "silhouette": _weighted_silhouette(run.segment_output.diagnostics),
        "segment_revenue_separation": _segment_revenue_separation(joined),
        "segment_revenue_summary": _segment_revenue_summary(joined),
    }
    metrics.update(_strict_origin_metrics(joined))
    return metrics


def compare_runs(runs: list[RunResult]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    summary_metrics = [
        "MAE_orders",
        "RMSE_orders",
        "MAE_revenue",
        "RMSE_revenue",
        "predicted_actual_orders_ratio",
        "predicted_actual_revenue_ratio",
        "orders_calibration_error",
        "revenue_calibration_error",
        "Spearman_orders",
        "Spearman_revenue",
        "RepeatAUC",
        "RepeatPRAUC",
        "RepeatBrier",
        "RepeatCalibrationMAE",
        "Lift@10%",
        "Lift@20%",
        "RevenueCapture@10%",
        "RevenueCapture@20%",
        "silhouette",
        "segment_revenue_separation",
    ]
    for run in runs:
        metrics = run.metrics if run.metrics else evaluate_run(run)
        row = {
            "run_name": run.spec.name,
            "segmentation_strategy": run.spec.segmentation_strategy,
            "forecast_mode": run.spec.forecast_mode,
        }
        row.update({metric: metrics.get(metric) for metric in summary_metrics})
        rows.append(row)
    return pd.DataFrame(rows)


def build_experiment_report(runs: list[RunResult]) -> dict[str, Any]:
    comparison = compare_runs(runs)
    report: dict[str, Any] = {"comparison": comparison}
    if comparison.empty:
        report["best_runs"] = {}
        report["forecast_mode_comparison"] = pd.DataFrame()
        report["segmentation_strategy_comparison"] = pd.DataFrame()
        return report

    lower_is_better = [
        "MAE_orders",
        "RMSE_orders",
        "MAE_revenue",
        "RMSE_revenue",
        "orders_calibration_error",
        "revenue_calibration_error",
        "RepeatBrier",
        "RepeatCalibrationMAE",
    ]
    higher_is_better = [
        "Lift@10%",
        "Lift@20%",
        "RevenueCapture@10%",
        "RevenueCapture@20%",
        "Spearman_orders",
        "Spearman_revenue",
        "RepeatAUC",
        "RepeatPRAUC",
        "silhouette",
        "segment_revenue_separation",
    ]
    best_runs: dict[str, str | None] = {}

    for metric in lower_is_better:
        best_runs[metric] = _best_run_name(comparison, metric, ascending=True)
    for metric in higher_is_better:
        best_runs[metric] = _best_run_name(comparison, metric, ascending=False)

    forecast_metrics = [
        "MAE_orders",
        "RMSE_orders",
        "MAE_revenue",
        "RMSE_revenue",
        "orders_calibration_error",
        "revenue_calibration_error",
        "Lift@10%",
        "RevenueCapture@10%",
        "Spearman_revenue",
        "RepeatBrier",
        "RepeatCalibrationMAE",
    ]
    segmentation_metrics = ["silhouette", "segment_revenue_separation", "RevenueCapture@10%"]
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


def _forecast_error_metrics(df: pd.DataFrame, suffix: str = "") -> dict[str, float]:
    if df.empty:
        return {
            f"MAE_orders{suffix}": float("nan"),
            f"RMSE_orders{suffix}": float("nan"),
            f"MAE_revenue{suffix}": float("nan"),
            f"RMSE_revenue{suffix}": float("nan"),
        }
    order_error = df["expected_orders_h"].astype(float) - df["actual_orders_h"].astype(float)
    revenue_error = df["expected_revenue_h"].astype(float) - df["actual_revenue_h"].astype(float)
    return {
        f"MAE_orders{suffix}": float(np.mean(np.abs(order_error))),
        f"RMSE_orders{suffix}": float(np.sqrt(np.mean(np.square(order_error)))),
        f"MAE_revenue{suffix}": float(np.mean(np.abs(revenue_error))),
        f"RMSE_revenue{suffix}": float(np.sqrt(np.mean(np.square(revenue_error)))),
    }


def _aggregate_calibration_metrics(df: pd.DataFrame, suffix: str = "") -> dict[str, float]:
    actual_orders = float(df["actual_orders_h"].sum()) if not df.empty else 0.0
    predicted_orders = float(df["expected_orders_h"].sum()) if not df.empty else 0.0
    actual_revenue = float(df["actual_revenue_h"].sum()) if not df.empty else 0.0
    predicted_revenue = float(df["expected_revenue_h"].sum()) if not df.empty else 0.0
    order_ratio = _safe_ratio(predicted_orders, actual_orders)
    revenue_ratio = _safe_ratio(predicted_revenue, actual_revenue)
    return {
        f"total_orders_actual{suffix}": actual_orders,
        f"total_orders_predicted{suffix}": predicted_orders,
        f"predicted_actual_orders_ratio{suffix}": order_ratio,
        f"orders_calibration_error{suffix}": abs(order_ratio - 1.0) if np.isfinite(order_ratio) else float("nan"),
        f"total_revenue_actual{suffix}": actual_revenue,
        f"total_revenue_predicted{suffix}": predicted_revenue,
        f"predicted_actual_revenue_ratio{suffix}": revenue_ratio,
        f"revenue_calibration_error{suffix}": abs(revenue_ratio - 1.0) if np.isfinite(revenue_ratio) else float("nan"),
    }


def _rank_quality_metrics(df: pd.DataFrame, suffix: str = "") -> dict[str, float]:
    return {
        f"Spearman_orders{suffix}": _spearman(df, "expected_orders_h", "actual_orders_h"),
        f"Spearman_revenue{suffix}": _spearman(df, "expected_revenue_h", "actual_revenue_h"),
    }


def _repeat_classification_metrics(df: pd.DataFrame, suffix: str = "") -> dict[str, float | int]:
    if df.empty:
        return {
            f"n_repeat_actual{suffix}": 0,
            f"repeat_purchase_rate{suffix}": float("nan"),
            f"RepeatAUC{suffix}": float("nan"),
            f"RepeatPRAUC{suffix}": float("nan"),
            f"RepeatBrier{suffix}": float("nan"),
            f"RepeatCalibrationMAE{suffix}": float("nan"),
        }

    y_true = (df["actual_orders_h"].astype(float) > 0).astype(int).to_numpy()
    y_score = df["expected_orders_h"].astype(float).to_numpy()
    y_prob = _repeat_probability_score(df)
    valid = np.isfinite(y_score) & np.isfinite(y_prob)
    y_true = y_true[valid]
    y_score = y_score[valid]
    y_prob = y_prob[valid]
    positives = int(y_true.sum())
    repeat_rate = float(positives / len(y_true)) if len(y_true) else float("nan")

    if len(y_true) == 0:
        auc = float("nan")
        pr_auc = float("nan")
        brier = float("nan")
    elif positives == 0 or positives == len(y_true):
        auc = float("nan")
        pr_auc = float("nan")
        brier = float(brier_score_loss(y_true, y_prob))
    else:
        auc = float(roc_auc_score(y_true, y_score))
        pr_auc = float(average_precision_score(y_true, y_score))
        brier = float(brier_score_loss(y_true, y_prob))

    return {
        f"n_repeat_actual{suffix}": positives,
        f"repeat_purchase_rate{suffix}": repeat_rate,
        f"RepeatAUC{suffix}": auc,
        f"RepeatPRAUC{suffix}": pr_auc,
        f"RepeatBrier{suffix}": brier,
        f"RepeatCalibrationMAE{suffix}": _repeat_calibration_mae(df),
    }


def _repeat_probability_score(df: pd.DataFrame) -> np.ndarray:
    if "expected_repeat_probability_h" in df.columns:
        raw = pd.to_numeric(df["expected_repeat_probability_h"], errors="coerce").to_numpy(dtype=float)
        return np.nan_to_num(raw, nan=np.nan, posinf=1.0, neginf=0.0).clip(0.0, 1.0)

    expected_orders = pd.to_numeric(df["expected_orders_h"], errors="coerce").to_numpy(dtype=float)
    expected_orders = np.nan_to_num(expected_orders, nan=np.nan, posinf=np.nan, neginf=np.nan)
    expected_orders = np.clip(expected_orders, 0.0, None)
    return 1.0 - np.exp(-expected_orders)


def _repeat_probability_calibration_curve(df: pd.DataFrame, n_bins: int = 10) -> list[dict[str, float | int]]:
    if df.empty:
        return []

    y_true = (df["actual_orders_h"].astype(float) > 0).astype(int).to_numpy()
    y_prob = _repeat_probability_score(df)
    valid = np.isfinite(y_prob)
    if not valid.any():
        return []

    calibration = pd.DataFrame({"actual_repeat": y_true[valid], "predicted_probability": y_prob[valid]})
    calibration["bin"] = np.minimum((calibration["predicted_probability"] * n_bins).astype(int), n_bins - 1)
    rows: list[dict[str, float | int]] = []
    for bin_id, bin_df in calibration.groupby("bin", sort=True):
        rows.append(
            {
                "bin": int(bin_id),
                "n_customers": int(len(bin_df)),
                "predicted_repeat_probability_mean": float(bin_df["predicted_probability"].mean()),
                "observed_repeat_rate": float(bin_df["actual_repeat"].mean()),
                "absolute_calibration_error": float(
                    abs(bin_df["predicted_probability"].mean() - bin_df["actual_repeat"].mean())
                ),
            }
        )
    return rows


def _repeat_calibration_mae(df: pd.DataFrame) -> float:
    curve = _repeat_probability_calibration_curve(df)
    if not curve:
        return float("nan")
    total = sum(int(row["n_customers"]) for row in curve)
    if total <= 0:
        return float("nan")
    return float(
        sum(float(row["absolute_calibration_error"]) * int(row["n_customers"]) for row in curve) / total
    )


def _strict_origin_metrics(df: pd.DataFrame) -> dict[str, Any]:
    required = {"origin_quality", "possible_left_censored"}
    if not required.issubset(df.columns):
        return {}
    strict = df.loc[
        df["origin_quality"].isin(BGNBD_ELIGIBLE_ORIGIN_QUALITIES) & (~df["possible_left_censored"].astype(bool))
    ]
    metrics: dict[str, Any] = {"n_eval_customers_strict_origin": int(len(strict))}
    metrics.update(_forecast_error_metrics(strict, "_strict_origin"))
    metrics.update(_aggregate_calibration_metrics(strict, "_strict_origin"))
    metrics.update(_rank_quality_metrics(strict, "_strict_origin"))
    metrics.update(_repeat_classification_metrics(strict, "_strict_origin"))
    metrics.update(
        {
            "Lift@10%_strict_origin": _lift_at(strict, 0.10),
            "Lift@20%_strict_origin": _lift_at(strict, 0.20),
            "RevenueCapture@10%_strict_origin": _topk_revenue_capture_at(strict, 0.10),
            "RevenueCapture@20%_strict_origin": _topk_revenue_capture_at(strict, 0.20),
            "topk_revenue_capture_curve_strict_origin": _topk_revenue_capture_curve(strict),
            "repeat_probability_calibration_curve_strict_origin": _repeat_probability_calibration_curve(strict),
        }
    )
    return metrics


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
        for fraction in _TOPK_FRACTIONS
    ]


def _topk_revenue_capture_at(df: pd.DataFrame, fraction: float) -> float:
    if df.empty:
        return float("nan")
    total_revenue = float(df["actual_revenue_h"].sum())
    if total_revenue <= 0.0:
        return float("nan")
    n_top = max(1, int(np.ceil(len(df) * fraction)))
    captured = float(df.nlargest(n_top, "expected_revenue_h")["actual_revenue_h"].sum())
    return captured / total_revenue


def _topk_revenue_capture_curve(df: pd.DataFrame) -> list[dict[str, float]]:
    return [
        {"k": fraction, "revenue_capture": _topk_revenue_capture_at(df, fraction)}
        for fraction in _TOPK_FRACTIONS
    ]


def _spearman(df: pd.DataFrame, predicted_col: str, actual_col: str) -> float:
    if df.empty or len(df) < 2:
        return float("nan")
    values = df[[predicted_col, actual_col]].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 2 or values[predicted_col].nunique() < 2 or values[actual_col].nunique() < 2:
        return float("nan")
    corr = values[predicted_col].corr(values[actual_col], method="spearman")
    return float(corr) if np.isfinite(corr) else float("nan")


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
    if metric not in df.columns:
        return None
    metric_values = pd.to_numeric(df[metric], errors="coerce")
    valid = df.loc[metric_values.notna() & np.isfinite(metric_values)]
    if valid.empty:
        return None
    row = valid.assign(_metric_value=metric_values.loc[valid.index]).sort_values("_metric_value", ascending=ascending).iloc[0]
    return str(row["run_name"])


def _mean_by(df: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    available_metrics = [metric for metric in metrics if metric in df.columns]
    if not available_metrics:
        return pd.DataFrame(columns=keys)
    return df.groupby(keys, dropna=False, sort=False)[available_metrics].mean().reset_index()


def _safe_ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0.0:
        return float("nan")
    return float(numerator / denominator)
