from __future__ import annotations

import numpy as np
import pandas as pd

def build_dataset_quality_report(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    data = summary.copy()
    if "model_family" not in data.columns:
        data["model_family"] = "bgnbd_gamma_gamma"
    model_rows = data.loc[
        data["model_family"].eq("bgnbd_gamma_gamma") & data["run_label"].eq("cohort_first_observed")
    ].copy()
    report_rows: list[dict[str, object]] = []
    for _, row in model_rows.iterrows():
        dataset_key = str(row["dataset_key"])
        baseline_rows = data.loc[
            data["dataset_key"].astype(str).eq(dataset_key)
            & data["run_label"].eq(row["run_label"])
            & data["model_family"].eq("baseline")
        ]
        routed_rows = data.loc[
            data["dataset_key"].astype(str).eq(dataset_key)
            & data["run_label"].eq(row["run_label"])
            & data["model_family"].eq("routed_analysis")
        ]
        best_baseline = _best_baseline_summary(baseline_rows)
        routed_summary = _routed_summary(routed_rows)
        assessment = _assess_dataset_suitability(row, best_baseline)
        report_rows.append(
            {
                "dataset_key": dataset_key,
                "dataset_name": row.get("dataset_name"),
                "suitability_tier": assessment["tier"],
                "recommended_use": assessment["recommended_use"],
                "plain_language_judgement": assessment["judgement"],
                "main_risks": assessment["risks"],
                "duplicate_note": assessment["duplicate_note"],
                "recommended_route": row.get("recommended_route"),
                "route_flags": row.get("route_flags"),
                "n_raw_orders": row.get("n_raw_orders"),
                "n_customers_total": row.get("n_customers_total"),
                "repeat_customer_share": row.get("repeat_customer_share"),
                "holdout_active_customer_share": row.get("holdout_active_customer_share"),
                "aov_p99_p50_ratio": row.get("aov_p99_p50_ratio"),
                "top_1pct_customer_revenue_share": row.get("top_1pct_customer_revenue_share"),
                "model_revenue_ratio": row.get("predicted_actual_revenue_ratio"),
                "model_spearman_revenue": row.get("Spearman_revenue"),
                "model_revenue_capture_10pct": row.get("RevenueCapture@10%"),
                **routed_summary,
                **best_baseline,
            }
        )
    order = {"A": 0, "B": 1, "C": 2, "D": 3, "duplicate": 4}
    report = pd.DataFrame(report_rows)
    if not report.empty:
        report = report.sort_values(
            by=["suitability_tier", "dataset_key"],
            key=lambda col: col.map(order).fillna(9) if col.name == "suitability_tier" else col,
            kind="mergesort",
        ).reset_index(drop=True)
    return report


def _best_baseline_summary(baseline_rows: pd.DataFrame) -> dict[str, object]:
    if baseline_rows.empty:
        return {
            "best_baseline_by_revenue_calibration": None,
            "best_baseline_revenue_ratio": np.nan,
            "best_baseline_spearman_revenue": np.nan,
            "model_beats_best_baseline_spearman": None,
        }
    revenue_ratio = pd.to_numeric(baseline_rows.get("predicted_actual_revenue_ratio"), errors="coerce")
    calibration_error = (revenue_ratio - 1.0).abs()
    best_calibration_idx = calibration_error.idxmin() if calibration_error.notna().any() else None
    spearman = pd.to_numeric(baseline_rows.get("Spearman_revenue"), errors="coerce")
    best_spearman = float(spearman.max()) if spearman.notna().any() else np.nan
    return {
        "best_baseline_by_revenue_calibration": baseline_rows.loc[best_calibration_idx, "model_name"] if best_calibration_idx is not None else None,
        "best_baseline_revenue_ratio": float(revenue_ratio.loc[best_calibration_idx]) if best_calibration_idx is not None and pd.notna(revenue_ratio.loc[best_calibration_idx]) else np.nan,
        "best_baseline_spearman_revenue": best_spearman,
    }


def _routed_summary(routed_rows: pd.DataFrame) -> dict[str, object]:
    if routed_rows.empty:
        return {
            "routed_model_name": None,
            "routed_revenue_ratio": np.nan,
            "routed_spearman_revenue": np.nan,
            "routed_revenue_capture_10pct": np.nan,
        }
    row = routed_rows.iloc[0]
    return {
        "routed_model_name": row.get("model_name"),
        "routed_revenue_ratio": row.get("predicted_actual_revenue_ratio"),
        "routed_spearman_revenue": row.get("Spearman_revenue"),
        "routed_revenue_capture_10pct": row.get("RevenueCapture@10%"),
    }


def _assess_dataset_suitability(row: pd.Series, best_baseline: dict[str, object]) -> dict[str, object]:
    dataset_key = str(row.get("dataset_key", ""))
    flags = str(row.get("route_flags", ""))
    repeat_share = _as_float(row.get("repeat_customer_share"))
    holdout_share = _as_float(row.get("holdout_active_customer_share"))
    revenue_ratio = _as_float(row.get("predicted_actual_revenue_ratio"))
    spearman = _as_float(row.get("Spearman_revenue"))
    aov_tail = _as_float(row.get("aov_p99_p50_ratio"))
    best_baseline_spearman = _as_float(best_baseline.get("best_baseline_spearman_revenue"))

    risks: list[str] = []
    if "E_order_proxy" in flags:
        risks.append("order-proxy / aggregation assumption")
    if "C_sparse_repeat" in flags or repeat_share < 0.20 or holdout_share < 0.05:
        risks.append("sparse repeat or weak holdout signal")
    if "B_robust_monetary" in flags or aov_tail >= 10.0:
        risks.append("heavy monetary tail")
    if np.isfinite(revenue_ratio) and (revenue_ratio < 0.70 or revenue_ratio > 1.30):
        risks.append("poor aggregate revenue calibration")
    if np.isfinite(spearman) and spearman < 0.20:
        risks.append("weak customer ranking")

    duplicate_note = ""
    if dataset_key == "kaggle_carrie1_ecommerce_data":
        duplicate_note = "Mirror of UCI Online Retail; use as reproducibility check, not independent evidence."
        return {
            "tier": "duplicate",
            "recommended_use": "duplicate_check",
            "judgement": "重复镜像数据，不应作为独立主实验。",
            "risks": "; ".join(risks),
            "duplicate_note": duplicate_note,
        }

    model_beats_baseline = bool(np.isfinite(spearman) and (not np.isfinite(best_baseline_spearman) or spearman >= best_baseline_spearman))
    if repeat_share >= 0.50 and holdout_share >= 0.20 and spearman >= 0.40 and 0.50 <= revenue_ratio <= 1.50:
        tier = "A"
        use = "main_evidence"
        judgement = "可作为主实验数据，但仍需说明订单粒度和 origin 假设。"
    elif repeat_share >= 0.35 and holdout_share >= 0.10 and spearman >= 0.25:
        tier = "B"
        use = "secondary_evidence"
        judgement = "可以作为辅助实验；效果不算强，但 CLV 信号还存在。"
    elif "C_sparse_repeat" in flags or holdout_share < 0.05 or "B_robust_monetary" in flags:
        tier = "C"
        use = "stress_test"
        judgement = "更适合当失败/压力测试案例，不适合证明预测准确。"
    elif 0.80 <= revenue_ratio <= 1.20 and spearman < 0.20:
        tier = "C"
        use = "aggregate_calibration_case"
        judgement = "总量校准还可以，但客户排名弱，只适合做 aggregate planning 案例。"
    else:
        tier = "D"
        use = "diagnostic_only"
        judgement = "质量或效果都偏弱，建议只保留为诊断案例。"

    if best_baseline_spearman == best_baseline_spearman:
        comparison = "model >= baseline ranking" if model_beats_baseline else "baseline ranking is stronger"
        risks.append(comparison)
    return {
        "tier": tier,
        "recommended_use": use,
        "judgement": judgement,
        "risks": "; ".join(dict.fromkeys(risks)),
        "duplicate_note": duplicate_note,
    }


def _quality_report_markdown(report: pd.DataFrame) -> str:
    if report.empty:
        return "# Dataset quality report\n\nNo successful dataset runs.\n"
    columns = [
        "dataset_key",
        "suitability_tier",
        "recommended_use",
        "routed_model_name",
        "plain_language_judgement",
        "main_risks",
    ]
    lines = ["# Dataset quality report", "", "| Dataset | Tier | Use | Routed model | Judgement | Main risks |", "|---|---:|---|---|---|---|"]
    for _, row in report.loc[:, columns].iterrows():
        lines.append(
            "| {dataset_key} | {suitability_tier} | {recommended_use} | {routed_model_name} | {plain_language_judgement} | {main_risks} |".format(
                **{key: str(row.get(key, "")).replace("|", "/") for key in columns}
            )
        )
    lines.extend(
        [
            "",
            "Tier meaning: A = usable as main evidence; B = secondary evidence; C = stress/calibration case; D = diagnostic only; duplicate = do not count as independent evidence.",
        ]
    )
    return "\n".join(lines) + "\n"


def _as_float(value: object) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return numeric if np.isfinite(numeric) else float("nan")
