from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ForecastingConfig, LayeringConfig, PipelineConfig, SegmentationConfig, WindowConfig
from routed import run_routed_analysis_from_dataframe

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "route_sanity_checks"


def main() -> None:
    parser = argparse.ArgumentParser(description="Route behaviour sanity checks for the assumption-aware CLV framework.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = run_route_sanity_checks()
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "route_sanity_summary.csv", index=False)
    (args.out / "route_sanity_report.md").write_text(_markdown_report(summary), encoding="utf-8")
    (args.out / "route_sanity_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(_markdown_report(summary))
    print(f"outputs={args.out}")


def run_route_sanity_checks() -> list[dict[str, Any]]:
    scenarios = [
        (
            "Sparse-repeat synthetic case",
            _sparse_repeat_transactions(),
            PipelineConfig(
                window=WindowConfig(calib_end="2020-07-01", horizon_days=60),
                segmentation=SegmentationConfig(min_customers_to_cluster=999, min_cluster_size=10),
                forecasting=ForecastingConfig(maxiter=10),
            ),
            "Route C expected: low repeat signal triggers hurdle modelling.",
        ),
        (
            "Periodic binary-incidence synthetic case",
            _periodic_transactions(n_customers=150),
            PipelineConfig(
                window=WindowConfig(calib_end="2020-07-01", horizon_days=60),
                segmentation=SegmentationConfig(min_customers_to_cluster=999, min_cluster_size=10),
                forecasting=ForecastingConfig(min_customers_per_layer_bg=10, min_repeat_customers_per_layer_gg=5, maxiter=25),
            ),
            "Route F expected: near-binary monthly incidence triggers BG/BB.",
        ),
        (
            "Heavy-tail monetary synthetic case",
            _heavy_tail_transactions(n_customers=120),
            PipelineConfig(
                window=WindowConfig(calib_end="2020-07-01", horizon_days=60),
                segmentation=SegmentationConfig(min_customers_to_cluster=999, min_cluster_size=10),
                forecasting=ForecastingConfig(min_customers_per_layer_bg=10, min_repeat_customers_per_layer_gg=5, maxiter=25),
            ),
            "Route B expected: extreme customer-level revenue concentration triggers robust monetary handling.",
        ),
        (
            "Legacy-heavy origin synthetic case",
            _legacy_heavy_transactions(n_customers=100),
            PipelineConfig(
                window=WindowConfig(calib_end="2020-07-01", horizon_days=60, origin_policy="observed_with_washout", washout_days=30),
                layering=LayeringConfig(left_censored_handling="legacy_unknown"),
                segmentation=SegmentationConfig(min_customers_to_cluster=999, min_cluster_size=10),
                forecasting=ForecastingConfig(min_customers_per_layer_bg=10, min_repeat_customers_per_layer_gg=5, maxiter=25),
            ),
            "Route D expected: high possible-left-censored share triggers legacy fallback handling.",
        ),
    ]

    rows: list[dict[str, Any]] = []
    for scenario, raw, cfg, purpose in scenarios:
        run = run_routed_analysis_from_dataframe(raw, cfg)
        dataset_diag = run.diagnostics.get("dataset", {})
        route = dataset_diag.get("recommended_route", {})
        routing = run.diagnostics.get("routing", {})
        repeat = dataset_diag.get("repeat_purchase", {})
        origin = dataset_diag.get("origin", {})
        monetary = dataset_diag.get("monetary", {})
        result_df = run.result_df

        rows.append(
            {
                "scenario": scenario,
                "purpose": purpose,
                "primary_route": route.get("primary_route"),
                "route_flags": ";".join(route.get("route_flags", [])),
                "selected_model": routing.get("selected_model"),
                "repeat_customer_share": _round(repeat.get("repeat_customer_share")),
                "holdout_active_share": _round(repeat.get("holdout_active_customer_share")),
                "possible_left_censored_share": _round(origin.get("possible_left_censored_share")),
                "aov_p99_p50_ratio": _round(monetary.get("aov_p99_p50_ratio")),
                "top_1pct_customer_revenue_share": _round(monetary.get("top_1pct_customer_revenue_share")),
                "n_customers": int(len(result_df)),
                "key_output_check": _output_check(run),
                "MAE_orders": _round(run.metrics.get("MAE_orders")),
                "RepeatBrier": _round(run.metrics.get("RepeatBrier")),
                "predicted_actual_revenue_ratio": _round(run.metrics.get("predicted_actual_revenue_ratio")),
            }
        )
    return rows


def _sparse_repeat_transactions() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for idx in range(1, 51):
        customer_id = f"s{idx:03d}"
        rows.append({"customer_id": customer_id, "order_time": "2020-01-01", "order_amount": 10.0 + idx})
        if idx <= 5:
            rows.append({"customer_id": customer_id, "order_time": "2020-03-01", "order_amount": 12.0 + idx})
    rows.append({"customer_id": "s001", "order_time": "2020-08-15", "order_amount": 30.0})
    rows.append({"customer_id": "s010", "order_time": "2020-08-20", "order_amount": 24.0})
    return pd.DataFrame(rows)


def _periodic_transactions(n_customers: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for customer_idx in range(1, n_customers + 1):
        customer_id = f"p{customer_idx:03d}"
        first_order = pd.Timestamp("2020-01-01") + pd.Timedelta(days=customer_idx % 5)
        for offset_days in (0, 30, 60, 90, 120, 150):
            rows.append({"customer_id": customer_id, "order_time": first_order + pd.Timedelta(days=offset_days), "order_amount": float(20 + (customer_idx % 7))})
        if customer_idx % 2 == 0:
            rows.append({"customer_id": customer_id, "order_time": first_order + pd.Timedelta(days=225), "order_amount": float(24 + (customer_idx % 5))})
    return pd.DataFrame(rows)


def _heavy_tail_transactions(n_customers: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for customer_idx in range(1, n_customers + 1):
        customer_id = f"h{customer_idx:03d}"
        amount = 20.0 + (customer_idx % 5)
        if customer_idx == 1:
            amount = 20000.0
        for offset_days in (0, 1, 2):
            rows.append({"customer_id": customer_id, "order_time": pd.Timestamp("2020-01-01") + pd.Timedelta(days=offset_days + customer_idx % 7), "order_amount": amount})
        if customer_idx % 4 == 0:
            rows.append({"customer_id": customer_id, "order_time": pd.Timestamp("2020-08-15") + pd.Timedelta(days=customer_idx % 10), "order_amount": 25.0 + (customer_idx % 5)})
    return pd.DataFrame(rows)


def _legacy_heavy_transactions(n_customers: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for customer_idx in range(1, n_customers + 1):
        customer_id = f"l{customer_idx:03d}"
        first = pd.Timestamp("2020-01-01") if customer_idx <= 75 else pd.Timestamp("2020-03-15")
        rows.append({"customer_id": customer_id, "order_time": first, "order_amount": float(15 + customer_idx % 8)})
        rows.append({"customer_id": customer_id, "order_time": first + pd.Timedelta(days=60), "order_amount": float(16 + customer_idx % 8)})
        if customer_idx % 5 == 0:
            rows.append({"customer_id": customer_id, "order_time": pd.Timestamp("2020-08-10") + pd.Timedelta(days=customer_idx % 11), "order_amount": float(18 + customer_idx % 8)})
    return pd.DataFrame(rows)


def _output_check(run: Any) -> str:
    selected_model = run.diagnostics.get("routing", {}).get("selected_model")
    if selected_model == "sparse_repeat_hurdle":
        probs = run.result_df.get("expected_repeat_probability_h")
        if probs is not None and probs.between(0.0, 1.0).all():
            return "hurdle source present; repeat probabilities valid"
        return "hurdle output generated"
    if selected_model == "discrete_time_bgbb":
        return "BG/BB source present" if run.result_df["order_model_source"].astype(str).str.contains("BG/BB").any() else "BG/BB output generated"
    if selected_model == "robust_monetary_bgnbd_gamma_gamma":
        monetary = run.forecast_output.artifacts.get("monetary", {})
        return f"monetary transform={monetary.get('transform')}"
    if selected_model == "left_censoring_empirical_fallback":
        legacy_share = float((run.result_df.get("layer") == "legacy_unknown").mean()) if "layer" in run.result_df else 0.0
        return f"legacy_unknown share={legacy_share:.3f}"
    return "valid routed output generated"


def _round(value: Any) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(value):
        return None
    return round(value, 4)


def _markdown_report(summary: pd.DataFrame) -> str:
    display_cols = [
        "scenario",
        "primary_route",
        "route_flags",
        "selected_model",
        "key_output_check",
        "MAE_orders",
        "RepeatBrier",
        "predicted_actual_revenue_ratio",
    ]
    table = summary.loc[:, display_cols].copy()
    return "\n".join(
        [
            "# Route Behaviour Sanity Checks",
            "",
            "These checks verify that diagnostic conditions can trigger non-standard routes and produce valid outputs. They are not full predictive benchmarks.",
            "",
            _simple_markdown_table(table),
            "",
        ]
    )


def _simple_markdown_table(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    rows = []
    for _, row in df.iterrows():
        rows.append([_markdown_cell(row[col]) for col in headers])
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _markdown_cell(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).replace("|", "/")


if __name__ == "__main__":
    main()
