from __future__ import annotations

import argparse
import json
import sys
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines import run_baseline_from_dataframe
from bgbb import run_bgbb_from_dataframe
from config import ForecastingConfig, LayeringConfig, PipelineConfig, SegmentationConfig, WindowConfig
from contracts import RunResult, RunSpec
from evaluation import compare_runs
from experiments.cdnow.common import DEFAULT_DATA_PATH as CDNOW_PATH
from experiments.cdnow.common import load_cdnow
from experiments.online_retail.common import DEFAULT_ZIP_PATH as UCI_ZIP_PATH
from experiments.online_retail.common import download_if_missing
from experiments.reporting import jsonable as _jsonable
from experiments.reporting import to_markdown as _to_markdown
from hurdle import run_hurdle_from_dataframe
from pipeline import CustomerValuePipeline
from preprocessing import prepare_transactions, split_transactions
from routed import _pre_model_diagnostics, run_routed_analysis_from_dataframe

DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "route_validation_real_data"

KEY_METRICS = [
    "MAE_orders",
    "RMSE_orders",
    "MAE_revenue",
    "RMSE_revenue",
    "predicted_actual_orders_ratio",
    "predicted_actual_revenue_ratio",
    "Spearman_orders",
    "Spearman_revenue",
    "RepeatAUC",
    "RepeatPRAUC",
    "RepeatBrier",
    "RepeatCalibrationMAE",
    "Lift@10%",
    "RevenueCapture@10%",
    "Lift@20%",
    "RevenueCapture@20%",
    "n_eval_customers_strict_origin",
    "MAE_revenue_strict_origin",
    "RMSE_revenue_strict_origin",
    "Spearman_revenue_strict_origin",
    "RepeatAUC_strict_origin",
    "Lift@10%_strict_origin",
    "RevenueCapture@10%_strict_origin",
]

ROUTE_METRIC_FOCUS = {
    "A": ["MAE_revenue", "RMSE_revenue", "Spearman_revenue", "Lift@10%", "RevenueCapture@10%"],
    "B": ["MAE_revenue", "RMSE_revenue", "predicted_actual_revenue_ratio", "RevenueCapture@10%"],
    "C": ["RepeatAUC", "RepeatPRAUC", "RepeatBrier", "RepeatCalibrationMAE", "MAE_orders"],
    "D": ["n_eval_customers_strict_origin", "MAE_revenue_strict_origin", "Spearman_revenue_strict_origin", "Lift@10%_strict_origin"],
    "E": ["MAE_orders", "RMSE_orders", "MAE_revenue", "RMSE_revenue", "RepeatAUC"],
    "F": ["MAE_orders", "RMSE_orders", "RepeatAUC", "RepeatBrier", "MAE_revenue"],
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run real-data validation benchmarks for the assumption-routed CLV route family."
    )
    parser.add_argument("--cdnow", type=Path, default=CDNOW_PATH)
    parser.add_argument("--uci-zip", type=Path, default=UCI_ZIP_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--maxiter", type=int, default=120)
    parser.add_argument("--skip-uci-download", action="store_true")
    parser.add_argument("--write-predictions", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if not args.skip_uci_download:
        download_if_missing(args.uci_zip)

    cdnow = _load_cdnow_orders(args.cdnow)
    uci_orders = _load_uci_invoice_orders(args.uci_zip)
    uci_lines = _load_uci_line_item_proxy(args.uci_zip)

    scenarios = _build_scenarios(cdnow=cdnow, uci_orders=uci_orders, uci_lines=uci_lines, maxiter=args.maxiter)

    all_metric_rows: list[dict[str, Any]] = []
    route_rows: list[dict[str, Any]] = []
    diagnostics_by_scenario: dict[str, Any] = {}

    predictions_dir = args.out / "predictions"
    if args.write_predictions:
        predictions_dir.mkdir(parents=True, exist_ok=True)

    for scenario in scenarios:
        scenario_name = str(scenario["scenario_name"])
        route = str(scenario["route"])
        dataset = str(scenario["dataset"])
        raw = scenario["raw"]
        cfg = scenario["cfg"]
        run_builders = scenario["run_builders"]

        print(f"\n=== Route {route}: {scenario_name} ({dataset}) ===", flush=True)
        diagnostics = _pre_model_diagnostics(raw, cfg)
        diagnostics_by_scenario[scenario_name] = diagnostics
        runs: list[RunResult] = []
        failures: list[dict[str, str]] = []

        for run_name, builder in run_builders:
            print(f"running {run_name} ...", flush=True)
            try:
                run = builder(raw, cfg)
                run = _rename_run(run, run_name)
                runs.append(run)
                if args.write_predictions:
                    safe = _safe_file_stem(f"{scenario_name}__{run_name}")
                    run.result_df.to_csv(predictions_dir / f"{safe}_result.csv", index=False)
                    run.truth_df.to_csv(predictions_dir / f"{safe}_truth.csv", index=False)
            except Exception as exc:  # pragma: no cover - experiment runner should keep going
                print(f"FAILED {run_name}: {exc}", flush=True)
                failures.append({"run_name": run_name, "error": repr(exc)})

        comparison = _comparison_table(runs) if runs else pd.DataFrame()
        comparison.to_csv(args.out / f"{_safe_file_stem(scenario_name)}_comparison.csv", index=False)

        for run in runs:
            row = _metric_row(
                route=route,
                dataset=dataset,
                scenario_name=scenario_name,
                run=run,
                diagnostics=diagnostics,
                data_note=str(scenario["data_note"]),
                validation_question=str(scenario["validation_question"]),
            )
            all_metric_rows.append(row)

        route_rows.append(
            _route_summary_row(
                route=route,
                dataset=dataset,
                scenario_name=scenario_name,
                diagnostics=diagnostics,
                comparison=comparison,
                runs=runs,
                failures=failures,
                scenario=scenario,
            )
        )

    metrics_df = pd.DataFrame(all_metric_rows)
    route_df = pd.DataFrame(route_rows)
    metrics_df.to_csv(args.out / "all_route_metrics.csv", index=False)
    route_df.to_csv(args.out / "route_validation_summary.csv", index=False)
    (args.out / "diagnostics.json").write_text(json.dumps(_jsonable(diagnostics_by_scenario), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "route_validation_report.md").write_text(_markdown_report(route_df, metrics_df), encoding="utf-8")

    print("\nReal-data route validation complete")
    print(f"outputs={args.out}")
    print(_to_markdown(route_df.loc[:, ["route", "dataset", "scenario_name", "primary_route", "route_flags", "tested_runs", "best_focus_run", "evidence_status"]]))


def _build_scenarios(*, cdnow: pd.DataFrame, uci_orders: pd.DataFrame, uci_lines: pd.DataFrame, maxiter: int) -> list[dict[str, Any]]:
    cdnow_cfg = _cdnow_cfg(maxiter=maxiter)
    uci_cfg = _uci_cfg(maxiter=maxiter)
    uci_small_cfg = _uci_cfg(maxiter=maxiter, min_customers_to_cluster=40, min_cluster_size=15, min_bg=40, min_gg=10)

    cdnow_sparse = _calibration_frequency_slice(cdnow, cdnow_cfg, max_calibration_orders=1)
    cdnow_discrete = _discretize_to_customer_periods(cdnow, period_days=7)
    uci_high_tail = _uci_high_tail_slice(uci_orders, uci_cfg, n_top_customers=50, n_low_customers=1000)
    uci_left_censored_cfg = _uci_cfg(
        maxiter=maxiter,
        origin_policy="observed_with_washout",
        washout_days=90,
        left_censored_handling="legacy_unknown",
    )

    return [
        {
            "route": "A",
            "dataset": "CDNOW",
            "scenario_name": "A_cdnow_standard_orders",
            "raw": cdnow,
            "cfg": cdnow_cfg,
            "data_note": "CDNOW order-level transactions; an order_id is attached from the row identity because each CDNOW row is treated as one transaction/order.",
            "validation_question": "Does the standard BG/NBD + Gamma-Gamma route remain competitive against simple baselines on clean repeat-purchase data?",
            "run_builders": [
                ("baseline_customer_history", _baseline_customer_history),
                ("route_A_standard_rfmc", _standard_rfmc),
                ("routed_selector", _routed_selector),
            ],
        },
        {
            "route": "B",
            "dataset": "UCI Online Retail high-tail customer slice",
            "scenario_name": "B_uci_high_tail_monetary",
            "raw": uci_high_tail,
            "cfg": uci_small_cfg,
            "data_note": "Real UCI customers selected from calibration-period monetary extremes: top 50 customer-revenue accounts plus 1000 lowest-revenue accounts.",
            "validation_question": "When real monetary values are highly skewed, does the winsorized robust monetary route change revenue calibration and ranking relative to the standard route?",
            "run_builders": [
                ("baseline_customer_history", _baseline_customer_history),
                ("route_A_standard_rfmc", _standard_rfmc),
                ("route_B_robust_monetary", _robust_monetary),
                ("routed_selector", _routed_selector),
            ],
        },
        {
            "route": "C",
            "dataset": "CDNOW sparse-repeat calibration slice",
            "scenario_name": "C_cdnow_sparse_repeat_one_order_calibration",
            "raw": cdnow_sparse,
            "cfg": cdnow_cfg,
            "data_note": "Real CDNOW customers whose calibration-period history contains only one order; holdout transactions are left untouched.",
            "validation_question": "On one-shot dominated customers, does the hurdle route improve repeat-purchase classification/calibration over the standard order model?",
            "run_builders": [
                ("baseline_customer_history", _baseline_customer_history),
                ("route_A_standard_rfmc", _standard_rfmc),
                ("route_C_sparse_hurdle", _hurdle_route),
                ("routed_selector", _routed_selector),
            ],
        },
        {
            "route": "D",
            "dataset": "UCI Online Retail washout-origin stress test",
            "scenario_name": "D_uci_left_censoring_washout90",
            "raw": uci_orders,
            "cfg": uci_left_censored_cfg,
            "data_note": "Real UCI invoice-level orders with a 90-day washout origin policy, causing about half the calibration customers to be treated as possible left-censored.",
            "validation_question": "When origin uncertainty is high, does the routed left-censoring path expose strict-origin metrics and legacy fallback behavior rather than treating all customers as BG/NBD-clean?",
            "run_builders": [
                ("baseline_customer_history", _baseline_customer_history),
                ("route_A_standard_rfmc_washout", _standard_rfmc),
                ("route_D_left_censoring_fallback", _routed_selector),
            ],
        },
        {
            "route": "E",
            "dataset": "UCI Online Retail invoice aggregation vs line-item proxy",
            "scenario_name": "E_uci_order_proxy_line_items",
            "raw": uci_lines,
            "cfg": uci_cfg,
            "data_note": "Real UCI invoice lines are intentionally passed as transaction rows without order_id; this is compared with the invoice-aggregated real order benchmark for the same customers/time span.",
            "validation_question": "How large is the modelling distortion when line items are used as proxy orders instead of invoice-level orders?",
            "run_builders": [
                ("line_item_proxy_standard", _standard_rfmc),
                ("line_item_proxy_routed_selector", _routed_selector),
                ("invoice_aggregated_standard_comparator", _fixed_raw_builder(uci_orders, _standard_rfmc)),
            ],
        },
        {
            "route": "F",
            "dataset": "CDNOW weekly incidence panel",
            "scenario_name": "F_cdnow_weekly_binary_incidence",
            "raw": cdnow_discrete,
            "cfg": cdnow_cfg,
            "data_note": "CDNOW orders are collapsed into real customer-week incidence rows; monetary value is the sum of actual orders in the active week.",
            "validation_question": "On a real transaction panel transformed into binary purchase opportunities, does BG/BB provide an empirical alternative to the continuous-time order model?",
            "run_builders": [
                ("baseline_customer_history", _baseline_customer_history),
                ("route_A_standard_rfmc", _standard_rfmc),
                ("route_F_discrete_bgbb_7d", _bgbb_7d),
                ("routed_selector", _routed_selector),
            ],
        },
    ]


def _load_cdnow_orders(path: Path) -> pd.DataFrame:
    raw = load_cdnow(path).copy()
    raw["order_id"] = [f"cdnow_order_{idx}" for idx in range(len(raw))]
    return raw


def _load_uci_invoice_orders(zip_path: Path) -> pd.DataFrame:
    raw = _read_uci_excel(zip_path)
    data = _positive_uci_lines(raw)
    orders = (
        data.groupby(["CustomerID", "InvoiceNo"], as_index=False)
        .agg(order_time=("InvoiceDate", "min"), order_amount=("line_amount", "sum"))
        .copy()
    )
    orders["customer_id"] = orders["CustomerID"].astype(int).astype(str)
    orders["invoice_no"] = orders["InvoiceNo"].astype(str)
    return orders.loc[:, ["customer_id", "order_time", "order_amount", "invoice_no"]].sort_values(["order_time", "customer_id"], kind="mergesort").reset_index(drop=True)


def _load_uci_line_item_proxy(zip_path: Path) -> pd.DataFrame:
    raw = _read_uci_excel(zip_path)
    data = _positive_uci_lines(raw)
    out = pd.DataFrame(
        {
            "customer_id": data["CustomerID"].astype(int).astype(str),
            "order_time": pd.to_datetime(data["InvoiceDate"]),
            "order_amount": data["line_amount"].astype(float),
            "stock_code": data["StockCode"].astype(str),
            "invoice_no_reference": data["InvoiceNo"].astype(str),
        }
    )
    return out.sort_values(["order_time", "customer_id"], kind="mergesort").reset_index(drop=True)


def _read_uci_excel(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open("Online Retail.xlsx") as excel_file:
            return pd.read_excel(excel_file, engine="openpyxl")


def _positive_uci_lines(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.dropna(subset=["CustomerID", "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice", "StockCode"]).copy()
    data["line_amount"] = data["Quantity"].astype(float) * data["UnitPrice"].astype(float)
    return data.loc[data["line_amount"] > 0].copy()


def _cdnow_cfg(*, maxiter: int) -> PipelineConfig:
    return PipelineConfig(
        window=WindowConfig(calib_end="1997-12-31", horizon_days=181),
        segmentation=SegmentationConfig(candidate_k=(2, 3, 4), min_customers_to_cluster=80, min_cluster_size=20),
        forecasting=ForecastingConfig(min_customers_per_layer_bg=200, min_repeat_customers_per_layer_gg=80, maxiter=maxiter),
    )


def _uci_cfg(
    *,
    maxiter: int,
    origin_policy: str = "cohort_first_observed",
    washout_days: int = 60,
    left_censored_handling: str = "legacy_unknown",
    min_customers_to_cluster: int = 120,
    min_cluster_size: int = 30,
    min_bg: int = 120,
    min_gg: int = 40,
) -> PipelineConfig:
    return PipelineConfig(
        window=WindowConfig(
            calib_end="2011-09-09",
            horizon_days=91,
            origin_policy=origin_policy,
            washout_days=washout_days,
        ),
        layering=LayeringConfig(left_censored_handling=left_censored_handling),
        segmentation=SegmentationConfig(min_customers_to_cluster=min_customers_to_cluster, min_cluster_size=min_cluster_size),
        forecasting=ForecastingConfig(min_customers_per_layer_bg=min_bg, min_repeat_customers_per_layer_gg=min_gg, maxiter=maxiter),
    )


def _calibration_frequency_slice(raw: pd.DataFrame, cfg: PipelineConfig, *, max_calibration_orders: int) -> pd.DataFrame:
    txn = prepare_transactions(raw, cfg.preprocessing)
    split = split_transactions(txn, cfg.window)
    counts = split.calib_txn.groupby("customer_id", sort=False).size()
    keep = set(counts.loc[counts <= int(max_calibration_orders)].index.astype(str))
    return raw.loc[raw["customer_id"].astype(str).isin(keep)].copy().reset_index(drop=True)


def _uci_high_tail_slice(raw: pd.DataFrame, cfg: PipelineConfig, *, n_top_customers: int, n_low_customers: int) -> pd.DataFrame:
    txn = prepare_transactions(raw, cfg.preprocessing)
    split = split_transactions(txn, cfg.window)
    revenue = split.calib_txn.groupby("customer_id", sort=False)["order_amount"].sum().sort_values(ascending=False, kind="mergesort")
    keep = set(revenue.head(n_top_customers).index.astype(str)) | set(revenue.tail(n_low_customers).index.astype(str))
    return raw.loc[raw["customer_id"].astype(str).isin(keep)].copy().reset_index(drop=True)


def _discretize_to_customer_periods(raw: pd.DataFrame, *, period_days: int) -> pd.DataFrame:
    data = raw.copy()
    data["order_time"] = pd.to_datetime(data["order_time"])
    origins = data.groupby("customer_id", sort=False)["order_time"].min().rename("origin_time")
    merged = data.merge(origins, on="customer_id", how="inner", validate="many_to_one")
    days = (merged["order_time"] - merged["origin_time"]).dt.total_seconds() / 86_400.0
    merged["period_index"] = np.ceil(days / float(period_days)).astype(int).clip(lower=0)
    panel = (
        merged.groupby(["customer_id", "period_index"], as_index=False)
        .agg(origin_time=("origin_time", "first"), order_amount=("order_amount", "sum"))
        .copy()
    )
    panel["order_time"] = panel["origin_time"] + pd.to_timedelta(panel["period_index"] * int(period_days), unit="D")
    first_period = panel["period_index"].eq(0)
    panel.loc[first_period, "order_time"] = panel.loc[first_period, "origin_time"]
    panel["order_id"] = "period_" + panel["customer_id"].astype(str) + "_" + panel["period_index"].astype(str)
    return panel.loc[:, ["customer_id", "order_time", "order_amount", "order_id"]].sort_values(["order_time", "customer_id"], kind="mergesort").reset_index(drop=True)


def _baseline_customer_history(raw: pd.DataFrame, cfg: PipelineConfig) -> RunResult:
    return run_baseline_from_dataframe(raw, cfg, "customer_historical_average")


def _standard_rfmc(raw: pd.DataFrame, cfg: PipelineConfig) -> RunResult:
    spec = RunSpec(name="standard_rfmc", segmentation_strategy="hybrid_rfmc", forecast_mode="stratified")
    return CustomerValuePipeline(cfg).fit_predict(raw, spec)


def _robust_monetary(raw: pd.DataFrame, cfg: PipelineConfig) -> RunResult:
    robust_cfg = replace(
        cfg,
        forecasting=replace(cfg.forecasting, amount_winsorize_quantile=cfg.forecasting.amount_winsorize_quantile or 0.99),
    )
    spec = RunSpec(name="robust_monetary_rfmc", segmentation_strategy="hybrid_rfmc", forecast_mode="stratified")
    return CustomerValuePipeline(robust_cfg).fit_predict(raw, spec)


def _hurdle_route(raw: pd.DataFrame, cfg: PipelineConfig) -> RunResult:
    return run_hurdle_from_dataframe(raw, cfg, name="sparse_repeat_hurdle")


def _bgbb_7d(raw: pd.DataFrame, cfg: PipelineConfig) -> RunResult:
    return run_bgbb_from_dataframe(raw, cfg, name="discrete_time_bgbb_7d", period_days=7)


def _routed_selector(raw: pd.DataFrame, cfg: PipelineConfig) -> RunResult:
    return run_routed_analysis_from_dataframe(raw, cfg)


def _fixed_raw_builder(fixed_raw: pd.DataFrame, builder: Callable[[pd.DataFrame, PipelineConfig], RunResult]) -> Callable[[pd.DataFrame, PipelineConfig], RunResult]:
    def _run(_: pd.DataFrame, cfg: PipelineConfig) -> RunResult:
        return builder(fixed_raw, cfg)

    return _run


def _rename_run(run: RunResult, name: str) -> RunResult:
    return RunResult(
        spec=RunSpec(name=name, segmentation_strategy=run.spec.segmentation_strategy, forecast_mode=run.spec.forecast_mode),
        result_df=run.result_df,
        layer_output=run.layer_output,
        segment_output=run.segment_output,
        forecast_output=run.forecast_output,
        truth_df=run.truth_df,
        metrics={**run.metrics, "run_name": name},
        diagnostics=run.diagnostics,
    )


def _comparison_table(runs: list[RunResult]) -> pd.DataFrame:
    base = compare_runs(runs)
    rows: list[dict[str, Any]] = []
    for run in runs:
        row = {
            "run_name": run.spec.name,
            "segmentation_strategy": run.spec.segmentation_strategy,
            "forecast_mode": run.spec.forecast_mode,
        }
        for metric in KEY_METRICS:
            row[metric] = run.metrics.get(metric)
        rows.append(row)
    extended = pd.DataFrame(rows)
    if base.empty:
        return extended
    for col in extended.columns:
        if col not in base.columns:
            base[col] = extended[col]
    return base


def _metric_row(
    *,
    route: str,
    dataset: str,
    scenario_name: str,
    run: RunResult,
    diagnostics: dict[str, Any],
    data_note: str,
    validation_question: str,
) -> dict[str, Any]:
    route_diag = diagnostics.get("recommended_route", {}) if isinstance(diagnostics.get("recommended_route", {}), dict) else {}
    repeat = diagnostics.get("repeat_purchase", {}) if isinstance(diagnostics.get("repeat_purchase", {}), dict) else {}
    monetary = diagnostics.get("monetary", {}) if isinstance(diagnostics.get("monetary", {}), dict) else {}
    origin = diagnostics.get("origin", {}) if isinstance(diagnostics.get("origin", {}), dict) else {}
    granularity = diagnostics.get("order_granularity", {}) if isinstance(diagnostics.get("order_granularity", {}), dict) else {}
    discrete_time = diagnostics.get("discrete_time", {}) if isinstance(diagnostics.get("discrete_time", {}), dict) else {}
    row = {
        "route": route,
        "dataset": dataset,
        "scenario_name": scenario_name,
        "run_name": run.spec.name,
        "segmentation_strategy": run.spec.segmentation_strategy,
        "forecast_mode": run.spec.forecast_mode,
        "primary_route": route_diag.get("primary_route"),
        "route_flags": ";".join(route_diag.get("route_flags", [])),
        "n_customers": diagnostics.get("n_customers"),
        "n_transactions": diagnostics.get("n_transactions"),
        "repeat_customer_share": repeat.get("repeat_customer_share"),
        "holdout_active_customer_share": repeat.get("holdout_active_customer_share"),
        "aov_p99_p50_ratio": monetary.get("aov_p99_p50_ratio"),
        "top_1pct_customer_revenue_share": monetary.get("top_1pct_customer_revenue_share"),
        "possible_left_censored_share": origin.get("possible_left_censored_share"),
        "strict_origin_customer_share": origin.get("strict_origin_customer_share"),
        "has_explicit_order_id": granularity.get("has_explicit_order_id"),
        "duplicate_customer_time_share": granularity.get("duplicate_customer_time_share"),
        "discrete_time_candidate": discrete_time.get("is_candidate"),
        "selected_period_days": discrete_time.get("selected_period_days"),
        "data_note": data_note,
        "validation_question": validation_question,
    }
    for metric in KEY_METRICS:
        row[metric] = run.metrics.get(metric)
    return row


def _route_summary_row(
    *,
    route: str,
    dataset: str,
    scenario_name: str,
    diagnostics: dict[str, Any],
    comparison: pd.DataFrame,
    runs: list[RunResult],
    failures: list[dict[str, str]],
    scenario: dict[str, Any],
) -> dict[str, Any]:
    route_diag = diagnostics.get("recommended_route", {}) if isinstance(diagnostics.get("recommended_route", {}), dict) else {}
    focus_metrics = [metric for metric in ROUTE_METRIC_FOCUS.get(route, []) if metric in comparison.columns]
    best_focus_run = _best_focus_run(comparison, focus_metrics)
    return {
        "route": route,
        "dataset": dataset,
        "scenario_name": scenario_name,
        "primary_route": route_diag.get("primary_route"),
        "route_flags": ";".join(route_diag.get("route_flags", [])),
        "tested_runs": ";".join(run.spec.name for run in runs),
        "failed_runs": ";".join(f"{item['run_name']}={item['error']}" for item in failures),
        "focus_metrics": ";".join(focus_metrics),
        "best_focus_run": best_focus_run,
        "evidence_status": "real_data_benchmark_completed" if runs and not failures else "partial_or_failed",
        "validation_question": scenario["validation_question"],
        "data_note": scenario["data_note"],
        "n_customers": diagnostics.get("n_customers"),
        "n_transactions": diagnostics.get("n_transactions"),
    }


def _best_focus_run(comparison: pd.DataFrame, metrics: list[str]) -> str | None:
    if comparison.empty or not metrics:
        return None
    scores = pd.Series(0.0, index=comparison.index)
    counts = pd.Series(0, index=comparison.index)
    for metric in metrics:
        values = pd.to_numeric(comparison[metric], errors="coerce")
        valid = values.replace([np.inf, -np.inf], np.nan).dropna()
        if valid.empty:
            continue
        ascending = _lower_is_better(metric)
        ranks = values.rank(ascending=ascending, method="average", na_option="bottom")
        scores = scores.add(ranks, fill_value=0.0)
        counts = counts.add(values.notna().astype(int), fill_value=0)
    usable = counts > 0
    if not usable.any():
        return None
    idx = scores.loc[usable].idxmin()
    return str(comparison.loc[idx, "run_name"])


def _lower_is_better(metric: str) -> bool:
    return any(token in metric for token in ["MAE", "RMSE", "Brier", "CalibrationMAE", "calibration_error"])


def _markdown_report(route_df: pd.DataFrame, metrics_df: pd.DataFrame) -> str:
    summary_cols = [
        "route",
        "dataset",
        "scenario_name",
        "primary_route",
        "route_flags",
        "tested_runs",
        "best_focus_run",
        "evidence_status",
    ]
    metric_cols = [
        "route",
        "scenario_name",
        "run_name",
        "MAE_revenue",
        "RMSE_revenue",
        "Spearman_revenue",
        "RepeatAUC",
        "RepeatBrier",
        "Lift@10%",
        "RevenueCapture@10%",
    ]
    metric_cols = [col for col in metric_cols if col in metrics_df.columns]
    return "\n".join(
        [
            "# Real-data Route Validation Study",
            "",
            "This report replaces synthetic-only route checks with real transaction benchmarks or real-data stress transformations. Derived slices/panels are explicitly labelled; they are not synthetic data.",
            "",
            "## Route coverage",
            "",
            _to_markdown(route_df.loc[:, summary_cols]),
            "",
            "## Metrics by run",
            "",
            _to_markdown(metrics_df.loc[:, metric_cols]),
            "",
            "## Generated files",
            "",
            "- `all_route_metrics.csv`",
            "- `route_validation_summary.csv`",
            "- `diagnostics.json`",
            "- per-scenario `*_comparison.csv` files",
            "",
        ]
    )


def _safe_file_stem(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value).strip("_")


if __name__ == "__main__":
    main()
