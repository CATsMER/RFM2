from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines import run_baseline_from_dataframe
from contracts import RunResult, RunSpec
from evaluation import compare_runs
from experiments.cdnow.common import DEFAULT_DATA_PATH, build_cdnow_config, load_cdnow
from experiments.reporting import as_float as _as_float, jsonable as _jsonable, to_markdown as _to_markdown
from pipeline import CustomerValuePipeline
from preprocessing import build_customer_base, prepare_transactions, split_transactions
from routed import run_routed_analysis_from_dataframe

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cdnow_method_benchmark"

KEY_METRICS = [
    "MAE_orders",
    "RMSE_orders",
    "MAE_revenue",
    "RMSE_revenue",
    "predicted_actual_orders_ratio",
    "predicted_actual_revenue_ratio",
    "Spearman_revenue",
    "RepeatAUC",
    "RepeatPRAUC",
    "RepeatBrier",
    "Lift@10%",
    "RevenueCapture@10%",
    "silhouette",
    "segment_revenue_separation",
]

LOWER_IS_BETTER = {"MAE_orders", "RMSE_orders", "MAE_revenue", "RMSE_revenue", "RepeatBrier"}
HIGHER_IS_BETTER = {"Spearman_revenue", "RepeatAUC", "RepeatPRAUC", "Lift@10%", "RevenueCapture@10%", "silhouette", "segment_revenue_separation"}

METHOD_METADATA: dict[str, dict[str, str]] = {
    "zero": {
        "method_group": "simple_baseline",
        "method_label": "Zero forecast",
        "description": "Predicts no future orders or revenue.",
    },
    "global_average": {
        "method_group": "simple_baseline",
        "method_label": "Global historical average",
        "description": "Uses one global order rate and one global average order value.",
    },
    "customer_historical_average": {
        "method_group": "simple_baseline",
        "method_label": "Customer historical average",
        "description": "Uses each customer's smoothed historical purchase rate and monetary value.",
    },
    "classic_bgnbd_gamma_gamma_global": {
        "method_group": "classic_method",
        "method_label": "Classic BG/NBD + Gamma-Gamma",
        "description": "One global BG/NBD order model and one global Gamma-Gamma monetary model.",
    },
    "classic_rfm_layered_bgnbd_gamma_gamma": {
        "method_group": "classic_method",
        "method_label": "RFM layered BG/NBD + Gamma-Gamma",
        "description": "Classic RFM segmentation with lifecycle-layer BG/NBD + Gamma-Gamma forecasting.",
    },
    "project_rfmc_layered_bgnbd_gamma_gamma": {
        "method_group": "project_method",
        "method_label": "Project RFMC layered BG/NBD + Gamma-Gamma",
        "description": "Hybrid RFMC segmentation with lifecycle-layer BG/NBD + Gamma-Gamma forecasting.",
    },
    "routed_assumption_aware_project": {
        "method_group": "project_method",
        "method_label": "Routed assumption-aware project method",
        "description": "Chooses the appropriate CLV route from diagnostics, using robust/fallback routes when assumptions are weak.",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the project method against classic CLV methods and simple baselines on CDNOW.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--calib-end", default="1997-12-31")
    parser.add_argument("--horizon-days", type=int, default=181)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    raw = load_cdnow(args.data)
    cfg = build_cdnow_config(args.calib_end, args.horizon_days)

    runs = _run_benchmark(raw, cfg)
    comparison = _comparison_table(runs)
    verdict = _build_verdict(comparison)
    context = _run_context(raw, cfg)

    comparison.to_csv(args.out / "method_comparison.csv", index=False)
    (args.out / "verdict.json").write_text(json.dumps(_jsonable(verdict), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "run_context.json").write_text(json.dumps(_jsonable(context), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "benchmark_report.md").write_text(_markdown_report(context, comparison, verdict), encoding="utf-8")

    print("CDNOW method benchmark complete")
    print(f"outputs={args.out}")
    print(_console_summary(comparison, verdict))


def _run_benchmark(raw: pd.DataFrame, cfg: Any) -> list[RunResult]:
    runs: list[RunResult] = []

    for baseline_name in ("zero", "global_average", "customer_historical_average"):
        print(f"running {baseline_name} ...", flush=True)
        runs.append(run_baseline_from_dataframe(raw, cfg, baseline_name))  # type: ignore[arg-type]

    specs = [
        RunSpec(
            name="classic_bgnbd_gamma_gamma_global",
            segmentation_strategy="rfm_baseline",
            forecast_mode="global",
        ),
        RunSpec(
            name="classic_rfm_layered_bgnbd_gamma_gamma",
            segmentation_strategy="rfm_baseline",
            forecast_mode="stratified",
        ),
        RunSpec(
            name="project_rfmc_layered_bgnbd_gamma_gamma",
            segmentation_strategy="hybrid_rfmc",
            forecast_mode="stratified",
        ),
    ]
    for spec in specs:
        print(f"running {spec.name} ...", flush=True)
        runs.append(CustomerValuePipeline(cfg).fit_predict(raw, spec))

    print("running routed_assumption_aware_project ...", flush=True)
    routed = run_routed_analysis_from_dataframe(raw, cfg)
    runs.append(
        RunResult(
            spec=RunSpec(
                name="routed_assumption_aware_project",
                segmentation_strategy=routed.spec.segmentation_strategy,
                forecast_mode=routed.spec.forecast_mode,
            ),
            result_df=routed.result_df,
            layer_output=routed.layer_output,
            segment_output=routed.segment_output,
            forecast_output=routed.forecast_output,
            truth_df=routed.truth_df,
            metrics=routed.metrics,
            diagnostics=routed.diagnostics,
        )
    )
    return runs


def _comparison_table(runs: list[RunResult]) -> pd.DataFrame:
    table = compare_runs(runs)
    for run in runs:
        meta = METHOD_METADATA.get(run.spec.name, {})
        for key, value in meta.items():
            table.loc[table["run_name"] == run.spec.name, key] = value
    front_cols = ["run_name", "method_group", "method_label", "description", "segmentation_strategy", "forecast_mode"]
    metric_cols = [col for col in KEY_METRICS if col in table.columns]
    return table.loc[:, front_cols + metric_cols]


def _run_context(raw: pd.DataFrame, cfg: Any) -> dict[str, Any]:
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


def _build_verdict(table: pd.DataFrame) -> dict[str, Any]:
    project_name = "project_rfmc_layered_bgnbd_gamma_gamma"
    classic_name = "classic_bgnbd_gamma_gamma_global"
    simple_group = table.loc[table["method_group"].eq("simple_baseline")]
    project_row = _row_by_name(table, project_name)
    routed_row = _row_by_name(table, "routed_assumption_aware_project")
    classic_row = _row_by_name(table, classic_name)

    verdict: dict[str, Any] = {
        "primary_project_method": project_name,
        "primary_classic_method": classic_name,
        "simple_baselines": simple_group["run_name"].tolist(),
        "metric_checks": {},
    }

    for metric in ["MAE_revenue", "RMSE_revenue", "Spearman_revenue", "Lift@10%", "RevenueCapture@10%", "RepeatAUC", "RepeatBrier", "segment_revenue_separation"]:
        if metric not in table.columns:
            continue
        project_value = _as_float(project_row.get(metric))
        routed_value = _as_float(routed_row.get(metric))
        classic_value = _as_float(classic_row.get(metric))
        best_simple_name, best_simple_value = _best_row(simple_group, metric)
        comparator_value = _best_comparator_value([classic_value, best_simple_value], metric)
        best_overall_name, best_overall_value = _best_row(table, metric)
        verdict["metric_checks"][metric] = {
            "project_value": project_value,
            "routed_project_value": routed_value,
            "classic_value": classic_value,
            "best_simple_baseline": best_simple_name,
            "best_simple_value": best_simple_value,
            "best_overall": best_overall_name,
            "best_overall_value": best_overall_value,
            "project_beats_classic": _beats(project_value, classic_value, metric),
            "project_beats_best_simple": _beats(project_value, best_simple_value, metric),
            "project_beats_best_non_project_comparator": _beats(project_value, comparator_value, metric),
        }

    key_metrics = ["MAE_revenue", "RMSE_revenue", "Spearman_revenue", "Lift@10%", "RevenueCapture@10%"]
    checks = verdict["metric_checks"]
    verdict["project_beats_classic_on_key_metrics"] = _count_true(checks, key_metrics, "project_beats_classic")
    verdict["project_beats_best_simple_on_key_metrics"] = _count_true(checks, key_metrics, "project_beats_best_simple")
    verdict["interpretation"] = _interpretation(verdict)
    return verdict


def _markdown_report(context: dict[str, Any], table: pd.DataFrame, verdict: dict[str, Any]) -> str:
    display_metrics = ["MAE_revenue", "RMSE_revenue", "Spearman_revenue", "Lift@10%", "RevenueCapture@10%", "RepeatAUC", "RepeatBrier", "segment_revenue_separation"]
    display_cols = ["method_group", "method_label", *display_metrics]
    lines = [
        "# CDNOW Method Benchmark",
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
        f"- Origin policy: `{context['origin_policy']}`",
        "",
        "## Comparison",
        "",
        _to_markdown(table.loc[:, display_cols]),
        "",
        "## Verdict",
        "",
        verdict["interpretation"],
        "",
        "Key metric checks:",
        "",
        _metric_checks_markdown(verdict),
        "",
        "Generated files:",
        "",
        "- `method_comparison.csv`",
        "- `verdict.json`",
        "- `run_context.json`",
        "- `benchmark_report.md`",
        "",
    ]
    return "\n".join(lines)


def _metric_checks_markdown(verdict: dict[str, Any]) -> str:
    rows = []
    for metric, check in verdict["metric_checks"].items():
        rows.append(
            {
                "metric": metric,
                "project": check["project_value"],
                "classic": check["classic_value"],
                "best_simple": check["best_simple_value"],
                "beats_classic": check["project_beats_classic"],
                "beats_best_simple": check["project_beats_best_simple"],
                "best_overall": check["best_overall"],
            }
        )
    return _to_markdown(pd.DataFrame(rows))


def _interpretation(verdict: dict[str, Any]) -> str:
    classic = verdict.get("project_beats_classic_on_key_metrics", {})
    simple = verdict.get("project_beats_best_simple_on_key_metrics", {})
    classic_count = classic.get("true", 0)
    simple_count = simple.get("true", 0)
    total = classic.get("total", 0)
    if classic_count >= 3 and simple_count >= 3:
        return (
            f"The project method is stronger on most key holdout metrics: it beats the classic BG/NBD + Gamma-Gamma comparator on "
            f"{classic_count}/{total} key metrics and the best simple baseline on {simple_count}/{total} key metrics. "
            "This supports the claim that the method is better overall on this CDNOW benchmark, especially if the thesis prioritizes ranking/lift and revenue targeting."
        )
    return (
        f"The evidence is mixed: the project method beats the classic comparator on {classic_count}/{total} key metrics and the best simple baseline on "
        f"{simple_count}/{total} key metrics. The claim should be narrowed to the metrics where the project method wins instead of stated as universal superiority."
    )


def _console_summary(table: pd.DataFrame, verdict: dict[str, Any]) -> str:
    cols = ["method_label", "MAE_revenue", "RMSE_revenue", "Spearman_revenue", "Lift@10%", "RevenueCapture@10%"]
    return "\n".join([verdict["interpretation"], "", _to_markdown(table.loc[:, cols])])


def _best_row(table: pd.DataFrame, metric: str) -> tuple[str | None, float]:
    if table.empty or metric not in table.columns:
        return None, float("nan")
    values = pd.to_numeric(table[metric], errors="coerce")
    valid = values.dropna()
    if valid.empty:
        return None, float("nan")
    if metric in LOWER_IS_BETTER:
        idx = valid.idxmin()
    else:
        idx = valid.idxmax()
    return str(table.loc[idx, "run_name"]), float(values.loc[idx])


def _best_comparator_value(values: list[float], metric: str) -> float:
    finite = [value for value in values if np.isfinite(value)]
    if not finite:
        return float("nan")
    return float(min(finite) if metric in LOWER_IS_BETTER else max(finite))


def _beats(left: float, right: float, metric: str) -> bool | None:
    if not np.isfinite(left) or not np.isfinite(right):
        return None
    if metric in LOWER_IS_BETTER:
        return bool(left < right)
    return bool(left > right)


def _count_true(checks: dict[str, Any], metrics: list[str], key: str) -> dict[str, int]:
    selected = [checks[metric].get(key) for metric in metrics if metric in checks]
    return {"true": int(sum(value is True for value in selected)), "total": int(len(selected))}


def _row_by_name(table: pd.DataFrame, run_name: str) -> pd.Series:
    rows = table.loc[table["run_name"].eq(run_name)]
    if rows.empty:
        return pd.Series(dtype=object)
    return rows.iloc[0]


if __name__ == "__main__":
    main()
