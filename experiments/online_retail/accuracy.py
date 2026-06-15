from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from config import ForecastingConfig, LayeringConfig, PipelineConfig, SegmentationConfig, WindowConfig
from contracts import RunSpec
from pipeline import CustomerValuePipeline
from sensitivity import run_monetary_sensitivity, run_washout_sensitivity
from experiments.online_retail.common import DEFAULT_OUT_DIR, DEFAULT_ZIP_PATH, download_if_missing, limit_customers, load_uci_online_retail
from experiments.reporting import jsonable as _jsonable


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the CLV pipeline on the UCI Online Retail dataset.")
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--calib-end", default="2011-09-09")
    parser.add_argument("--horizon-days", type=int, default=91)
    parser.add_argument("--washout-days", type=int, default=60)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--limit-customers", type=int, default=None, help="Optional deterministic customer limit for quick tests.")
    parser.add_argument("--run-sensitivity", action="store_true", help="Also write washout and monetary robustness tables.")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    download_if_missing(args.zip)

    raw = limit_customers(load_uci_online_retail(args.zip), args.limit_customers)

    specs = [
        (
            "cohort_first_observed",
            PipelineConfig(
                window=WindowConfig(calib_end=args.calib_end, horizon_days=args.horizon_days),
                segmentation=SegmentationConfig(min_customers_to_cluster=120, min_cluster_size=30),
                forecasting=ForecastingConfig(
                    min_customers_per_layer_bg=120,
                    min_repeat_customers_per_layer_gg=40,
                    maxiter=args.maxiter,
                ),
            ),
        ),
        (
            f"observed_with_washout_{args.washout_days}d",
            PipelineConfig(
                window=WindowConfig(
                    calib_end=args.calib_end,
                    horizon_days=args.horizon_days,
                    origin_policy="observed_with_washout",
                    washout_days=args.washout_days,
                ),
                layering=LayeringConfig(left_censored_handling="legacy_unknown"),
                segmentation=SegmentationConfig(min_customers_to_cluster=120, min_cluster_size=30),
                forecasting=ForecastingConfig(
                    min_customers_per_layer_bg=120,
                    min_repeat_customers_per_layer_gg=40,
                    maxiter=args.maxiter,
                ),
            ),
        ),
    ]

    run_spec = RunSpec(
        name="online_retail_hybrid_stratified",
        segmentation_strategy="hybrid_rfmc",
        forecast_mode="stratified",
    )

    summary_rows: list[dict[str, object]] = []
    for label, cfg in specs:
        print(f"running {label} ...", flush=True)
        run = CustomerValuePipeline(cfg).fit_predict(raw, run_spec)
        run.result_df.to_csv(args.out / f"{label}_result.csv", index=False)
        run.truth_df.to_csv(args.out / f"{label}_truth.csv", index=False)
        run.forecast_output.diagnostics.to_csv(args.out / f"{label}_forecast_diagnostics.csv", index=False)

        metrics = _flat_metrics(run.metrics)
        origin = run.diagnostics.get("origin", {})
        row = {
            "dataset": "UCI Online Retail",
            "run_label": label,
            "n_raw_orders": int(len(raw)),
            "n_customers_total": origin.get("n_customers_total"),
            "share_possible_left_censored": origin.get("share_possible_left_censored"),
            "n_customers_used_for_bgnbd": origin.get("n_customers_used_for_bgnbd"),
            "n_customers_excluded_from_bgnbd": origin.get("n_customers_excluded_from_bgnbd"),
            "n_customers_in_legacy_unknown": origin.get("n_customers_in_legacy_unknown"),
            **metrics,
        }
        summary_rows.append(row)
        with (args.out / f"{label}_diagnostics.json").open("w", encoding="utf-8") as f:
            json.dump(_jsonable(run.diagnostics), f, ensure_ascii=False, indent=2)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.out / "accuracy_summary.csv", index=False)

    if args.run_sensitivity:
        sensitivity_cfg = PipelineConfig(
            window=WindowConfig(
                calib_end=args.calib_end,
                horizon_days=args.horizon_days,
                origin_policy="observed_with_washout",
                washout_days=args.washout_days,
            ),
            layering=LayeringConfig(left_censored_handling="legacy_unknown"),
            segmentation=SegmentationConfig(min_customers_to_cluster=120, min_cluster_size=30),
            forecasting=ForecastingConfig(
                min_customers_per_layer_bg=120,
                min_repeat_customers_per_layer_gg=40,
                maxiter=args.maxiter,
            ),
        )
        washout_sensitivity = run_washout_sensitivity(raw, sensitivity_cfg, washout_days=(30, 60, 90, 180), spec=run_spec)
        monetary_sensitivity = run_monetary_sensitivity(raw, sensitivity_cfg, winsorize_quantiles=(None, 0.99, 0.995), spec=run_spec)
        washout_sensitivity.to_csv(args.out / "washout_sensitivity.csv", index=False)
        monetary_sensitivity.to_csv(args.out / "monetary_sensitivity.csv", index=False)
        print("\nWashout sensitivity:")
        print(washout_sensitivity.to_string(index=False))
        print("\nMonetary sensitivity:")
        print(monetary_sensitivity.to_string(index=False))

    print(summary.to_string(index=False))
    print(f"outputs={args.out}")


def _flat_metrics(metrics: dict[str, object]) -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in metrics.items():
        if isinstance(value, (str, int, float)) or value is None:
            flat[key] = value
    return flat


if __name__ == "__main__":
    main()
