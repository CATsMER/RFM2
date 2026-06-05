from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ForecastingConfig, LayeringConfig, PipelineConfig, PreprocessingConfig, SegmentationConfig, WindowConfig
from contracts import RunSpec
from pipeline import run_from_dataframe
from preprocessing import build_customer_base, prepare_transactions, split_transactions

DEFAULT_DATA_PATH = PROJECT_ROOT / "dataset" / "CDNOW_master.txt"
DEFAULT_METRICS = (
    "MAE_orders",
    "RMSE_orders",
    "MAE_revenue",
    "RMSE_revenue",
    "Spearman_revenue",
    "Lift@10%",
    "silhouette",
    "segment_revenue_separation",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a dependency-light CDNOW smoke check without generating plots.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--calib-end", default="1997-12-31")
    parser.add_argument("--horizon-days", type=int, default=181)
    parser.add_argument("--metrics-json", type=Path, default=None, help="Optional path for saving scalar metrics as JSON.")
    args = parser.parse_args()

    raw = load_cdnow(args.data)
    cfg = build_cdnow_config(args.calib_end, args.horizon_days)
    spec = RunSpec(name="cdnow_hybrid_stratified", segmentation_strategy="hybrid_rfmc", forecast_mode="stratified")

    txn = prepare_transactions(raw, cfg.preprocessing)
    split = split_transactions(txn, cfg.window)
    base = build_customer_base(
        split.calib_txn,
        split.calib_end,
        cfg.preprocessing.eps,
        window_cfg=cfg.window,
        calib_start=split.calib_start,
    )
    run = run_from_dataframe(raw, spec, cfg)

    summary = {
        "raw_transactions": len(raw),
        "calibration_customers": len(base),
        "holdout_transactions": len(split.holdout_txn),
        "metrics": {key: _json_safe(run.metrics.get(key)) for key in DEFAULT_METRICS},
    }

    print("CDNOW smoke check complete")
    print(f"raw_transactions={summary['raw_transactions']:,}")
    print(f"calibration_customers={summary['calibration_customers']:,}")
    print(f"holdout_transactions={summary['holdout_transactions']:,}")
    for key, value in summary["metrics"].items():
        print(f"{key}={value}")

    if args.metrics_json is not None:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def load_cdnow(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(
        path,
        sep=r"\s+",
        names=["customer_id", "order_date", "cd_quantity", "order_amount"],
        dtype={"customer_id": str, "order_date": str, "cd_quantity": int, "order_amount": float},
        engine="python",
    )
    return pd.DataFrame(
        {
            "customer_id": raw["customer_id"].str.strip(),
            "order_time": pd.to_datetime(raw["order_date"], format="%Y%m%d"),
            "order_amount": raw["order_amount"].astype(float),
        }
    )


def build_cdnow_config(calib_end: str, horizon_days: int) -> PipelineConfig:
    return PipelineConfig(
        window=WindowConfig(calib_end=calib_end, horizon_days=horizon_days),
        preprocessing=PreprocessingConfig(),
        layering=LayeringConfig(),
        segmentation=SegmentationConfig(candidate_k=(2, 3, 4), min_customers_to_cluster=80, min_cluster_size=20),
        forecasting=ForecastingConfig(
            min_customers_per_layer_bg=200,
            min_repeat_customers_per_layer_gg=80,
            maxiter=250,
        ),
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


if __name__ == "__main__":
    main()
