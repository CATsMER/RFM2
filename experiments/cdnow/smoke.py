from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from contracts import RunSpec
from experiments.cdnow.common import DEFAULT_DATA_PATH, build_cdnow_config, load_cdnow
from pipeline import run_from_dataframe
from preprocessing import build_customer_base, prepare_transactions, split_transactions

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

    summary = run_cdnow_smoke(args.data, args.calib_end, args.horizon_days)
    print_summary(summary)

    if args.metrics_json is not None:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def run_cdnow_smoke(data_path: Path = DEFAULT_DATA_PATH, calib_end: str = "1997-12-31", horizon_days: int = 181) -> dict[str, Any]:
    raw = load_cdnow(data_path)
    cfg = build_cdnow_config(calib_end, horizon_days)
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

    return {
        "raw_transactions": len(raw),
        "calibration_customers": len(base),
        "holdout_transactions": len(split.holdout_txn),
        "metrics": {key: _json_safe(run.metrics.get(key)) for key in DEFAULT_METRICS},
    }


def print_summary(summary: dict[str, Any]) -> None:
    print("CDNOW smoke check complete")
    print(f"raw_transactions={summary['raw_transactions']:,}")
    print(f"calibration_customers={summary['calibration_customers']:,}")
    print(f"holdout_transactions={summary['holdout_transactions']:,}")
    for key, value in summary["metrics"].items():
        print(f"{key}={value}")


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


if __name__ == "__main__":
    main()
