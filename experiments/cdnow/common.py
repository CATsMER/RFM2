from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import ForecastingConfig, LayeringConfig, PipelineConfig, PreprocessingConfig, SegmentationConfig, WindowConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "dataset" / "CDNOW_master.txt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cdnow_baseline"


def load_cdnow(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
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


def build_cdnow_config(calib_end: str = "1997-12-31", horizon_days: int = 181) -> PipelineConfig:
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
