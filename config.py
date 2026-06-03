from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import pandas as pd


@dataclass(frozen=True)
class WindowConfig:
    calib_end: pd.Timestamp | str
    horizon_days: int
    calib_start: pd.Timestamp | str | None = None
    origin_policy: str = "cohort_first_observed"
    origin_col: str | None = None
    washout_days: int = 90


@dataclass(frozen=True)
class PreprocessingConfig:
    eps: float = 1e-8
    drop_non_positive_amount: bool = True
    drop_duplicate_rows: bool = True


@dataclass(frozen=True)
class LayeringConfig:
    new_age_quantile: float = 0.25
    mature_freq_quantile: float = 0.75
    active_rho_quantile: float = 0.35
    risk_rho_quantile: float = 0.80
    left_censored_handling: str = "legacy_unknown"


@dataclass(frozen=True)
class SegmentationConfig:
    candidate_k: Tuple[int, ...] = (2, 3, 4)
    random_state: int = 42
    min_customers_to_cluster: int = 40
    min_cluster_size: int = 15
    n_init: int = 20
    max_iter: int = 300
    eps: float = 1e-8


@dataclass(frozen=True)
class ForecastingConfig:
    min_customers_per_layer_bg: int = 80
    min_repeat_customers_per_layer_gg: int = 30
    maxiter: int = 1000
    eps: float = 1e-8


@dataclass(frozen=True)
class PipelineConfig:
    window: WindowConfig
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    layering: LayeringConfig = field(default_factory=LayeringConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    forecasting: ForecastingConfig = field(default_factory=ForecastingConfig)
