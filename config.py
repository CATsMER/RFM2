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
    amount_winsorize_quantile: float | None = None
    empirical_fallback_prior_days: float = 30.0
    empirical_fallback_prior_orders: float = 3.0
    enable_validation_calibration: bool = True
    validation_calibration_scope: str = "global"
    validation_calibration_fraction: float = 0.20
    calibrate_orders_with_validation: bool = False
    calibrate_amounts_with_validation: bool = True
    min_validation_customers_for_calibration: int = 50
    min_validation_customers_per_layer: int = 30
    min_validation_actual_orders_for_calibration: int = 10
    calibration_scale_clip: Tuple[float, float] = (0.05, 5.0)


@dataclass(frozen=True)
class PipelineConfig:
    window: WindowConfig
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    layering: LayeringConfig = field(default_factory=LayeringConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    forecasting: ForecastingConfig = field(default_factory=ForecastingConfig)
