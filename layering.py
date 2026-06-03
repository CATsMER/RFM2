from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd

from config import LayeringConfig
from contracts import LAYER_COLS, LAYER_VALUES, BASE_COLS, LayerOutput, assert_has_columns, assert_schema


class LayerAssigner:
    def __init__(self, cfg: LayeringConfig | None = None) -> None:
        self.cfg = cfg or LayeringConfig()
        self.thresholds_: dict[str, float] | None = None

    def fit(self, base_df: pd.DataFrame) -> Self:
        _assert_base_input(base_df)
        self._validate_quantiles()
        self._validate_left_censored_handling()

        threshold_pool = _standard_threshold_pool(base_df, self.cfg.left_censored_handling)
        q_a = float(threshold_pool["A"].quantile(self.cfg.new_age_quantile))
        mature_pool = threshold_pool.loc[threshold_pool["A"] > q_a]
        if mature_pool.empty:
            mature_pool = threshold_pool

        q_f = float(mature_pool["F"].quantile(self.cfg.mature_freq_quantile))
        q_rho_low = float(mature_pool["rho"].quantile(self.cfg.active_rho_quantile))
        q_rho_high = float(mature_pool["rho"].quantile(self.cfg.risk_rho_quantile))
        if q_rho_low > q_rho_high:
            raise ValueError("active_rho_quantile must be <= risk_rho_quantile")

        self.thresholds_ = {
            "q_A": q_a,
            "q_F": q_f,
            "q_rho_low": q_rho_low,
            "q_rho_high": q_rho_high,
        }
        return self

    def transform(self, base_df: pd.DataFrame) -> LayerOutput:
        _assert_base_input(base_df)
        if self.thresholds_ is None:
            raise RuntimeError("LayerAssigner must be fitted before transform")

        q_a = self.thresholds_["q_A"]
        q_f = self.thresholds_["q_F"]
        q_rho_low = self.thresholds_["q_rho_low"]
        q_rho_high = self.thresholds_["q_rho_high"]

        is_left_censored = _legacy_unknown_mask(base_df, self.cfg.left_censored_handling)
        is_new = (~is_left_censored) & (base_df["A"] <= q_a)
        is_risk = (~is_left_censored) & (~is_new) & (base_df["rho"] > q_rho_high)
        is_mature_active = (~is_left_censored) & (~is_new) & (base_df["rho"] <= q_rho_low) & (base_df["F"] >= q_f)

        layer = np.select(
            [is_left_censored, is_new, is_risk, is_mature_active],
            ["legacy_unknown", "new", "risk", "mature_active"],
            default="growth",
        )
        reason = np.select(
            [is_left_censored, is_new, is_risk, is_mature_active],
            [
                "possible_left_censored and handled as legacy_unknown",
                "A <= q_A",
                "A > q_A and rho > q_rho_high",
                "A > q_A and rho <= q_rho_low and F >= q_F",
            ],
            default="remaining mature customers",
        )

        layer_df = pd.DataFrame(
            {
                "customer_id": base_df["customer_id"].to_numpy(),
                "layer": layer,
                "layer_reason": reason,
            }
        )
        assert_schema(layer_df, LAYER_COLS, "layer_df", unique_customer=True)

        diagnostics = _build_layer_diagnostics(layer_df)
        return LayerOutput(data=layer_df, thresholds=self.get_thresholds(), diagnostics=diagnostics)

    def fit_transform(self, base_df: pd.DataFrame) -> LayerOutput:
        return self.fit(base_df).transform(base_df)

    def get_thresholds(self) -> dict[str, float]:
        if self.thresholds_ is None:
            raise RuntimeError("LayerAssigner has not been fitted")
        return dict(self.thresholds_)

    def _validate_quantiles(self) -> None:
        quantiles = {
            "new_age_quantile": self.cfg.new_age_quantile,
            "mature_freq_quantile": self.cfg.mature_freq_quantile,
            "active_rho_quantile": self.cfg.active_rho_quantile,
            "risk_rho_quantile": self.cfg.risk_rho_quantile,
        }
        invalid = {name: value for name, value in quantiles.items() if not 0.0 <= value <= 1.0}
        if invalid:
            raise ValueError(f"Layering quantiles must be in [0, 1]; invalid values: {invalid}")

    def _validate_left_censored_handling(self) -> None:
        if self.cfg.left_censored_handling not in {"legacy_unknown", "standard"}:
            raise ValueError("left_censored_handling must be 'legacy_unknown' or 'standard'")


def _assert_base_input(base_df: pd.DataFrame) -> None:
    assert_has_columns(base_df, ["customer_id", "A", "F", "rho", "possible_left_censored"], "base_df")
    assert_schema(base_df, BASE_COLS, "base_df", unique_customer=True)


def _standard_threshold_pool(base_df: pd.DataFrame, left_censored_handling: str) -> pd.DataFrame:
    if left_censored_handling != "legacy_unknown":
        return base_df
    pool = base_df.loc[~base_df["possible_left_censored"].astype(bool)]
    return pool if not pool.empty else base_df


def _legacy_unknown_mask(base_df: pd.DataFrame, left_censored_handling: str) -> pd.Series:
    if left_censored_handling != "legacy_unknown":
        return pd.Series(False, index=base_df.index)
    return base_df["possible_left_censored"].astype(bool)


def _build_layer_diagnostics(layer_df: pd.DataFrame) -> pd.DataFrame:
    counts = layer_df["layer"].value_counts().reindex(LAYER_VALUES, fill_value=0)
    total = max(int(counts.sum()), 1)
    return pd.DataFrame(
        {
            "layer": counts.index,
            "n_customers": counts.to_numpy(dtype=int),
            "proportion": counts.to_numpy(dtype=float) / total,
        }
    )
