from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, hyp2f1

from config import ForecastingConfig
from contracts import (
    BASE_COLS,
    FORECAST_COLS,
    BGNBD_ELIGIBLE_ORIGIN_QUALITIES,
    FORECAST_MODES,
    LAYER_COLS,
    LAYER_VALUES,
    ForecastOutput,
    RunSpec,
    assert_has_columns,
    assert_schema,
)


@dataclass(frozen=True)
class _BGNBDParams:
    r: float
    alpha: float
    a: float
    b: float


@dataclass(frozen=True)
class _GammaGammaParams:
    p: float
    q: float
    gamma: float


@dataclass(frozen=True)
class _ModelFit:
    params: _BGNBDParams | _GammaGammaParams
    success: bool
    message: str
    n_customers: int
    n_repeat_customers: int


class Forecaster:
    def __init__(self, cfg: ForecastingConfig | None = None) -> None:
        self.cfg = cfg or ForecastingConfig()
        self.artifacts_: dict[str, Any] | None = None
        self.mode_: str | None = None

    def fit(self, base_df: pd.DataFrame, layer_df: pd.DataFrame, spec: RunSpec) -> Self:
        _assert_inputs(base_df, layer_df)
        _assert_forecast_mode(spec.forecast_mode)
        merged = _merge_base_layer(base_df, layer_df)
        eligible = _origin_eligible_mask(merged)
        fit_df = merged.loc[eligible]

        global_bg = _fit_bgnbd(fit_df, self.cfg)
        global_gg = _fit_gamma_gamma(fit_df, self.cfg)
        diagnostics = [
            _diagnostic_row("BGNBD", "global", "BGNBD:global", global_bg),
            _diagnostic_row("GammaGamma", "global", "GammaGamma:global", global_gg),
        ]

        layer_bg: dict[str, dict[str, Any]] = {}
        layer_gg: dict[str, dict[str, Any]] = {}

        if spec.forecast_mode == "stratified":
            for layer in LAYER_VALUES:
                layer_all_data = merged.loc[merged["layer"] == layer]
                layer_data = layer_all_data.loc[_origin_eligible_mask(layer_all_data)]

                if layer == "legacy_unknown":
                    source = "BGNBD:fallback:legacy_unknown"
                    bg_fit = _fallback_fit(global_bg.params, layer_all_data, "legacy_unknown uses global fallback")
                    layer_bg[layer] = {"params": global_bg.params, "source": source, "fit": bg_fit}
                    diagnostics.append(_diagnostic_row("BGNBD", layer, source, layer_bg[layer]["fit"]))

                    source = "GammaGamma:fallback:legacy_unknown"
                    gg_fit = _fallback_fit(global_gg.params, layer_all_data, "legacy_unknown uses global fallback")
                    layer_gg[layer] = {"params": global_gg.params, "source": source, "fit": gg_fit}
                    diagnostics.append(_diagnostic_row("GammaGamma", layer, source, layer_gg[layer]["fit"]))
                    continue

                if len(layer_data) >= self.cfg.min_customers_per_layer_bg:
                    bg_fit = _fit_bgnbd(layer_data, self.cfg)
                    if bg_fit.success:
                        source = f"BGNBD:layer:{layer}"
                        layer_bg[layer] = {"params": bg_fit.params, "source": source, "fit": bg_fit}
                    else:
                        source = f"BGNBD:global_fallback:{layer}"
                        layer_bg[layer] = {"params": global_bg.params, "source": source, "fit": bg_fit}
                else:
                    source = f"BGNBD:global_fallback:{layer}"
                    bg_fit = _fallback_fit(global_bg.params, layer_data, "insufficient layer customers")
                    layer_bg[layer] = {"params": global_bg.params, "source": source, "fit": bg_fit}
                diagnostics.append(_diagnostic_row("BGNBD", layer, source, layer_bg[layer]["fit"]))

                n_repeat = int((layer_data["x"] > 0).sum())
                if n_repeat >= self.cfg.min_repeat_customers_per_layer_gg:
                    gg_fit = _fit_gamma_gamma(layer_data, self.cfg)
                    if gg_fit.success:
                        source = f"GammaGamma:layer:{layer}"
                        layer_gg[layer] = {"params": gg_fit.params, "source": source, "fit": gg_fit}
                    else:
                        source = f"GammaGamma:global_fallback:{layer}"
                        layer_gg[layer] = {"params": global_gg.params, "source": source, "fit": gg_fit}
                else:
                    source = f"GammaGamma:global_fallback:{layer}"
                    gg_fit = _fallback_fit(global_gg.params, layer_data, "insufficient repeat customers")
                    layer_gg[layer] = {"params": global_gg.params, "source": source, "fit": gg_fit}
                diagnostics.append(_diagnostic_row("GammaGamma", layer, source, layer_gg[layer]["fit"]))

        self.mode_ = spec.forecast_mode
        self.artifacts_ = {
            "forecast_mode": spec.forecast_mode,
            "global_bg": global_bg.params,
            "global_gg": global_gg.params,
            "layer_bg": layer_bg,
            "layer_gg": layer_gg,
            "fit_diagnostics": pd.DataFrame(diagnostics),
        }
        return self

    def predict(self, base_df: pd.DataFrame, layer_df: pd.DataFrame, horizon_days: int) -> ForecastOutput:
        _assert_inputs(base_df, layer_df)
        if self.artifacts_ is None or self.mode_ is None:
            raise RuntimeError("Forecaster must be fitted before predict")
        if horizon_days <= 0:
            raise ValueError("horizon_days must be positive")

        merged = _merge_base_layer(base_df, layer_df)
        expected_orders = np.zeros(len(merged), dtype=float)
        expected_amount = np.zeros(len(merged), dtype=float)
        order_sources = np.empty(len(merged), dtype=object)
        amount_sources = np.empty(len(merged), dtype=object)

        if self.mode_ == "global":
            expected_orders = _predict_bgnbd(merged, self.artifacts_["global_bg"], horizon_days, self.cfg.eps)
            expected_amount = _predict_gamma_gamma(merged, self.artifacts_["global_gg"])
            order_sources[:] = "BGNBD:global"
            amount_sources[:] = "GammaGamma:global"
        else:
            for layer in LAYER_VALUES:
                mask = merged["layer"].to_numpy() == layer
                if not mask.any():
                    continue
                layer_data = merged.loc[mask]
                bg_artifact = self.artifacts_["layer_bg"].get(
                    layer,
                    {"params": self.artifacts_["global_bg"], "source": f"BGNBD:global_fallback:{layer}"},
                )
                gg_artifact = self.artifacts_["layer_gg"].get(
                    layer,
                    {"params": self.artifacts_["global_gg"], "source": f"GammaGamma:global_fallback:{layer}"},
                )
                expected_orders[mask] = _predict_bgnbd(layer_data, bg_artifact["params"], horizon_days, self.cfg.eps)
                expected_amount[mask] = _predict_gamma_gamma(layer_data, gg_artifact["params"])
                order_sources[mask] = bg_artifact["source"]
                amount_sources[mask] = gg_artifact["source"]

        _apply_origin_fallback_sources(merged, order_sources, amount_sources)

        expected_orders = np.nan_to_num(expected_orders, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0)
        expected_amount = np.nan_to_num(expected_amount, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0)
        expected_revenue = expected_orders * expected_amount

        forecast_df = pd.DataFrame(
            {
                "customer_id": merged["customer_id"].to_numpy(),
                "expected_orders_h": expected_orders,
                "expected_avg_order_amount": expected_amount,
                "expected_revenue_h": expected_revenue,
                "order_model_source": order_sources,
                "amount_model_source": amount_sources,
            }
        )
        forecast_df = forecast_df.loc[:, FORECAST_COLS]
        assert_schema(forecast_df, FORECAST_COLS, "forecast_df", unique_customer=True)

        diagnostics = self.artifacts_["fit_diagnostics"].copy()
        return ForecastOutput(data=forecast_df, diagnostics=diagnostics, artifacts=dict(self.artifacts_))

    def fit_predict(
        self,
        base_df: pd.DataFrame,
        layer_df: pd.DataFrame,
        spec: RunSpec,
        horizon_days: int,
    ) -> ForecastOutput:
        return self.fit(base_df, layer_df, spec).predict(base_df, layer_df, horizon_days)


def _assert_inputs(base_df: pd.DataFrame, layer_df: pd.DataFrame) -> None:
    assert_schema(base_df, BASE_COLS, "base_df", unique_customer=True)
    assert_schema(layer_df, LAYER_COLS, "layer_df", unique_customer=True)
    assert_has_columns(
        base_df,
        [
            "customer_id",
            "x",
            "tx",
            "T",
            "avg_repeat_amount",
            "avg_order_amount",
            "origin_quality",
            "possible_left_censored",
        ],
        "base_df",
    )


def _assert_forecast_mode(mode: str) -> None:
    if mode not in FORECAST_MODES:
        raise ValueError(f"forecast_mode must be one of {FORECAST_MODES}; got {mode!r}")


def _merge_base_layer(base_df: pd.DataFrame, layer_df: pd.DataFrame) -> pd.DataFrame:
    merged = base_df.merge(layer_df[["customer_id", "layer"]], on="customer_id", how="left", validate="one_to_one")
    if merged["layer"].isna().any():
        missing = merged.loc[merged["layer"].isna(), "customer_id"].head(5).tolist()
        raise ValueError(f"layer_df is missing customers from base_df; examples: {missing}")
    return merged


def _origin_eligible_mask(df: pd.DataFrame) -> pd.Series:
    return df["origin_quality"].isin(BGNBD_ELIGIBLE_ORIGIN_QUALITIES) & (~df["possible_left_censored"].astype(bool))


def _apply_origin_fallback_sources(
    merged: pd.DataFrame,
    order_sources: np.ndarray,
    amount_sources: np.ndarray,
) -> None:
    eligible = _origin_eligible_mask(merged).to_numpy(dtype=bool)
    layers = merged["layer"].astype(str).to_numpy(dtype=object)
    qualities = merged["origin_quality"].astype(str).to_numpy(dtype=object)
    for idx, is_eligible in enumerate(eligible):
        if layers[idx] == "legacy_unknown":
            order_sources[idx] = "BGNBD:fallback:legacy_unknown"
            amount_sources[idx] = "GammaGamma:fallback:legacy_unknown"
        elif not is_eligible:
            quality = qualities[idx]
            order_sources[idx] = f"BGNBD:fallback:origin_ineligible:{quality}"
            amount_sources[idx] = f"GammaGamma:fallback:origin_ineligible:{quality}"


def _fit_bgnbd(df: pd.DataFrame, cfg: ForecastingConfig) -> _ModelFit:
    x = df["x"].to_numpy(dtype=float)
    tx = df["tx"].to_numpy(dtype=float)
    t = df["T"].to_numpy(dtype=float)
    default_params = _default_bgnbd_params(x, t, cfg.eps)

    if len(df) == 0:
        return _ModelFit(default_params, False, "no customers", 0, 0)

    starts = [
        np.log([default_params.r, default_params.alpha, default_params.a, default_params.b]),
        np.log([0.8, max(np.mean(t), 1.0), 1.5, 3.0]),
        np.log([1.2, max(np.percentile(t, 75), 1.0), 2.0, 5.0]),
    ]
    bounds = [(np.log(1e-6), np.log(1e6))] * 4
    best = None
    for start in starts:
        result = minimize(
            _bgnbd_nll,
            start,
            args=(x, tx, t),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": cfg.maxiter},
        )
        if np.isfinite(result.fun) and (best is None or result.fun < best.fun):
            best = result

    if best is None:
        return _ModelFit(default_params, False, "BG/NBD optimization failed", len(df), int((x > 0).sum()))

    params = _BGNBDParams(*np.exp(best.x))
    success = bool(best.success and np.isfinite(best.fun))
    message = str(best.message)
    if not success:
        params = default_params
    return _ModelFit(params, success, message, len(df), int((x > 0).sum()))


def _bgnbd_nll(log_params: np.ndarray, x: np.ndarray, tx: np.ndarray, t: np.ndarray) -> float:
    r, alpha, a, b = np.exp(log_params)
    term_common = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    term1 = betaln(a, b + x) - betaln(a, b) + term_common - (r + x) * np.log(alpha + t)
    term2 = np.full_like(term1, -np.inf, dtype=float)
    repeat = x > 0
    term2[repeat] = (
        betaln(a + 1.0, b + x[repeat] - 1.0)
        - betaln(a, b)
        + term_common[repeat]
        - (r + x[repeat]) * np.log(alpha + tx[repeat])
    )
    log_likelihood = np.logaddexp(term1, term2)
    if not np.all(np.isfinite(log_likelihood)):
        return float("inf")
    return float(-np.sum(log_likelihood))


def _predict_bgnbd(df: pd.DataFrame, params: _BGNBDParams, horizon_days: int, eps: float) -> np.ndarray:
    x = df["x"].to_numpy(dtype=float)
    tx = df["tx"].to_numpy(dtype=float)
    t = df["T"].to_numpy(dtype=float)
    r = float(params.r)
    alpha = float(params.alpha)
    a = float(params.a)
    b = float(params.b)
    if abs(a - 1.0) < 1e-4:
        a = 1.0 + 1e-4

    h = float(horizon_days)
    z = h / (alpha + t + h)
    hyper = hyp2f1(r + x, b + x, a + b + x - 1.0, z)
    ratio = np.power((alpha + t) / (alpha + t + h), r + x)
    numerator = 1.0 - ratio * hyper
    denominator = np.ones_like(x, dtype=float)
    repeat = x > 0
    denominator[repeat] += (
        a
        / np.maximum(b + x[repeat] - 1.0, eps)
        * np.power((alpha + t[repeat]) / np.maximum(alpha + tx[repeat], eps), r + x[repeat])
    )
    expected = ((a + b + x - 1.0) / (a - 1.0)) * numerator / np.maximum(denominator, eps)
    return np.asarray(expected, dtype=float)


def _default_bgnbd_params(x: np.ndarray, t: np.ndarray, eps: float) -> _BGNBDParams:
    observed_rate = float((np.sum(x) + 0.1) / (np.sum(t) + 1.0))
    alpha = max(1.0 / max(observed_rate, eps), 1.0)
    return _BGNBDParams(r=1.0, alpha=alpha, a=1.5, b=3.0)


def _fit_gamma_gamma(df: pd.DataFrame, cfg: ForecastingConfig) -> _ModelFit:
    repeat_df = df.loc[(df["x"] > 0) & df["avg_repeat_amount"].notna() & (df["avg_repeat_amount"] > 0)].copy()
    default_params = _default_gamma_gamma_params(df)
    if repeat_df.empty:
        return _ModelFit(default_params, False, "no repeat customers", len(df), 0)

    x = repeat_df["x"].to_numpy(dtype=float)
    zbar = repeat_df["avg_repeat_amount"].to_numpy(dtype=float)
    mean_amount = max(float(np.mean(zbar)), 1e-6)
    starts = [
        np.array([np.log(1.0), np.log(1.0), np.log(mean_amount)]),
        np.array([np.log(2.0), np.log(2.0), np.log(mean_amount)]),
        np.array([np.log(0.5), np.log(4.0), np.log(mean_amount)]),
    ]
    bounds = [(np.log(1e-6), np.log(1e6)), (np.log(1e-6), np.log(1e6)), (np.log(1e-6), np.log(1e9))]
    best = None
    for start in starts:
        result = minimize(
            _gamma_gamma_nll,
            start,
            args=(x, zbar),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": cfg.maxiter},
        )
        if np.isfinite(result.fun) and (best is None or result.fun < best.fun):
            best = result

    if best is None:
        return _ModelFit(default_params, False, "Gamma-Gamma optimization failed", len(df), len(repeat_df))

    p = float(np.exp(best.x[0]))
    q = float(1.0 + np.exp(best.x[1]))
    gamma = float(np.exp(best.x[2]))
    params = _GammaGammaParams(p=p, q=q, gamma=gamma)
    success = bool(best.success and np.isfinite(best.fun))
    message = str(best.message)
    if not success:
        params = default_params
    return _ModelFit(params, success, message, len(df), len(repeat_df))


def _gamma_gamma_nll(raw_params: np.ndarray, x: np.ndarray, zbar: np.ndarray) -> float:
    p = float(np.exp(raw_params[0]))
    q = float(1.0 + np.exp(raw_params[1]))
    gamma = float(np.exp(raw_params[2]))
    px = p * x
    log_likelihood = (
        gammaln(px + q)
        - gammaln(px)
        - gammaln(q)
        + q * np.log(gamma)
        + px * np.log(x)
        + (px - 1.0) * np.log(zbar)
        - (px + q) * np.log(gamma + x * zbar)
    )
    if not np.all(np.isfinite(log_likelihood)):
        return float("inf")
    return float(-np.sum(log_likelihood))


def _predict_gamma_gamma(df: pd.DataFrame, params: _GammaGammaParams) -> np.ndarray:
    x = df["x"].to_numpy(dtype=float)
    zbar = df["avg_repeat_amount"].to_numpy(dtype=float)
    p = float(params.p)
    q = float(params.q)
    gamma = float(params.gamma)
    population_mean = p * gamma / max(q - 1.0, 1e-8)

    expected = np.full(len(df), population_mean, dtype=float)
    repeat = (x > 0) & np.isfinite(zbar) & (zbar > 0)
    expected[repeat] = p * (gamma + x[repeat] * zbar[repeat]) / (p * x[repeat] + q - 1.0)
    return expected


def _default_gamma_gamma_params(df: pd.DataFrame) -> _GammaGammaParams:
    candidates = df["avg_repeat_amount"].dropna()
    if candidates.empty:
        candidates = df["avg_order_amount"].dropna()
    mean_amount = float(candidates.mean()) if not candidates.empty else 1.0
    mean_amount = max(mean_amount, 1e-6)
    return _GammaGammaParams(p=1.0, q=2.0, gamma=mean_amount)


def _fallback_fit(
    params: _BGNBDParams | _GammaGammaParams,
    df: pd.DataFrame,
    message: str,
) -> _ModelFit:
    return _ModelFit(
        params=params,
        success=False,
        message=message,
        n_customers=int(len(df)),
        n_repeat_customers=int((df["x"] > 0).sum()) if "x" in df.columns else 0,
    )


def _diagnostic_row(component: str, layer: str, source: str, fit: _ModelFit) -> dict[str, object]:
    params = fit.params
    if isinstance(params, _BGNBDParams):
        param_dict = {"r": params.r, "alpha": params.alpha, "a": params.a, "b": params.b}
    else:
        param_dict = {"p": params.p, "q": params.q, "gamma": params.gamma}
    return {
        "component": component,
        "layer": layer,
        "source": source,
        "n_customers": fit.n_customers,
        "n_repeat_customers": fit.n_repeat_customers,
        "success": fit.success,
        "message": fit.message,
        "params": param_dict,
    }
