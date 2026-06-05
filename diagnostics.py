from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from contracts import BGNBD_ELIGIBLE_ORIGIN_QUALITIES, RAW_TXN_COLS, SplitBundle, TRUTH_COLS, assert_has_columns, assert_schema


_ORDER_ID_CANDIDATES = (
    "order_id",
    "invoice",
    "invoice_id",
    "invoice_no",
    "invoiceno",
    "basket_id",
    "basket",
    "transaction_id",
    "receipt_id",
)


def build_dataset_diagnostics(
    txn_df: pd.DataFrame,
    split: SplitBundle,
    base_df: pd.DataFrame,
    truth_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Build assumption diagnostics before interpreting CLV model results."""
    assert_schema(txn_df, RAW_TXN_COLS, "txn_df")
    assert_schema(split.calib_txn, RAW_TXN_COLS, "split.calib_txn")
    assert_has_columns(base_df, ["customer_id", "F", "M", "avg_order_amount", "origin_quality", "possible_left_censored"], "base_df")
    if truth_df is not None:
        assert_schema(truth_df, TRUTH_COLS, "truth_df", unique_customer=True)

    repeat = _repeat_purchase_diagnostics(base_df, truth_df)
    monetary = _monetary_diagnostics(split.calib_txn, base_df)
    origin = _origin_assumption_diagnostics(base_df)
    granularity = _order_granularity_diagnostics(txn_df)
    discrete_time = _discrete_time_diagnostics(split.calib_txn, split, base_df)
    route = _recommend_route(repeat, monetary, origin, granularity, discrete_time)

    return {
        "diagnostic_version": "assumption_aware_v1",
        "n_transactions": int(len(txn_df)),
        "n_calibration_transactions": int(len(split.calib_txn)),
        "n_holdout_transactions": int(len(split.holdout_txn)),
        "n_customers": int(len(base_df)),
        "time_span": {
            "min_order_time": pd.Timestamp(txn_df["order_time"].min()) if not txn_df.empty else pd.NaT,
            "max_order_time": pd.Timestamp(txn_df["order_time"].max()) if not txn_df.empty else pd.NaT,
            "calib_start": split.calib_start,
            "calib_end": split.calib_end,
            "holdout_end": split.holdout_end,
            "horizon_days": int(split.horizon_days),
        },
        "repeat_purchase": repeat,
        "monetary": monetary,
        "origin": origin,
        "order_granularity": granularity,
        "discrete_time": discrete_time,
        "recommended_route": route,
    }


def _repeat_purchase_diagnostics(base_df: pd.DataFrame, truth_df: pd.DataFrame | None) -> dict[str, Any]:
    orders = base_df["F"].astype(float)
    n_customers = int(len(base_df))
    repeat_share = float((orders >= 2).mean()) if n_customers else 0.0
    one_time_share = float((orders == 1).mean()) if n_customers else 0.0
    holdout_active_share = float("nan")
    if truth_df is not None and not truth_df.empty:
        holdout_active_share = float((truth_df["actual_orders_h"].astype(float) > 0).mean())

    return {
        "repeat_customer_share": repeat_share,
        "one_time_customer_share": one_time_share,
        "orders_per_customer_median": _quantile(orders, 0.50),
        "orders_per_customer_p90": _quantile(orders, 0.90),
        "holdout_active_customer_share": holdout_active_share,
        "n_repeat_customers": int((orders >= 2).sum()),
        "n_one_time_customers": int((orders == 1).sum()),
    }


def _monetary_diagnostics(calib_txn: pd.DataFrame, base_df: pd.DataFrame) -> dict[str, Any]:
    order_amount = pd.to_numeric(calib_txn["order_amount"], errors="coerce").dropna().astype(float)
    customer_revenue = base_df["M"].astype(float)
    aov = base_df["avg_order_amount"].astype(float)
    aov_p50 = _quantile(aov, 0.50)
    aov_p99 = _quantile(aov, 0.99)

    return {
        "order_amount_median": _quantile(order_amount, 0.50),
        "order_amount_p90": _quantile(order_amount, 0.90),
        "order_amount_p99": _quantile(order_amount, 0.99),
        "order_amount_max": _finite_max(order_amount),
        "aov_median": aov_p50,
        "aov_p90": _quantile(aov, 0.90),
        "aov_p99": aov_p99,
        "aov_max": _finite_max(aov),
        "aov_p99_p50_ratio": _safe_ratio(aov_p99, aov_p50),
        "top_1pct_order_revenue_share": _top_share(order_amount, 0.01),
        "top_10pct_order_revenue_share": _top_share(order_amount, 0.10),
        "top_1pct_customer_revenue_share": _top_share(customer_revenue, 0.01),
        "top_10pct_customer_revenue_share": _top_share(customer_revenue, 0.10),
    }


def _origin_assumption_diagnostics(base_df: pd.DataFrame) -> dict[str, Any]:
    possible_left_censored = base_df["possible_left_censored"].astype(bool)
    strict = base_df["origin_quality"].isin(BGNBD_ELIGIBLE_ORIGIN_QUALITIES) & (~possible_left_censored)
    n_customers = max(int(len(base_df)), 1)
    return {
        "possible_left_censored_share": float(possible_left_censored.mean()) if len(base_df) else 0.0,
        "strict_origin_customer_count": int(strict.sum()),
        "strict_origin_customer_share": float(strict.sum() / n_customers),
        "origin_quality_counts": base_df["origin_quality"].value_counts(dropna=False).to_dict(),
    }


def _order_granularity_diagnostics(txn_df: pd.DataFrame) -> dict[str, Any]:
    columns_by_lower = {str(col).lower(): col for col in txn_df.columns}
    order_col = next((columns_by_lower[name] for name in _ORDER_ID_CANDIDATES if name in columns_by_lower), None)
    has_order_id = order_col is not None

    duplicate_row_share = float(txn_df.duplicated().mean()) if not txn_df.empty else 0.0
    duplicate_customer_time_share = 0.0
    if {"customer_id", "order_time"}.issubset(txn_df.columns) and not txn_df.empty:
        duplicate_customer_time_share = float(txn_df.duplicated(["customer_id", "order_time"]).mean())

    line_items_per_order_median = float("nan")
    line_items_per_order_p90 = float("nan")
    if has_order_id:
        order_sizes = txn_df.groupby(order_col, sort=False).size().astype(float)
        line_items_per_order_median = _quantile(order_sizes, 0.50)
        line_items_per_order_p90 = _quantile(order_sizes, 0.90)

    if has_order_id:
        warning = "explicit_order_id_available"
    elif duplicate_customer_time_share > 0.0:
        warning = "no_order_id_customer_time_proxy_has_duplicates"
    else:
        warning = "no_order_id_preaggregated_or_proxy_orders"

    return {
        "has_explicit_order_id": bool(has_order_id),
        "order_id_column": str(order_col) if order_col is not None else None,
        "duplicate_row_share": duplicate_row_share,
        "duplicate_customer_time_share": duplicate_customer_time_share,
        "line_items_per_order_median": line_items_per_order_median,
        "line_items_per_order_p90": line_items_per_order_p90,
        "granularity_warning": warning,
    }


def _discrete_time_diagnostics(
    calib_txn: pd.DataFrame,
    split: SplitBundle,
    base_df: pd.DataFrame,
) -> dict[str, Any]:
    strict = base_df.loc[
        base_df["origin_quality"].isin(BGNBD_ELIGIBLE_ORIGIN_QUALITIES) & (~base_df["possible_left_censored"].astype(bool)),
        ["customer_id", "origin_time"],
    ].copy()
    if strict.empty:
        return {"candidate_periods": [], "selected_period_days": None, "is_candidate": False}

    merged = calib_txn.merge(strict, on="customer_id", how="inner", validate="many_to_one")
    if merged.empty:
        return {"candidate_periods": [], "selected_period_days": None, "is_candidate": False}

    merged["days_since_origin"] = (
        (pd.to_datetime(merged["order_time"]) - pd.to_datetime(merged["origin_time"]))
        .dt.total_seconds()
        .div(86_400.0)
    )
    merged = merged.loc[merged["days_since_origin"] > 0].copy()
    if merged.empty:
        return {"candidate_periods": [], "selected_period_days": None, "is_candidate": False}

    candidates: list[dict[str, Any]] = []
    for period_days in (7, 30):
        period_index = np.ceil(merged["days_since_origin"] / float(period_days)).astype(int)
        repeat_period_counts = merged.groupby(["customer_id", period_index], sort=False).size().astype(float)
        if repeat_period_counts.empty:
            candidates.append(
                {
                    "period_days": int(period_days),
                    "binary_incidence_share": float("nan"),
                    "customer_multi_order_period_share": float("nan"),
                    "repeat_period_customer_share": 0.0,
                    "median_repeat_periods_per_active_customer": float("nan"),
                    "n_customers_with_repeat_periods": 0,
                }
            )
            continue

        active_periods = repeat_period_counts.groupby(level=0).size().astype(float)
        binary_share = float((repeat_period_counts <= 1.0).mean())
        multi_order_customer_share = float((repeat_period_counts.groupby(level=0).max() > 1.0).mean())
        repeat_period_customer_share = float((active_periods >= 2.0).mean())
        candidates.append(
            {
                "period_days": int(period_days),
                "binary_incidence_share": binary_share,
                "customer_multi_order_period_share": multi_order_customer_share,
                "repeat_period_customer_share": repeat_period_customer_share,
                "median_repeat_periods_per_active_customer": float(active_periods.median()),
                "n_customers_with_repeat_periods": int(active_periods.size),
            }
        )

    selected = next(
        (
            candidate
            for candidate in candidates
            if float(candidate.get("binary_incidence_share", 0.0)) >= 0.97
            and float(candidate.get("customer_multi_order_period_share", 1.0)) <= 0.05
            and float(candidate.get("repeat_period_customer_share", 0.0)) >= 0.10
            and int(candidate.get("n_customers_with_repeat_periods", 0)) >= 100
        ),
        None,
    )
    return {
        "candidate_periods": candidates,
        "selected_period_days": int(selected["period_days"]) if selected is not None else None,
        "is_candidate": bool(selected is not None),
        "selection_rule": {
            "min_binary_incidence_share": 0.97,
            "max_customer_multi_order_period_share": 0.05,
            "min_repeat_period_customer_share": 0.10,
            "min_customers_with_repeat_periods": 100,
        },
    }


def _recommend_route(
    repeat: dict[str, Any],
    monetary: dict[str, Any],
    origin: dict[str, Any],
    granularity: dict[str, Any],
    discrete_time: dict[str, Any],
) -> dict[str, Any]:
    flags: list[str] = []
    warnings: list[str] = []

    if float(origin.get("possible_left_censored_share", 0.0)) >= 0.50 or float(origin.get("strict_origin_customer_share", 1.0)) < 0.50:
        flags.append("D_high_left_censoring")
        warnings.append("Large left-censored or non-strict-origin share; report strict-origin metrics separately and use empirical fallback for legacy customers.")

    holdout_active_share = float(repeat.get("holdout_active_customer_share", np.nan))
    if float(repeat.get("repeat_customer_share", 0.0)) < 0.20 or (np.isfinite(holdout_active_share) and holdout_active_share < 0.05):
        flags.append("C_sparse_repeat")
        warnings.append("Repeat-purchase signal is weak; low MAE may mainly reflect near-zero holdout purchases.")

    if float(monetary.get("aov_p99_p50_ratio", 0.0)) >= 10.0 or float(monetary.get("top_1pct_customer_revenue_share", 0.0)) >= 0.40:
        flags.append("B_robust_monetary")
        warnings.append("Monetary distribution is heavy-tailed; use winsorized or otherwise robust monetary modelling.")

    if bool(discrete_time.get("is_candidate", False)):
        flags.append("F_discrete_time")
        selected_period_days = discrete_time.get("selected_period_days")
        if selected_period_days is not None:
            warnings.append(
                f"Calibration transactions behave close to binary incidence at {int(selected_period_days)}-day opportunities; a discrete-time BG/BB route is a defensible alternative."
            )
        else:
            warnings.append("Calibration transactions behave close to binary incidence; a discrete-time BG/BB route is a defensible alternative.")

    if (not bool(granularity.get("has_explicit_order_id"))) and float(granularity.get("duplicate_customer_time_share", 0.0)) > 0.0:
        flags.append("E_order_proxy")
        warnings.append("No explicit order ID was found and customer-time duplicates exist; order-level aggregation should be verified.")

    if not flags:
        flags.append("A_standard_repeat_purchase_clv")

    priority = ["D_high_left_censoring", "C_sparse_repeat", "F_discrete_time", "B_robust_monetary", "E_order_proxy", "A_standard_repeat_purchase_clv"]
    primary = next(flag for flag in priority if flag in flags)
    route_names = {
        "A_standard_repeat_purchase_clv": "Route A: standard repeat-purchase CLV",
        "B_robust_monetary": "Route B: robust monetary CLV",
        "C_sparse_repeat": "Route C: sparse-repeat / one-shot dominated CLV",
        "D_high_left_censoring": "Route D: high left-censoring / legacy-heavy data",
        "E_order_proxy": "Route E: order-proxy data",
        "F_discrete_time": "Route F: discrete-time BG/BB order model",
    }
    return {
        "primary_route": primary,
        "primary_route_name": route_names[primary],
        "route_flags": flags,
        "warnings": warnings,
    }


def _quantile(values: pd.Series, q: float) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if values.empty:
        return float("nan")
    return float(values.quantile(q))


def _finite_max(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if values.empty:
        return float("nan")
    return float(values.max())


def _top_share(values: pd.Series, fraction: float) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    values = values.loc[values > 0]
    total = float(values.sum())
    if values.empty or total <= 0.0:
        return float("nan")
    n_top = max(1, int(np.ceil(len(values) * fraction)))
    top_sum = float(values.sort_values(ascending=False, kind="mergesort").head(n_top).sum())
    return top_sum / total


def _safe_ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0.0:
        return float("nan")
    return float(numerator / denominator)
