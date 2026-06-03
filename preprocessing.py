from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from config import PreprocessingConfig, WindowConfig
from contracts import BASE_COLS, ORIGIN_POLICIES, RAW_TXN_COLS, TRUTH_COLS, SplitBundle, assert_schema


SECONDS_PER_DAY = 86_400.0


def prepare_transactions(raw_txn_df: pd.DataFrame, cfg: PreprocessingConfig) -> pd.DataFrame:
    assert_schema(raw_txn_df, RAW_TXN_COLS, "raw_txn_df")

    txn = raw_txn_df.copy()
    txn = txn.dropna(subset=["customer_id", "order_time", "order_amount"])
    txn["order_time"] = pd.to_datetime(txn["order_time"], errors="coerce")
    txn["order_amount"] = pd.to_numeric(txn["order_amount"], errors="coerce")
    txn = txn.dropna(subset=["order_time", "order_amount"])

    if cfg.drop_non_positive_amount:
        txn = txn.loc[txn["order_amount"] > 0].copy()
    elif (txn["order_amount"] <= 0).any():
        raise ValueError("order_amount must be positive for BG/NBD + Gamma-Gamma modeling")

    if cfg.drop_duplicate_rows:
        txn = txn.drop_duplicates()

    txn = txn.sort_values(["order_time"], kind="mergesort").reset_index(drop=True)
    assert_schema(txn, RAW_TXN_COLS, "prepared transactions")
    if txn.empty:
        raise ValueError("No valid transactions remain after preprocessing")
    return txn


def split_transactions(txn_df: pd.DataFrame, window_cfg: WindowConfig) -> SplitBundle:
    assert_schema(txn_df, RAW_TXN_COLS, "txn_df")
    calib_end = pd.Timestamp(window_cfg.calib_end)
    if window_cfg.horizon_days <= 0:
        raise ValueError("horizon_days must be positive")

    calib_start = (
        pd.Timestamp(window_cfg.calib_start)
        if window_cfg.calib_start is not None
        else pd.Timestamp(txn_df["order_time"].min())
    )
    if calib_start > calib_end:
        raise ValueError("calib_start must be <= calib_end")

    holdout_end = calib_end + pd.Timedelta(days=int(window_cfg.horizon_days))
    all_cols = list(txn_df.columns)
    calib_txn = txn_df.loc[
        (txn_df["order_time"] >= calib_start) & (txn_df["order_time"] <= calib_end),
        all_cols,
    ].copy()
    holdout_txn = txn_df.loc[
        (txn_df["order_time"] > calib_end) & (txn_df["order_time"] <= holdout_end),
        all_cols,
    ].copy()

    customer_universe = pd.Index(calib_txn["customer_id"].drop_duplicates(), name="customer_id")
    if customer_universe.empty:
        raise ValueError("Calibration window contains no customers")

    return SplitBundle(
        calib_txn=calib_txn.reset_index(drop=True),
        holdout_txn=holdout_txn.reset_index(drop=True),
        customer_universe=customer_universe,
        calib_start=calib_start,
        calib_end=calib_end,
        holdout_end=holdout_end,
        horizon_days=int(window_cfg.horizon_days),
    )


def build_customer_base(
    calib_txn_df: pd.DataFrame,
    calib_end: pd.Timestamp,
    eps: float,
    window_cfg: WindowConfig | None = None,
    calib_start: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    assert_schema(calib_txn_df, RAW_TXN_COLS, "calib_txn_df")
    calib_end = pd.Timestamp(calib_end)
    if (calib_txn_df["order_time"] > calib_end).any():
        raise ValueError("calib_txn_df contains transactions after calib_end")

    origin_policy = window_cfg.origin_policy if window_cfg is not None else "cohort_first_observed"
    origin_col = window_cfg.origin_col if window_cfg is not None else None
    washout_days = int(window_cfg.washout_days) if window_cfg is not None else 90
    if origin_policy not in ORIGIN_POLICIES:
        raise ValueError(f"origin_policy must be one of {ORIGIN_POLICIES}; got {origin_policy!r}")
    if origin_policy in {"provided_true_first_purchase", "provided_registration_proxy"} and not origin_col:
        raise ValueError(f"origin_col is required when origin_policy={origin_policy!r}")
    if washout_days < 0:
        raise ValueError("washout_days must be non-negative")

    observable_start = (
        pd.Timestamp(calib_start)
        if calib_start is not None
        else pd.Timestamp(calib_txn_df["order_time"].min())
    )

    rows: list[dict[str, object]] = []
    sorted_txn = calib_txn_df.sort_values(["order_time"], kind="mergesort")
    for customer_id, group in sorted_txn.groupby("customer_id", sort=False):
        times = pd.to_datetime(group["order_time"]).reset_index(drop=True)
        amounts = group["order_amount"].astype(float).reset_index(drop=True)
        first_observed_order_time = pd.Timestamp(times.iloc[0])
        last_order_time = pd.Timestamp(times.iloc[-1])
        origin_time, origin_quality, possible_left_censored = _resolve_origin(
            group=group,
            customer_id=customer_id,
            first_observed_order_time=first_observed_order_time,
            last_order_time=last_order_time,
            calib_end=calib_end,
            observable_start=observable_start,
            origin_policy=origin_policy,
            origin_col=origin_col,
            washout_days=washout_days,
        )

        f = int(len(group))
        total_amount = float(amounts.sum())
        a_days = _days_between(calib_end, origin_time)
        r_days = _days_between(calib_end, last_order_time)
        x = max(f - 1, 0)
        tx = _days_between(last_order_time, origin_time) if x > 0 else 0.0
        avg_repeat_amount = float(amounts.iloc[1:].mean()) if x > 0 else np.nan

        rows.append(
            {
                "customer_id": customer_id,
                "origin_policy": origin_policy,
                "origin_quality": origin_quality,
                "possible_left_censored": bool(possible_left_censored),
                "first_observed_order_time": first_observed_order_time,
                "origin_time": origin_time,
                "first_order_time": first_observed_order_time,
                "last_order_time": last_order_time,
                "F": f,
                "M": total_amount,
                "avg_order_amount": float(amounts.mean()),
                "A": max(a_days, 0.0),
                "R": max(r_days, 0.0),
                "rho": max(r_days, 0.0) / (max(a_days, 0.0) + eps),
                "x": x,
                "tx": max(tx, 0.0),
                "T": max(a_days, 0.0),
                "avg_repeat_amount": avg_repeat_amount,
                "C": _compute_clumpiness(times, eps),
            }
        )

    base_df = pd.DataFrame(rows, columns=BASE_COLS)
    assert_schema(base_df, BASE_COLS, "base_df", unique_customer=True)
    return base_df


def build_holdout_truth(holdout_txn_df: pd.DataFrame, customer_universe: Iterable[object]) -> pd.DataFrame:
    assert_schema(holdout_txn_df, RAW_TXN_COLS, "holdout_txn_df")

    universe_df = pd.DataFrame({"customer_id": pd.Index(customer_universe)})
    if universe_df["customer_id"].duplicated().any():
        raise ValueError("customer_universe must contain unique customer_id values")

    if holdout_txn_df.empty:
        grouped = pd.DataFrame(columns=TRUTH_COLS)
    else:
        grouped = (
            holdout_txn_df.groupby("customer_id", sort=False)
            .agg(actual_orders_h=("order_amount", "size"), actual_revenue_h=("order_amount", "sum"))
            .reset_index()
        )

    truth = universe_df.merge(grouped, on="customer_id", how="left", validate="one_to_one")
    truth["actual_orders_h"] = truth["actual_orders_h"].fillna(0).astype(int)
    truth["actual_revenue_h"] = truth["actual_revenue_h"].fillna(0.0).astype(float)
    truth = truth.loc[:, TRUTH_COLS]
    assert_schema(truth, TRUTH_COLS, "truth_df", unique_customer=True)
    return truth


def _resolve_origin(
    *,
    group: pd.DataFrame,
    customer_id: object,
    first_observed_order_time: pd.Timestamp,
    last_order_time: pd.Timestamp,
    calib_end: pd.Timestamp,
    observable_start: pd.Timestamp,
    origin_policy: str,
    origin_col: str | None,
    washout_days: int,
) -> tuple[pd.Timestamp, str, bool]:
    if origin_policy == "cohort_first_observed":
        return first_observed_order_time, "observed_true_first_purchase", False

    if origin_policy == "observed_with_washout":
        washout_cutoff = observable_start + pd.Timedelta(days=washout_days)
        if first_observed_order_time <= washout_cutoff:
            return first_observed_order_time, "possible_left_censored", True
        return first_observed_order_time, "observed_after_washout", False

    if origin_col is None or origin_col not in group.columns:
        raise ValueError(f"origin_col {origin_col!r} is required in transactions for {origin_policy!r}")

    provided_origin = _single_customer_origin(group, origin_col, customer_id)
    if provided_origin is None:
        return first_observed_order_time, "unknown", True

    origin_time = pd.Timestamp(provided_origin)
    if origin_time > calib_end:
        raise ValueError(f"origin for customer {customer_id!r} is after calib_end")
    if origin_time > first_observed_order_time:
        raise ValueError(f"origin for customer {customer_id!r} is after first observed order")
    if origin_time > last_order_time:
        raise ValueError(f"origin for customer {customer_id!r} is after last observed order")

    if origin_policy == "provided_true_first_purchase":
        return origin_time, "provided_true_first_purchase", bool(origin_time < first_observed_order_time)
    if origin_policy == "provided_registration_proxy":
        return origin_time, "provided_registration_proxy", False

    raise ValueError(f"Unsupported origin_policy: {origin_policy!r}")


def _single_customer_origin(group: pd.DataFrame, origin_col: str, customer_id: object) -> pd.Timestamp | None:
    values = pd.to_datetime(group[origin_col], errors="coerce").dropna().drop_duplicates()
    if values.empty:
        return None
    if len(values) > 1:
        examples = [pd.Timestamp(value).isoformat() for value in values.head(3)]
        raise ValueError(f"origin_col {origin_col!r} has multiple values for customer {customer_id!r}: {examples}")
    return pd.Timestamp(values.iloc[0])


def _days_between(later: pd.Timestamp, earlier: pd.Timestamp) -> float:
    return float((pd.Timestamp(later) - pd.Timestamp(earlier)).total_seconds() / SECONDS_PER_DAY)


def _compute_clumpiness(times: pd.Series, eps: float) -> float:
    if len(times) < 2:
        return 0.0
    ordered = pd.to_datetime(times).sort_values(kind="mergesort").reset_index(drop=True)
    intervals = ordered.diff().dropna().dt.total_seconds().to_numpy(dtype=float) / SECONDS_PER_DAY
    if intervals.size == 0:
        return 0.0
    mean_interval = float(np.mean(intervals))
    if mean_interval < eps:
        return 0.0
    cv = float(np.std(intervals, ddof=0) / (mean_interval + eps))
    return float(cv / (1.0 + cv))
