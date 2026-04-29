from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from config import PreprocessingConfig, WindowConfig
from contracts import BASE_COLS, RAW_TXN_COLS, TRUTH_COLS, SplitBundle, assert_schema


SECONDS_PER_DAY = 86_400.0


def prepare_transactions(raw_txn_df: pd.DataFrame, cfg: PreprocessingConfig) -> pd.DataFrame:
    assert_schema(raw_txn_df, RAW_TXN_COLS, "raw_txn_df")

    txn = raw_txn_df.loc[:, RAW_TXN_COLS].copy()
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

    holdout_end = calib_end + pd.Timedelta(days=int(window_cfg.horizon_days))
    calib_txn = txn_df.loc[txn_df["order_time"] <= calib_end, RAW_TXN_COLS].copy()
    holdout_txn = txn_df.loc[
        (txn_df["order_time"] > calib_end) & (txn_df["order_time"] <= holdout_end),
        RAW_TXN_COLS,
    ].copy()

    customer_universe = pd.Index(calib_txn["customer_id"].drop_duplicates(), name="customer_id")
    if customer_universe.empty:
        raise ValueError("Calibration window contains no customers")

    return SplitBundle(
        calib_txn=calib_txn.reset_index(drop=True),
        holdout_txn=holdout_txn.reset_index(drop=True),
        customer_universe=customer_universe,
        calib_end=calib_end,
        holdout_end=holdout_end,
        horizon_days=int(window_cfg.horizon_days),
    )


def build_customer_base(calib_txn_df: pd.DataFrame, calib_end: pd.Timestamp, eps: float) -> pd.DataFrame:
    assert_schema(calib_txn_df, RAW_TXN_COLS, "calib_txn_df")
    calib_end = pd.Timestamp(calib_end)
    if (calib_txn_df["order_time"] > calib_end).any():
        raise ValueError("calib_txn_df contains transactions after calib_end")

    rows: list[dict[str, object]] = []
    sorted_txn = calib_txn_df.sort_values(["order_time"], kind="mergesort")
    for customer_id, group in sorted_txn.groupby("customer_id", sort=False):
        times = pd.to_datetime(group["order_time"]).reset_index(drop=True)
        amounts = group["order_amount"].astype(float).reset_index(drop=True)
        first_order_time = times.iloc[0]
        last_order_time = times.iloc[-1]

        f = int(len(group))
        total_amount = float(amounts.sum())
        a_days = _days_between(calib_end, first_order_time)
        r_days = _days_between(calib_end, last_order_time)
        x = max(f - 1, 0)
        tx = _days_between(last_order_time, first_order_time) if x > 0 else 0.0
        avg_repeat_amount = float(amounts.iloc[1:].mean()) if x > 0 else np.nan

        rows.append(
            {
                "customer_id": customer_id,
                "first_order_time": first_order_time,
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
