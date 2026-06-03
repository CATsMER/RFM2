from __future__ import annotations

import sys
import unittest
from pathlib import Path

try:
    import pandas as pd
except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard for bare environments
    raise unittest.SkipTest(f"missing runtime dependency: {exc.name}") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ForecastingConfig, LayeringConfig, PipelineConfig, SegmentationConfig, WindowConfig
from contracts import RunSpec
from layering import LayerAssigner
from pipeline import CustomerValuePipeline
from preprocessing import build_customer_base, prepare_transactions, split_transactions


class OriginAwarePipelineTest(unittest.TestCase):
    def test_cohort_first_observed_origin_is_default(self) -> None:
        raw = pd.DataFrame(
            [
                {"customer_id": "c1", "order_time": "2020-01-01", "order_amount": 10.0},
                {"customer_id": "c1", "order_time": "2020-01-11", "order_amount": 12.0},
                {"customer_id": "c2", "order_time": "2020-01-06", "order_amount": 20.0},
            ]
        )
        cfg = PipelineConfig(window=WindowConfig(calib_end="2020-01-31", horizon_days=30))

        txn = prepare_transactions(raw, cfg.preprocessing)
        split = split_transactions(txn, cfg.window)
        base = build_customer_base(
            split.calib_txn,
            split.calib_end,
            cfg.preprocessing.eps,
            window_cfg=cfg.window,
            calib_start=split.calib_start,
        )

        self.assertEqual(set(base["origin_policy"]), {"cohort_first_observed"})
        self.assertEqual(set(base["origin_quality"]), {"observed_true_first_purchase"})
        self.assertFalse(base["possible_left_censored"].any())

        c1 = base.set_index("customer_id").loc["c1"]
        self.assertEqual(c1["F"], 2)
        self.assertEqual(c1["x"], 1)
        self.assertAlmostEqual(float(c1["T"]), 30.0)
        self.assertAlmostEqual(float(c1["A"]), 30.0)
        self.assertAlmostEqual(float(c1["tx"]), 10.0)
        self.assertEqual(pd.Timestamp(c1["origin_time"]), pd.Timestamp("2020-01-01"))

    def test_observed_with_washout_flags_legacy_unknown_layer(self) -> None:
        raw = pd.DataFrame(
            [
                {"customer_id": "legacy", "order_time": "2020-01-01", "order_amount": 10.0},
                {"customer_id": "legacy", "order_time": "2020-02-01", "order_amount": 11.0},
                {"customer_id": "screened", "order_time": "2020-03-01", "order_amount": 20.0},
                {"customer_id": "screened", "order_time": "2020-04-01", "order_amount": 21.0},
            ]
        )
        cfg = PipelineConfig(
            window=WindowConfig(
                calib_end="2020-05-01",
                horizon_days=30,
                origin_policy="observed_with_washout",
                washout_days=30,
            ),
            layering=LayeringConfig(left_censored_handling="legacy_unknown"),
        )

        txn = prepare_transactions(raw, cfg.preprocessing)
        split = split_transactions(txn, cfg.window)
        base = build_customer_base(
            split.calib_txn,
            split.calib_end,
            cfg.preprocessing.eps,
            window_cfg=cfg.window,
            calib_start=split.calib_start,
        )
        layer = LayerAssigner(cfg.layering).fit_transform(base).data.set_index("customer_id")
        by_customer = base.set_index("customer_id")

        self.assertTrue(bool(by_customer.loc["legacy", "possible_left_censored"]))
        self.assertEqual(by_customer.loc["legacy", "origin_quality"], "possible_left_censored")
        self.assertEqual(layer.loc["legacy", "layer"], "legacy_unknown")

        self.assertFalse(bool(by_customer.loc["screened", "possible_left_censored"]))
        self.assertEqual(by_customer.loc["screened", "origin_quality"], "observed_after_washout")
        self.assertNotEqual(layer.loc["screened", "layer"], "legacy_unknown")

    def test_end_to_end_pipeline_outputs_origin_fields_and_metrics(self) -> None:
        raw = _synthetic_transactions(n_customers=90)
        cfg = PipelineConfig(
            window=WindowConfig(calib_end="2020-08-01", horizon_days=60),
            segmentation=SegmentationConfig(min_customers_to_cluster=999, min_cluster_size=10),
            forecasting=ForecastingConfig(
                min_customers_per_layer_bg=10,
                min_repeat_customers_per_layer_gg=5,
                maxiter=25,
            ),
        )
        spec = RunSpec(name="smoke", segmentation_strategy="hybrid_rfmc", forecast_mode="stratified")

        run = CustomerValuePipeline(cfg).fit_predict(raw, spec)

        expected_cols = {
            "customer_id",
            "origin_policy",
            "origin_quality",
            "possible_left_censored",
            "first_observed_order_time",
            "origin_time",
            "layer",
            "segment",
            "expected_orders_h",
            "expected_avg_order_amount",
            "expected_revenue_h",
            "order_model_source",
            "amount_model_source",
        }
        self.assertTrue(expected_cols.issubset(run.result_df.columns))
        self.assertEqual(len(run.result_df), raw.loc[pd.to_datetime(raw["order_time"]) <= pd.Timestamp("2020-08-01"), "customer_id"].nunique())
        self.assertIn("origin", run.diagnostics)
        self.assertEqual(run.diagnostics["origin"]["n_customers_excluded_from_bgnbd"], 0)
        self.assertIn("MAE_orders", run.metrics)
        self.assertIn("MAE_orders_strict_origin", run.metrics)
        self.assertGreaterEqual(run.result_df["expected_revenue_h"].min(), 0.0)


def _synthetic_transactions(n_customers: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for customer_idx in range(1, n_customers + 1):
        customer_id = f"c{customer_idx:03d}"
        first_order = pd.Timestamp("2020-01-01") + pd.Timedelta(days=customer_idx % 45)
        n_calib_orders = 1 + (customer_idx % 4)
        for order_idx in range(n_calib_orders):
            rows.append(
                {
                    "customer_id": customer_id,
                    "order_time": first_order + pd.Timedelta(days=28 * order_idx),
                    "order_amount": float(10 + customer_idx % 11 + order_idx),
                }
            )
        if customer_idx % 3 == 0:
            rows.append(
                {
                    "customer_id": customer_id,
                    "order_time": pd.Timestamp("2020-08-15") + pd.Timedelta(days=customer_idx % 20),
                    "order_amount": float(18 + customer_idx % 9),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    unittest.main()
