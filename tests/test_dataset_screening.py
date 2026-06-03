from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

try:
    import pandas as pd
except ModuleNotFoundError as exc:  # pragma: no cover
    raise unittest.SkipTest(f"missing runtime dependency: {exc.name}") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.dataset_screening import (
    _clean_screening_transactions,
    infer_window,
    load_dunnhumby_complete_journey,
    load_olist,
)


class DatasetScreeningLoaderTest(unittest.TestCase):
    def test_olist_loader_builds_customer_transactions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "olist.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(
                    "olist_orders_dataset.csv",
                    "order_id,customer_id,order_status,order_purchase_timestamp\n"
                    "o1,c1,delivered,2017-01-01 10:00:00\n"
                    "o2,c2,canceled,2017-01-02 10:00:00\n",
                )
                archive.writestr(
                    "olist_customers_dataset.csv",
                    "customer_id,customer_unique_id\n"
                    "c1,u1\n"
                    "c2,u2\n",
                )
                archive.writestr(
                    "olist_order_items_dataset.csv",
                    "order_id,order_item_id,price,freight_value\n"
                    "o1,1,10.50,1.50\n"
                    "o1,2,5.00,0.00\n"
                    "o2,1,7.00,2.00\n",
                )

            loaded = load_olist(archive_path)

        self.assertEqual(loaded.to_dict(orient="records"), [
            {
                "customer_id": "u1",
                "order_time": pd.Timestamp("2017-01-01 10:00:00"),
                "order_amount": 17.0,
            }
        ])

    def test_dunnhumby_loader_groups_baskets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "dunnhumby.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(
                    "nested/transaction_data.csv",
                    "household_key,BASKET_ID,DAY,SALES_VALUE\n"
                    "1,10,2,3.25\n"
                    "1,10,2,4.75\n"
                    "2,11,3,5.00\n",
                )

            loaded = load_dunnhumby_complete_journey(archive_path).sort_values("customer_id").reset_index(drop=True)

        self.assertEqual(list(loaded["customer_id"]), ["1", "2"])
        self.assertEqual(list(loaded["order_amount"]), [8.0, 5.0])
        self.assertEqual(list(loaded["order_time"]), [pd.Timestamp("2000-01-03"), pd.Timestamp("2000-01-04")])

    def test_infer_window_uses_holdout_before_max_date(self) -> None:
        raw = pd.DataFrame(
            {
                "customer_id": ["a", "b", "c"],
                "order_time": ["2020-01-01", "2020-03-01", "2020-05-30"],
                "order_amount": [1, 2, 3],
            }
        )

        calib_end, horizon = infer_window(_clean_screening_transactions(raw), preferred_horizon_days=91)

        self.assertEqual(horizon, 30)
        self.assertEqual(calib_end, pd.Timestamp("2020-04-30"))


if __name__ == "__main__":
    unittest.main()
