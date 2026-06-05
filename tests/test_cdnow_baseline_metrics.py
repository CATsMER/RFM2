from __future__ import annotations

import sys
import unittest
from pathlib import Path

try:
    import pandas  # noqa: F401
except ModuleNotFoundError as exc:  # pragma: no cover
    raise unittest.SkipTest(f"missing runtime dependency: {exc.name}") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.cdnow_smoke import run_cdnow_smoke


EXPECTED_COUNTS = {
    "raw_transactions": 69_659,
    "calibration_customers": 23_502,
    "holdout_transactions": 12_700,
}

EXPECTED_METRICS = {
    "MAE_orders": 0.5471487162490358,
    "RMSE_orders": 1.294821717223907,
    "MAE_revenue": 21.53723733369288,
    "RMSE_revenue": 61.636185930834635,
    "Spearman_revenue": 0.38847423997277897,
    "Lift@10%": 5.617730816547149,
    "silhouette": 0.5554840683175103,
    "segment_revenue_separation": 0.14567832008089995,
}


class CDNOWBaselineMetricsTest(unittest.TestCase):
    def test_cdnow_smoke_matches_checkpoint_metrics(self) -> None:
        summary = run_cdnow_smoke()

        for key, expected in EXPECTED_COUNTS.items():
            self.assertEqual(summary[key], expected, key)

        metrics = summary["metrics"]
        for key, expected in EXPECTED_METRICS.items():
            self.assertAlmostEqual(metrics[key], expected, delta=1e-9, msg=key)


if __name__ == "__main__":
    unittest.main()
