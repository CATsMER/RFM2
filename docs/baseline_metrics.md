# CDNOW Baseline Metrics

This file records the reproducible post-cleanup baseline for the customer value pipeline. The generated output files are intentionally kept under `outputs/` and ignored by version control; this document keeps the stable summary that should be compared after future refactors.

## Run Context

| Item | Value |
| --- | --- |
| Date | 2026-06-05 |
| Dataset | `dataset/CDNOW_master.txt` |
| Raw transactions | 69,659 |
| Calibration customers | 23,502 |
| Holdout transactions | 12,700 |
| Calibration end | 1997-12-31 |
| Forecast horizon | 181 days |
| Segmentation | `hybrid_rfmc` |
| Forecast mode | `stratified` |
| Output directory | `outputs/cdnow_baseline` |

## Commands

```bash
cd RFM2
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python experiments/cdnow_temp_visualization.py --out outputs/cdnow_baseline
.venv/bin/python -m unittest discover -s tests -v
```

## Baseline Metrics

| Metric | Value |
| --- | ---: |
| MAE_orders | 0.5471487162490358 |
| RMSE_orders | 1.294821717223907 |
| MAE_revenue | 21.53723733369288 |
| RMSE_revenue | 61.63618593083464 |
| Spearman_revenue | 0.3884742399727789 |
| Lift@10% | 5.617730816547149 |
| silhouette | 0.5554840683175103 |
| segment_revenue_separation | 0.1456783200808999 |
| aggregate_order_calibration | None |
| aggregate_revenue_calibration | None |

## Generated Artifacts

The full run produced these local artifacts under `outputs/cdnow_baseline/`:

- `cdnow_result.csv`
- `cdnow_truth.csv`
- `cdnow_full_for_plots.csv`
- `cdnow_metrics.csv`
- `topk_lift_payload.csv`
- `01_layer_distribution.png`
- `02_layer_vs_behavior_boxplot.png`
- `03_cluster_pca.png`
- `04_forecast_vs_actual.png`
- `05_lift_curve.png`

## Acceptance Check

After packaging or code-structure refactors, rerun the commands above. The tests should pass, and the scalar metrics should remain unchanged unless the refactor intentionally changes model logic, data windows, random seeds, or evaluation formulas.
