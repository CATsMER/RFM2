# Experimental Findings: CDNOW Benchmark

This note records the current experimental evidence for the customer value pipeline. The purpose is not to claim that the proposed method wins on every metric. The goal is to make the comparison fair, state what the method improves, and keep the limitations visible.

## What we tested

The experiments use the CDNOW transaction dataset. Customers are split by time: the model only sees transactions up to the calibration end date and predicts revenue/orders in the following 181-day holdout window.

The main CDNOW run uses:

| Item | Value |
| --- | ---: |
| Raw transactions | 69,659 |
| Calibration customers | 23,502 |
| Holdout transactions | 12,700 |
| Calibration window | 1997-01-01 to 1997-12-31 |
| Holdout end | 1998-06-30 |
| Forecast horizon | 181 days |
| Origin policy | `cohort_first_observed` |

The robustness check also repeats the benchmark at three calibration cutoffs:

| Calibration end | Holdout end | Calibration customers | Holdout transactions |
| --- | --- | ---: | ---: |
| 1997-10-31 | 1998-04-30 | 23,500 | 13,889 |
| 1997-11-30 | 1998-05-30 | 23,502 | 13,079 |
| 1997-12-31 | 1998-06-30 | 23,502 | 12,700 |

## Methods compared

The experiments compare four groups of methods.

| Group | Method | Role in the experiment |
| --- | --- | --- |
| Simple baseline | Customer historical average | A strong simple benchmark using each customer's smoothed historical purchase rate and average order value. |
| Classic method | Global BG/NBD + Gamma-Gamma | The standard CLV reference model on repeat-purchase data. |
| Classic ablation | RFM layered BG/NBD + Gamma-Gamma | Lifecycle layering and RFM segmentation, without the clumpiness feature. |
| Proposed method | RFMC layered BG/NBD + Gamma-Gamma | Lifecycle layering and RFMC segmentation. |
| Proposed calibrated method | RFMC + conservative relative segment calibration | Uses RFMC segments to adjust revenue predictions by segment-level validation residuals, with shrinkage and clipping. |

The conservative relative calibration is important. Earlier absolute segment calibration improved top-k targeting but pushed total revenue too high. The relative version removes global validation bias first and only applies segment-level residual adjustment. This makes the calibration less aggressive.

## Main result on the standard CDNOW split

The single-split benchmark gives the clearest picture of the trade-off.

| Method | MAE revenue ↓ | RMSE revenue ↓ | Spearman revenue ↑ | Lift@10% ↑ | RevenueCapture@10% ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Customer historical average | 41.1884 | 72.8264 | **0.4416** | 5.5615 | 0.5563 |
| Classic global BG/NBD + Gamma-Gamma | 21.5870 | **58.6086** | 0.4320 | **5.6548** | **0.5657** |
| RFMC layered BG/NBD + Gamma-Gamma | 21.5372 | 61.6362 | 0.3885 | 5.6177 | 0.5620 |
| RFMC + absolute segment calibration | 24.5309 | 63.4959 | 0.4001 | 5.6536 | 0.5656 |
| RFMC + conservative relative segment calibration | **20.7785** | 61.8737 | 0.3950 | 5.6341 | 0.5636 |

The conservative RFMC calibration improves over the uncalibrated RFMC pipeline on 4 out of 5 key metrics in this split: MAE, Spearman, Lift@10%, and RevenueCapture@10%. It also beats the customer historical baseline on 4 out of 5 key metrics. The exception is Spearman ranking, where customer historical average remains strong.

Compared with the classic global BG/NBD + Gamma-Gamma model, the result is mixed. RFMC relative calibration has the best MAE revenue, but the classic model remains better on RMSE, Spearman, Lift@10%, and RevenueCapture@10%. The right interpretation is therefore “competitive with the classic model”, not “universally better than the classic model”.

## Why MAE alone is misleading

The zero forecast and very conservative forecasts can look good on MAE because most customers do not purchase during the holdout period. That does not mean they are useful for customer targeting.

For CLV use cases, ranking and top-k revenue capture matter. A method that finds high-value customers is more useful than a method that simply predicts near zero for everyone. This is why the evaluation uses MAE/RMSE together with Spearman correlation, Lift@10%, RevenueCapture@10%, repeat-purchase metrics, and aggregate calibration.

## RFMC contribution

The first benchmark showed that uncalibrated RFM layered and RFMC layered forecasts were almost identical. That means RFMC was not strongly affecting the prediction path when it was only used as a segmentation feature.

The segment-calibration ablation changes that. Once RFMC segments are used for conservative relative segment calibration, RFMC contributes to prediction:

| Comparison | Result |
| --- | --- |
| RFMC relative calibration vs uncalibrated RFMC | Wins on 4/5 key metrics in the standard split. |
| RFMC relative calibration vs RFM relative calibration | Wins on 3/5 key metrics in the standard split. |
| RFMC relative calibration vs customer historical average | Wins on 4/5 key metrics in the standard split. |
| RFMC relative calibration vs classic global BG/NBD + Gamma-Gamma | Wins on MAE only; classic remains stronger on several ranking/error metrics. |

This supports keeping RFMC as more than a visualization layer, but only when it is connected to forecasting through a calibrated segment-level adjustment.

## Robustness check

The robustness benchmark repeats the conservative relative calibration across 144 settings:

- 3 calibration cutoff dates;
- 4 shrinkage values: 500, 1000, 2000, 5000;
- 3 clip ranges: `[0.75, 1.50]`, `[0.50, 2.00]`, `[0.80, 1.25]`;
- 4 minimum segment-size thresholds: 50, 80, 120, 200.

The table below reports how often RFMC conservative relative calibration beats each comparator across the five key metrics: MAE revenue, RMSE revenue, Spearman revenue, Lift@10%, and RevenueCapture@10%.

| Comparator | Settings | Mean key-metric win rate | Settings with 3+ wins | Settings with 4+ wins |
| --- | ---: | ---: | ---: | ---: |
| Uncalibrated RFMC | 144 | 0.8361 | 136 | 130 |
| RFM relative calibrated | 144 | 0.4389 | 60 | 30 |
| Customer historical average | 144 | 0.8000 | 144 | 144 |
| Classic global BG/NBD + Gamma-Gamma | 144 | 0.5333 | 72 | 72 |

This is the strongest current evidence. RFMC conservative relative calibration is stable against uncalibrated RFMC and the simple customer-history baseline. Against classic BG/NBD + Gamma-Gamma, it is competitive but not consistently dominant.

## Second-dataset evidence: UCI Online Retail

CDNOW is useful, but it is a clean cohort-style benchmark. To make the FYP stronger, the same evidence chain was also tested on UCI Online Retail, a messier e-commerce dataset with 18,532 customer orders after invoice-line aggregation.

Two origin policies were tested:

| Origin policy | Calibration customers | Holdout orders | Main diagnostic point |
| --- | ---: | ---: | --- |
| `cohort_first_observed` | 3,362 | 6,642 | Treats first observed purchase as customer origin. |
| `observed_with_washout_60d` | 3,362 | 6,642 | Flags 37.9% of customers as possible left-censored; 2,089 customers remain eligible for BG/NBD. |

The main Online Retail results are:

| Origin policy | Method | MAE revenue ↓ | RMSE revenue ↓ | Spearman revenue ↑ | Lift@10% ↑ | RevenueCapture@10% ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cohort-first | Customer historical average | 717.21 | 2,903.11 | 0.4361 | 5.3297 | 0.5342 |
| cohort-first | Classic global BG/NBD + Gamma-Gamma | 577.53 | 2,761.93 | **0.5114** | **5.5648** | **0.5578** |
| cohort-first | RFMC layered BG/NBD + Gamma-Gamma | 564.82 | 2,725.29 | 0.4717 | 5.5024 | 0.5516 |
| cohort-first | RFMC + conservative relative segment calibration | **557.99** | **2,712.49** | 0.4879 | 5.5239 | 0.5537 |
| washout 60d | Customer historical average | 717.21 | 2,903.11 | 0.4361 | 5.3297 | 0.5342 |
| washout 60d | Classic global BG/NBD + Gamma-Gamma | 584.80 | **2,745.72** | **0.4995** | 5.5436 | 0.5557 |
| washout 60d | RFMC layered / routed stratified | **578.45** | 2,770.28 | 0.4467 | **5.5503** | **0.5563** |
| washout 60d | RFMC + conservative relative segment calibration | 578.66 | 2,758.27 | 0.4523 | 5.5417 | 0.5555 |

This second dataset strengthens the project in three ways.

First, the proposed RFMC calibrated method beats the customer-history baseline on all five key metrics under both origin policies. This directly addresses the concern that the project might not beat simple methods.

Second, under the cohort-first origin policy, RFMC conservative relative calibration improves over uncalibrated RFMC on all five key metrics and gives the best RMSE. That supports the claim that RFMC can add predictive value when connected to segment-level calibration.

Third, the washout run shows why assumption-aware diagnostics matter. When possible left-censoring is acknowledged, 37.9% of customers are no longer treated as clean BG/NBD customers. In that setting, RFMC calibration is less helpful, but the routed/RFMC stratified variant gives the best top-k targeting. This is useful FYP evidence because it shows the framework reporting origin-policy sensitivity rather than hiding it.

The classic model is still strong: it remains best for Spearman ranking under both origin policies and best for top-k targeting in the cohort-first run. The claim should stay measured.

## Real-data route validation

A real-data route validation runner now checks the route family beyond synthetic sanity cases. The thesis-facing interpretation is selective: Route A, Route F and Route E are the main route evidence; Route B, C and D are retained as boundary checks.

| Route role | Scenario | Main result | Interpretation |
| --- | --- | --- | --- |
| Route A standard CLV | CDNOW standard orders | RFMC standard route reduces MAE revenue from 41.22 to 21.50 relative to customer-history baseline | Stable main empirical route |
| Route F discrete time | CDNOW weekly incidence panel | BG/BB reduces MAE revenue from 22.68 to 20.33 and improves RepeatAUC from 0.747 to 0.801 relative to Route A | Strongest non-standard predictive route |
| Route E order granularity | UCI invoice aggregation vs line-item proxy | Invoice aggregation improves MAE revenue from 721.31 to 564.83 and RevenueCapture@10% from 0.338 to 0.552 | Strong diagnostic evidence for order construction |

Boundary results:

- Route B robust monetary is triggered on a high-tail UCI customer slice, but the current winsorized route does not beat the customer-history baseline.
- Route C sparse-repeat hurdle runs on a CDNOW one-order customer slice, but repeat AUC is close to 0.50.
- Route D left-censoring fallback is triggered under a UCI 90-day washout stress test and is useful mainly for strict-origin reporting.

The useful claim is not that every route improves prediction. The useful claim is that the framework can separate predictive routes, data diagnostics and boundary cases instead of treating every transaction table as clean input for one model.

## What we can claim

The current evidence supports this claim:

> Across CDNOW robustness checks, a second Online Retail benchmark and real-data route validation, the framework improves over uncalibrated RFMC and simple customer-history baselines in the main evidence chain, while Route F and Route E show clear value for non-standard data conditions. The framework remains competitive rather than universally dominant against classic BG/NBD + Gamma-Gamma.

A slightly longer thesis-style version:

> The proposed framework improves CLV modelling by combining assumption-aware diagnostics, lifecycle layering, RFMC segmentation, conservative segment-level calibration and selected routed alternatives. On CDNOW, RFMC calibration consistently improves over the uncalibrated RFMC pipeline and simple customer-history baselines across sensitivity settings. On Online Retail, it also beats the customer-history baseline under both origin policies and improves over uncalibrated RFMC under cohort-first origin. The route validation study adds two focused findings: BG/BB is useful when the data is represented as discrete purchase incidence, and order-granularity errors materially damage CLV prediction. The framework remains competitive with the classic BG/NBD + Gamma-Gamma model, but does not uniformly outperform it on all predictive and ranking metrics.

## What we should not claim

Avoid these claims:

- “The proposed model is universally more accurate than BG/NBD + Gamma-Gamma.”
- “RFMC alone improves forecasting accuracy.”
- “The method beats all simple and classic methods on all metrics.”
- “Every route in the family improves predictive performance.”

The evidence does not support those statements. RFMC only becomes useful for prediction when the segment information is used in the conservative relative calibration step.

## Limitations

The main limitation is that CDNOW is a cohort-style dataset that fits the assumptions of classic BG/NBD + Gamma-Gamma relatively well. That makes it a hard dataset on which to beat the classic model. This is not a weakness of the experiment; it makes the comparison fair, but it also means the strongest contribution is not “destroying the classic model on its home ground”.

The more defensible contribution is robustness and interpretability:

- the pipeline checks whether CLV assumptions are appropriate;
- it separates lifecycle layers and behavioral segments;
- it reports when fallback or routed methods are needed;
- it shows that RFMC segments can improve calibrated revenue targeting over simple and uncalibrated alternatives.

Further evidence should come from heterogeneous datasets where left-censoring, sparse repeat purchases, or heavy-tailed monetary values make the classic model less reliable.

## Reproducibility

The main scripts are:

```bash
cd RFM2

# Single-split method comparison
.venv/bin/python experiments/cdnow/method_benchmark.py \
  --out outputs/cdnow_method_benchmark

# Segment calibration ablation
.venv/bin/python experiments/cdnow/segment_calibration_benchmark.py \
  --out outputs/cdnow_segment_calibration_benchmark

# Robustness grid over windows and calibration hyperparameters
.venv/bin/python experiments/cdnow/rfmc_robustness.py \
  --out outputs/cdnow_rfmc_robustness

# Second-dataset benchmark on UCI Online Retail
.venv/bin/python experiments/online_retail/second_dataset_benchmark.py \
  --out outputs/online_retail_second_dataset_benchmark

# Real-data route validation
.venv/bin/python experiments/route_validation/real_data_route_validation.py \
  --out outputs/route_validation_real_data \
  --maxiter 120

# Test suite
.venv/bin/python -m unittest discover -s tests -v
```

Generated reports:

- `outputs/cdnow_method_benchmark/benchmark_report.md`
- `outputs/cdnow_segment_calibration_benchmark/benchmark_report.md`
- `outputs/cdnow_rfmc_robustness/robustness_report.md`
- `outputs/online_retail_second_dataset_benchmark/benchmark_report.md`
- `outputs/route_validation_real_data/route_validation_report.md`
