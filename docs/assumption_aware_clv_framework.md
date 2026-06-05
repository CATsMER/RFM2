# Assumption-Aware CLV Framework

## Why the model should be assumption-aware

The goal is not to build a separate model for every dataset type. That would be hard to justify with a small number of datasets and would look like post-hoc tailoring. The safer and more general claim is that repeat-purchase CLV models should only be applied after their assumptions have been checked.

This framework treats BG/NBD + Gamma-Gamma as a strong, interpretable base model, but not as a universal default. Each dataset first passes through a diagnostic layer. The diagnostics are tied to the assumptions required by the model, not to the names or categories of the datasets tested in this project. When an assumption is weak or violated, the framework applies a predefined correction, fallback, or warning.

The contribution is therefore:

> A transaction-data CLV framework that makes model assumptions explicit, diagnoses assumption violations before modelling, and chooses robust modelling and evaluation strategies according to those diagnostics.

This is more defensible than claiming that one fixed model works equally well across all e-commerce and retail datasets.

## Core assumptions and diagnostics

### 1. Repeat-purchase signal

BG/NBD estimates customer purchase frequency from repeated events. If most customers only purchase once, the model may obtain low error by predicting near-zero future purchases for everyone, but this does not mean it has learned a meaningful CLV ranking.

Diagnostics:

- `repeat_customer_share`: share of customers with at least two calibration transactions.
- `one_time_customer_share`: share of customers with exactly one transaction.
- `orders_per_customer_median` and `orders_per_customer_p90`.
- `holdout_active_customer_share`: share of calibration customers with at least one holdout purchase.

Interpretation:

- High repeat share: BG/NBD is likely informative.
- Very high one-time share: use BG/NBD cautiously; emphasize repeat-probability and ranking diagnostics rather than MAE alone.

### 2. Customer origin and left-censoring

CLV features such as age, recency, and frequency depend on knowing when a customer lifecycle begins. In ordinary transaction windows, the first observed transaction is often not the true first purchase. Treating it as true origin can make old customers look artificially new.

Diagnostics:

- `possible_left_censored_share` under an observed-with-washout policy.
- `strict_origin_customer_count` and `strict_origin_customer_share`.
- Difference between all-customer metrics and strict-origin metrics.

Interpretation:

- Low left-censoring: standard repeat-purchase modelling is more reliable.
- High left-censoring: report strict-origin metrics separately and use a legacy-customer fallback rather than pretending all first observed purchases are true first purchases.

### 3. Monetary stability

Gamma-Gamma assumes that customer average order value is positive and relatively stable, and that the monetary process is separable from the frequency process. Heavy-tailed order amounts, wholesale buyers, refunds, and duplicated line amounts can break this assumption.

Diagnostics:

- AOV median, P90, P99, and max.
- `aov_p99_p50_ratio`.
- top 1% and top 10% order revenue share.
- top 1% and top 10% customer revenue share.
- predicted/actual total revenue ratio.

Interpretation:

- Moderate tail: Gamma-Gamma can be used directly.
- Strong tail: use robust monetary modelling, such as winsorized AOV, log-scale modelling, or separate high-value customer handling.

### 4. Transaction granularity

BG/NBD models repeat purchase events, so the input must represent orders or baskets. Line-item data must be aggregated to order level. If no reliable order identifier exists, customer+timestamp aggregation is only a proxy and should be flagged.

Diagnostics:

- Presence of order/invoice/basket ID.
- Number of line items per order before aggregation.
- Duplicate row and duplicate order checks.
- Availability of cancellation/refund/status fields.

Interpretation:

- Clear order ID: suitable for CLV modelling after aggregation.
- Missing order ID: model can run, but results should be marked as order-proxy based.

### 5. Forecast calibration and ranking quality

A model may rank customers well but predict total revenue poorly, or vice versa. CLV evaluation must separate point accuracy, aggregate calibration, and ranking quality.

Diagnostics:

- `MAE_orders`, `RMSE_orders`, `MAE_revenue`, `RMSE_revenue`.
- predicted/actual total orders ratio.
- predicted/actual total revenue ratio.
- Spearman correlation between predicted and actual revenue.
- repeat-purchase AUC / PR-AUC, Brier score, and repeat-probability calibration error.
- `Lift@10%`, `Lift@20%`, and top-k revenue capture.
- strict-origin versions of the same metrics.

Interpretation:

- Ranking good, calibration poor: useful for prioritization, not precise revenue budgeting.
- Calibration good, ranking weak: useful for aggregate planning, not targeted marketing.
- Both weak: model assumptions likely violated or features insufficient.

## Model routing rules

These are not dataset-specific categories. They are assumption checks with predetermined responses.

### Route A: Standard repeat-purchase CLV

Use when:

- repeat purchase signal is sufficient;
- left-censoring is low or controlled by washout;
- order IDs are clear;
- monetary tail is not extreme.

Model:

- lifecycle layering with observed-with-washout origin policy;
- RFM/RFMC segmentation as descriptive structure;
- BG/NBD for expected orders;
- Gamma-Gamma for expected average order value.

Report:

- full metrics and strict-origin metrics;
- lift and revenue calibration;
- washout sensitivity for finite-window data, e.g. 30 / 60 / 90 / 180 days.

### Route B: Robust monetary CLV

Use when:

- purchase frequency modelling is acceptable;
- monetary distribution is heavy-tailed or wholesale-like.

Model changes:

- winsorize order amounts or customer AOV at a predeclared percentile, e.g. P99 or P99.5;
- optionally fit monetary model on `log1p(order_amount)` and back-transform with bias correction;
- separate high-value customers into a monitored segment rather than allowing them to dominate global parameters;
- calibrate predicted revenue totals on the calibration window or via rolling validation.

Report:

- raw revenue metrics;
- robust revenue metrics;
- impact of clipping/log transform on top-k ranking and total revenue calibration;
- a sensitivity table, e.g. raw / P99 / P99.5, so that heavy-tail conclusions do not depend on one arbitrary cutoff.

### Route C: Sparse-repeat / one-shot dominated CLV

Use when:

- one-time customers dominate;
- holdout active customer share is very low;
- BG/NBD produces low MAE but weak ranking value.

Model changes:

- use a hurdle structure:
  1. probability of repeat purchase in the horizon;
  2. expected number of orders conditional on repeat;
  3. expected revenue conditional on repeat;
- compare against RFM and historical-average baselines;
- avoid interpreting low MAE as strong CLV performance.

Report:

- repeat classification AUC / PR-AUC;
- Brier score and calibration error for repeat probability;
- top-k capture;
- calibration curve of repeat probability;
- MAE only as a secondary metric.

### Route D: High left-censoring / legacy-heavy data

Use when:

- a large share of customers appear near the observable start;
- strict-origin subset is small;
- `legacy_unknown` dominates lifecycle layers.

Model changes:

- fit BG/NBD only on strict-origin customers;
- use separate empirical fallback for legacy customers, e.g. recency bucket averages, historical purchase rate, or a simple supervised model;
- report full-population metrics and strict-origin metrics separately.

Report:

- left-censoring share;
- strict-origin sample size;
- performance gap between strict-origin and full-population evaluation.

### Route E: Order-proxy data

Use when:

- there is no explicit order ID;
- orders are approximated by customer+timestamp or customer+day;
- source tables are star-schema facts rather than direct order logs.

Model changes:

- mark the dataset as order-proxy based;
- aggregate conservatively;
- avoid using it as primary evidence unless sensitivity checks show stable results.

Report:

- aggregation rule;
- number of proxy orders;
- sensitivity to alternative aggregation windows.

### Route F: Discrete-time / binary-incidence repeat behavior

Use when:

- customer activity is naturally observed as regular opportunities, such as weekly, monthly, campaign, or annual response windows;
- within-period multiplicity is low enough that purchase incidence is close to binary;
- a continuous-time Poisson flow assumption is harder to defend than a period-by-period incidence view.

Model changes:

- replace the continuous-time BG/NBD order model with a discrete-time BG/BB order model;
- keep the monetary component and origin diagnostics separate from the order-incidence choice;
- report the selected period length and the share of customer-periods that remain binary after aggregation.

Report:

- selected period length;
- binary-incidence share;
- customer share with multiple orders in the same period;
- comparison against the continuous-time route on the same holdout window.

## Recommended implementation roadmap

### Step 1: Add a dataset diagnostics module

Create a reusable diagnostic function that takes normalized transactions and optional raw metadata, then produces a diagnostic report with:

- customer repeat statistics;
- amount distribution and revenue concentration;
- time span and holdout coverage;
- left-censoring diagnostics;
- order granularity warnings;
- recommended modelling route.

This should run before the CLV pipeline, not after results are known.

### Step 2: Add robust monetary options

Add configuration options for:

- amount winsorization percentile;
- log-scale monetary modelling;
- high-value customer flagging;
- calibration of predicted revenue totals.

This directly targets the largest observed weakness: unstable revenue prediction under heavy-tailed monetary distributions.

### Step 3: Expand evaluation metrics

Add:

- predicted/actual total order ratio;
- predicted/actual total revenue ratio;
- Spearman rank correlation;
- top-k revenue capture;
- repeat-purchase classification metrics;
- strict-origin versions where applicable.

These metrics prevent misleading conclusions from low MAE on one-shot datasets.

### Step 4: Improve legacy customer handling

Replace simple global fallback for `legacy_unknown` customers with a separate fallback estimator, such as:

- recency-frequency bucket averages;
- empirical purchase rate by lifecycle bucket;
- simple regularized regression or tree model using RFM/RFMC features.

The fallback should be reported explicitly and not mixed silently with BG/NBD estimates.

### Step 5: Add sparse-repeat route

For datasets where repeat signal is weak, add a two-stage hurdle model. This makes the framework useful even when BG/NBD assumptions are not sufficiently supported.

### Step 6: Validate with ablations

For every dataset, compare:

1. fixed BG/NBD + Gamma-Gamma;
2. assumption-aware routed model;
3. RFM baseline;
4. historical average baseline.

The claim should be stability and interpretability across heterogeneous datasets, not guaranteed dominance on every metric.

## How to present the generality claim

Avoid claiming:

> The proposed model is universally more accurate on all transaction datasets.

Use:

> The proposed framework improves the robustness and interpretability of CLV modelling across heterogeneous transaction datasets by explicitly diagnosing whether the assumptions of repeat-purchase CLV models are satisfied, and by applying predefined corrections or fallbacks when those assumptions are violated.

This is a stronger and more defensible contribution. It does not require a large taxonomy of dataset types. It only requires showing that the diagnostic dimensions are derived from the theory of the model and that the resulting framework prevents common misuses of BG/NBD + Gamma-Gamma.
