# Customer Value Pipeline

A **Customer Lifetime Value (CLV)** prediction pipeline for e-commerce and subscription businesses. Transforms raw transaction data into actionable customer segments and future revenue forecasts.

## What It Does

1. **Origin policy** — Makes the customer lifecycle origin explicit (`cohort_first_observed`, provided origin fields, or washout-based left-censoring diagnostics).
2. **Assumption diagnostics** — Checks repeat-purchase signal, monetary tails, left-censoring, holdout activity, and order granularity before interpreting model results.
3. **Layering** — Segments customers into lifecycle layers (`new`, `growth`, `mature_active`, `risk`, plus optional `legacy_unknown`) based on recency, frequency, and age.
4. **Segmentation** — Applies K-Means clustering within each layer using RFM or RFM+C (clumpiness) features.
5. **Routed analysis** — Treats **BG/NBD + Gamma-Gamma** as the standard repeat-purchase route, not a universal default; sparse-repeat data can use a supervised hurdle model, binary-incidence / regular-opportunity data can use a discrete-time **BG/BB** order route, heavy-tail data can use robust monetary modelling, and legacy customers can use empirical fallback.
6. **Forecasting** — Predicts future orders and revenue per customer using the selected route, with an optional inner-validation calibration step to correct systematic monetary/revenue scale bias before final holdout evaluation; order-scale calibration is available but disabled by default because short validation windows can be seasonal.
7. **Evaluation** — Compares predictions against holdout data with MAE, RMSE, aggregate calibration ratios, Spearman ranking quality, repeat-purchase AUC/PR-AUC, Brier score, repeat-probability calibration, revenue capture, Lift curves, silhouette scores, segment revenue separation, strict-origin metrics, and simple baselines.

## Architecture

```
Raw Transactions → Preprocessing + Origin Resolution → Assumption Diagnostics → Routed Analysis → Forecasting → Evaluation
```

## Tech Stack

| Category | Technology |
|----------|-----------|
| Language | Python 3.11+ (validated with Python 3.14) |
| Data | pandas, numpy |
| ML | scikit-learn (K-Means, StandardScaler) |
| Stats | scipy (MLE optimization) |
| Viz | matplotlib, seaborn |
| Excel IO | openpyxl |

## Quick Start

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install runtime dependencies
python -m pip install -r requirements.txt

# Run a dependency-light CDNOW smoke check without plots
python experiments/cdnow/smoke.py

# Or use the packaged command after editable install
python -m pip install -e .
clv-cdnow-smoke
```

Full experiment runners:

```bash
# CDNOW result tables and visualizations
python experiments/cdnow/visualization.py \
  --data dataset/CDNOW_master.txt \
  --out outputs/my_run \
  --calib-end 1997-12-31 \
  --horizon-days 181

# For UCI Online Retail, also emit washout and monetary sensitivity tables
python experiments/online_retail/accuracy.py --run-sensitivity

# Screen candidate public datasets
python experiments/dataset_screening/main.py

# Validate routed alternatives on real-data stress scenarios
python experiments/route_validation/real_data_route_validation.py

# Build a recording-friendly demo package from live smoke output and prepared evidence
python demo/run_project_demo.py --recording
```

## Library Usage

```python
from config import PipelineConfig, WindowConfig
from contracts import RunSpec
from pipeline import CustomerValuePipeline

cfg = PipelineConfig(
    window=WindowConfig(
        calib_end="1997-12-31",
        horizon_days=181,
        origin_policy="cohort_first_observed",  # default for CDNOW-style cohort data
    ),
)
pipeline = CustomerValuePipeline(cfg)
result = pipeline.fit_predict(raw_transactions_df, RunSpec(
    name="my_run",
    segmentation_strategy="hybrid_rfmc",
    forecast_mode="stratified"
))
print(result.metrics)
```

Literature-driven robustness checks are available for the two main assumption risks highlighted in `literature/customer_base_papers/README.md`: finite-window origin uncertainty and monetary heavy tails.

```python
from sensitivity import run_monetary_sensitivity, run_washout_sensitivity

washout_table = run_washout_sensitivity(raw_transactions_df, cfg, washout_days=(30, 60, 90, 180))
monetary_table = run_monetary_sensitivity(raw_transactions_df, cfg, winsorize_quantiles=(None, 0.99, 0.995))
```

## Testing and Maintenance

```bash
python -m unittest discover -s tests -v

# Convenience wrappers
make test
make smoke
make demo
make clean
```

## Project Structure

```
├── pyproject.toml       # Editable install metadata and CLI entry points
├── requirements.txt     # Runtime dependencies
├── Makefile             # Common local commands: install, test, smoke, clean
├── config.py            # Configuration dataclasses
├── contracts.py         # Data schemas & contracts
├── preprocessing.py     # Data cleaning & feature engineering
├── diagnostics.py       # Assumption checks and route recommendation
├── routed.py            # Assumption-routed analysis selector
├── hurdle.py            # Sparse-repeat hurdle model
├── baselines.py         # Zero/global/customer-history baselines
├── layering.py          # Lifecycle layer assignment
├── segmentation.py      # K-Means behavioral clustering
├── forecasting.py       # BG/NBD + Gamma-Gamma prediction
├── evaluation.py        # Metrics & experiment comparison
├── sensitivity.py       # Washout and robust-monetary robustness tables
├── pipeline.py          # Main orchestrator
├── dataset/             # CDNOW demo data and data handling notes
├── experiments/         # Runnable experiments grouped by purpose
│   ├── cdnow/           # CDNOW smoke, visualization, benchmark, robustness scripts
│   ├── online_retail/   # UCI Online Retail experiment scripts
│   ├── dataset_screening/ # Public dataset screening CLI, loaders, runner, report
│   ├── route_validation/  # Real-data routed-family validation scenarios
│   └── sanity/          # Synthetic route sanity checks
└── outputs/             # Generated results & plots (gitignored)
```

## Dataset

Uses the **CDNOW** e-commerce dataset (~70K transactions) for demonstration. Place custom transaction CSVs under `dataset/` with columns: `customer_id`, `order_time`, `order_amount`.

Candidate datasets can be screened with:

```bash
python experiments/dataset_screening/main.py
```

The screening runner keeps raw archives under `dataset/raw/` or existing dataset folders, writes normalized test transactions and per-dataset metrics under `outputs/dataset_screening/<run_id>/`, and maintains `outputs/dataset_screening/latest_manifest.csv`, `latest_screening_summary.csv`, and `latest_dataset_quality_report.csv`. It compares the assumption-routed analysis, the special-case BG/NBD + Gamma-Gamma run, and zero/global/customer-history baselines, then writes a plain-language `dataset_quality_report.md` that separates main evidence, secondary evidence, stress-test datasets, diagnostic-only datasets, and duplicate mirrors. Kaggle and gated dunnhumby sources are skipped with a clear reason unless their archives are already present locally.

The routed mathematical framing is documented in `docs/routed_clv_mathematical_framework.md`. The reproducible CDNOW post-cleanup baseline is recorded in `docs/baseline_metrics.md`.
