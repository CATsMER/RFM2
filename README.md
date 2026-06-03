# Customer Value Pipeline

A **Customer Lifetime Value (CLV)** prediction pipeline for e-commerce and subscription businesses. Transforms raw transaction data into actionable customer segments and future revenue forecasts.

## What It Does

1. **Origin policy** — Makes the customer lifecycle origin explicit (`cohort_first_observed`, provided origin fields, or washout-based left-censoring diagnostics).
2. **Layering** — Segments customers into lifecycle layers (`new`, `growth`, `mature_active`, `risk`, plus optional `legacy_unknown`) based on recency, frequency, and age.
3. **Segmentation** — Applies K-Means clustering within each layer using RFM or RFM+C (clumpiness) features.
4. **Forecasting** — Predicts future orders and revenue per customer using the **BG/NBD** (Beta-Geometric/Negative Binomial Distribution) model for purchase frequency and the **Gamma-Gamma** model for average order value.
5. **Evaluation** — Compares predictions against holdout data with MAE, RMSE, Lift curves, silhouette scores, segment revenue separation, and strict-origin metrics when applicable.

## Architecture

```
Raw Transactions → Preprocessing + Origin Resolution → Layering → Segmentation → Forecasting → Evaluation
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
pip install -r requirements.txt

# Run standard experiment
python experiments/cdnow_temp_visualization.py
```

With custom parameters:

```bash
python experiments/cdnow_temp_visualization.py \
  --data dataset/CDNOW_master.txt \
  --out outputs/my_run \
  --calib-end 1997-12-31 \
  --horizon-days 181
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

## Testing

```bash
python -m unittest discover -s tests -v
```

## Project Structure

```
├── requirements.txt     # Runtime dependencies
├── config.py            # Configuration dataclasses
├── contracts.py         # Data schemas & contracts
├── preprocessing.py     # Data cleaning & feature engineering
├── layering.py          # Lifecycle layer assignment
├── segmentation.py      # K-Means behavioral clustering
├── forecasting.py       # BG/NBD + Gamma-Gamma prediction
├── evaluation.py        # Metrics & experiment comparison
├── pipeline.py          # Main orchestrator
├── dataset/             # Transaction data (CDNOW)
├── experiments/         # Standalone runner scripts
└── outputs/             # Generated results & plots (gitignored)
```

## Dataset

Uses the **CDNOW** e-commerce dataset (~70K transactions) for demonstration. Place custom transaction CSVs under `dataset/` with columns: `customer_id`, `order_time`, `order_amount`.

Candidate datasets can be screened with:

```bash
python experiments/dataset_screening.py
```

The screening runner keeps raw archives under `dataset/raw/` or existing dataset folders, writes normalized test transactions and per-dataset metrics under `outputs/dataset_screening/<run_id>/`, and maintains `outputs/dataset_screening/latest_manifest.csv` plus `latest_screening_summary.csv`. Kaggle and gated dunnhumby sources are skipped with a clear reason unless their archives are already present locally.
