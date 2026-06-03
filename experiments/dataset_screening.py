from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from config import ForecastingConfig, LayeringConfig, PipelineConfig, SegmentationConfig, WindowConfig
from contracts import RunSpec
from pipeline import CustomerValuePipeline

DATASET_ROOT = PROJECT_ROOT / "dataset"
RAW_ROOT = DATASET_ROOT / "raw"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "dataset_screening"


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    display_name: str
    source_url: str
    archive_path: Path | None
    loader: str
    direct_url: str | None = None
    kaggle_slug: str | None = None
    notes: str = ""


DATASETS: dict[str, DatasetSpec] = {
    "cdnow": DatasetSpec(
        key="cdnow",
        display_name="CDNOW full dataset",
        source_url="http://www.brucehardie.com/datasets/",
        direct_url="http://www.brucehardie.com/datasets/CDNOW_master.zip",
        archive_path=RAW_ROOT / "cdnow" / "CDNOW_master.zip",
        loader="cdnow",
        notes="Also supported from dataset/CDNOW_master.txt when the archive is absent.",
    ),
    "online_retail_ii": DatasetSpec(
        key="online_retail_ii",
        display_name="UCI Online Retail II",
        source_url="https://archive-beta.ics.uci.edu/dataset/502/online+retail+ii",
        direct_url="https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip",
        archive_path=DATASET_ROOT / "online" / "online_retail_ii_uci.zip",
        loader="online_retail_ii",
    ),
    "olist": DatasetSpec(
        key="olist",
        display_name="Olist Brazilian E-Commerce",
        source_url="https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
        archive_path=RAW_ROOT / "olist" / "brazilian-ecommerce.zip",
        loader="olist",
        kaggle_slug="olistbr/brazilian-ecommerce",
        notes="Requires Kaggle credentials if the archive has not been downloaded manually.",
    ),
    "dunnhumby_complete_journey": DatasetSpec(
        key="dunnhumby_complete_journey",
        display_name="dunnhumby Source Files / Complete Journey style transactions",
        source_url="https://www.dunnhumby.com/source-files/",
        archive_path=RAW_ROOT / "dunnhumby" / "complete_journey.zip",
        loader="dunnhumby_complete_journey",
        notes="The public page is Cloudflare/form gated from this environment. Place an archive containing transaction_data.csv here to test it.",
    ),
    "multi_category_store": DatasetSpec(
        key="multi_category_store",
        display_name="E-commerce behavior data from multi-category store",
        source_url="https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store",
        archive_path=RAW_ROOT / "multi_category_store" / "ecommerce-behavior-data-from-multi-category-store.zip",
        loader="multi_category_store",
        kaggle_slug="mkechinov/ecommerce-behavior-data-from-multi-category-store",
        notes="Very large raw data; the screening runner samples deterministically before modeling.",
    ),
}


class DatasetUnavailable(RuntimeError):
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, normalize, and screen candidate transaction datasets.")
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=list(DATASETS), help="Datasets to process.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory. Defaults to outputs/dataset_screening/<timestamp>.")
    parser.add_argument("--download-only", action="store_true", help="Only download/check archives; do not run the CLV pipeline.")
    parser.add_argument("--skip-download", action="store_true", help="Use local files only.")
    parser.add_argument("--limit-customers", type=int, default=3000, help="Deterministic customer cap for screening runs. Use 0 for no cap.")
    parser.add_argument("--max-raw-rows", type=int, default=1_500_000, help="Raw row cap for very large CSV datasets. Use 0 for no cap.")
    parser.add_argument("--horizon-days", type=int, default=91)
    parser.add_argument("--washout-days", type=int, default=60)
    parser.add_argument("--maxiter", type=int, default=80)
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out or (OUTPUT_ROOT / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = [DATASETS[key] for key in args.datasets]
    manifest_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for spec in selected:
        dataset_out = out_dir / spec.key
        dataset_out.mkdir(parents=True, exist_ok=True)
        status = "ok"
        error = ""
        archive = spec.archive_path

        try:
            archive = ensure_dataset_available(spec, skip_download=args.skip_download)
            if args.download_only:
                n_txn = n_customers = None
            else:
                raw = load_dataset(spec, archive, max_raw_rows=None if args.max_raw_rows == 0 else args.max_raw_rows)
                raw = _clean_screening_transactions(raw)
                if args.limit_customers and args.limit_customers > 0:
                    raw = _limit_customers(raw, args.limit_customers)
                raw.to_csv(dataset_out / "normalized_transactions.csv", index=False)
                n_txn = int(len(raw))
                n_customers = int(raw["customer_id"].nunique())
                if n_customers < 20:
                    raise DatasetUnavailable(f"Only {n_customers} usable customers after normalization; too small for this pipeline.")
                row = run_pipeline_for_dataset(
                    spec=spec,
                    raw=raw,
                    out_dir=dataset_out,
                    horizon_days=args.horizon_days,
                    washout_days=args.washout_days,
                    maxiter=args.maxiter,
                )
                summary_rows.extend(row)
        except Exception as exc:  # keep screening one-by-one even when a source fails
            status = "skipped" if isinstance(exc, DatasetUnavailable) else "error"
            error = str(exc)
            n_txn = None
            n_customers = None
            (dataset_out / "error.txt").write_text(error + "\n", encoding="utf-8")
            print(f"[{status}] {spec.key}: {error}", flush=True)

        manifest_rows.append(
            {
                "dataset_key": spec.key,
                "display_name": spec.display_name,
                "source_url": spec.source_url,
                "local_archive": str(archive) if archive else "",
                "archive_exists": bool(archive and archive.exists()),
                "archive_size_bytes": int(archive.stat().st_size) if archive and archive.exists() else None,
                "status": status,
                "error": error,
                "n_transactions_screened": n_txn,
                "n_customers_screened": n_customers,
                "notes": spec.notes,
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(out_dir / "dataset_manifest.csv", index=False)
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "screening_summary.csv", index=False)

    latest = OUTPUT_ROOT / "latest_manifest.csv"
    latest.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(latest, index=False)
    summary.to_csv(OUTPUT_ROOT / "latest_screening_summary.csv", index=False)

    print("\nDataset manifest:")
    print(manifest.to_string(index=False))
    if not summary.empty:
        print("\nScreening summary:")
        print(summary.to_string(index=False))
    print(f"outputs={out_dir}")


def ensure_dataset_available(spec: DatasetSpec, *, skip_download: bool) -> Path:
    if spec.archive_path is None:
        raise DatasetUnavailable("No local archive path is configured.")
    if spec.archive_path.exists():
        return spec.archive_path

    if skip_download:
        if spec.key == "cdnow" and (DATASET_ROOT / "CDNOW_master.txt").exists():
            return DATASET_ROOT / "CDNOW_master.txt"
        raise DatasetUnavailable(f"Missing local archive: {spec.archive_path}")

    spec.archive_path.parent.mkdir(parents=True, exist_ok=True)
    if spec.direct_url:
        try:
            print(f"downloading {spec.direct_url} -> {spec.archive_path}", flush=True)
            _download_url(spec.direct_url, spec.archive_path)
            return spec.archive_path
        except (HTTPError, URLError, OSError) as exc:
            if spec.key == "cdnow" and (DATASET_ROOT / "CDNOW_master.txt").exists():
                return DATASET_ROOT / "CDNOW_master.txt"
            raise DatasetUnavailable(f"Direct download failed: {exc}") from exc

    if spec.kaggle_slug:
        return _download_with_kaggle(spec)

    raise DatasetUnavailable(spec.notes or "No direct download is available for this dataset.")


def _download_url(url: str, path: Path) -> None:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=120) as response, path.open("wb") as f:
        shutil.copyfileobj(response, f)


def _download_with_kaggle(spec: DatasetSpec) -> Path:
    kaggle = shutil.which("kaggle")
    if kaggle is None:
        raise DatasetUnavailable(
            "Kaggle CLI is not installed. Install/configure it, then run: "
            f"kaggle datasets download -d {spec.kaggle_slug} -p {spec.archive_path.parent}"
        )
    env = os.environ.copy()
    cmd = [kaggle, "datasets", "download", "-d", str(spec.kaggle_slug), "-p", str(spec.archive_path.parent)]
    completed = subprocess.run(cmd, check=False, text=True, capture_output=True, env=env)
    if completed.returncode != 0:
        raise DatasetUnavailable(f"Kaggle download failed: {completed.stderr.strip() or completed.stdout.strip()}")
    if spec.archive_path.exists():
        return spec.archive_path
    candidates = sorted(spec.archive_path.parent.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise DatasetUnavailable("Kaggle command finished but no zip archive was found.")
    candidates[0].rename(spec.archive_path)
    return spec.archive_path


def load_dataset(spec: DatasetSpec, archive: Path, *, max_raw_rows: int | None) -> pd.DataFrame:
    if spec.loader == "cdnow":
        return load_cdnow(archive)
    if spec.loader == "online_retail_ii":
        return load_online_retail_ii(archive)
    if spec.loader == "olist":
        return load_olist(archive)
    if spec.loader == "dunnhumby_complete_journey":
        return load_dunnhumby_complete_journey(archive)
    if spec.loader == "multi_category_store":
        return load_multi_category_store(archive, max_raw_rows=max_raw_rows)
    raise DatasetUnavailable(f"Unsupported loader: {spec.loader}")


def load_cdnow(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            name = _first_matching_name(archive, suffixes=(".txt",))
            with archive.open(name) as f:
                return _parse_cdnow_file(f)
    return _parse_cdnow_file(path)


def _parse_cdnow_file(file: object) -> pd.DataFrame:
    raw = pd.read_csv(
        file,
        sep=r"\s+",
        names=["customer_id", "order_date", "cd_quantity", "order_amount"],
        dtype={"customer_id": str, "order_date": str, "cd_quantity": "Int64", "order_amount": float},
        engine="python",
    )
    return pd.DataFrame(
        {
            "customer_id": raw["customer_id"].astype(str).str.strip(),
            "order_time": pd.to_datetime(raw["order_date"], format="%Y%m%d", errors="coerce"),
            "order_amount": raw["order_amount"].astype(float),
        }
    )


def load_online_retail_ii(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        name = _first_matching_name(archive, suffixes=(".xlsx", ".xls"))
        with archive.open(name) as excel_file:
            sheets = pd.read_excel(excel_file, sheet_name=None, engine="openpyxl")
    frames = []
    for sheet in sheets.values():
        data = sheet.dropna(subset=["Customer ID", "Invoice", "InvoiceDate", "Quantity", "Price"]).copy()
        data["line_amount"] = data["Quantity"].astype(float) * data["Price"].astype(float)
        data = data.loc[data["line_amount"] > 0].copy()
        orders = data.groupby(["Customer ID", "Invoice"], as_index=False).agg(
            order_time=("InvoiceDate", "min"),
            order_amount=("line_amount", "sum"),
        )
        orders["customer_id"] = orders["Customer ID"].astype(int).astype(str)
        frames.append(orders.loc[:, ["customer_id", "order_time", "order_amount"]])
    return pd.concat(frames, ignore_index=True) if frames else _empty_transactions()


def load_olist(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        orders = _read_csv_from_zip(archive, "olist_orders_dataset.csv")
        customers = _read_csv_from_zip(archive, "olist_customers_dataset.csv")
        items = _read_csv_from_zip(archive, "olist_order_items_dataset.csv")
    item_amount_col = "price"
    if "freight_value" in items.columns:
        items["line_amount"] = pd.to_numeric(items["price"], errors="coerce") + pd.to_numeric(items["freight_value"], errors="coerce").fillna(0.0)
        item_amount_col = "line_amount"
    amounts = items.groupby("order_id", as_index=False).agg(order_amount=(item_amount_col, "sum"))
    order_customer = orders.merge(customers[["customer_id", "customer_unique_id"]], on="customer_id", how="inner")
    merged = order_customer.merge(amounts, on="order_id", how="inner")
    merged = merged.loc[merged["order_status"].fillna("").ne("canceled")].copy()
    return pd.DataFrame(
        {
            "customer_id": merged["customer_unique_id"].astype(str),
            "order_time": pd.to_datetime(merged["order_purchase_timestamp"], errors="coerce"),
            "order_amount": pd.to_numeric(merged["order_amount"], errors="coerce"),
        }
    )


def load_dunnhumby_complete_journey(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        txn = _read_csv_from_zip(archive, "transaction_data.csv")
    required = {"household_key", "BASKET_ID", "DAY", "SALES_VALUE"}
    if not required.issubset(txn.columns):
        raise DatasetUnavailable(f"transaction_data.csv must contain {sorted(required)}")
    grouped = txn.groupby(["household_key", "BASKET_ID"], as_index=False).agg(
        day=("DAY", "min"),
        order_amount=("SALES_VALUE", "sum"),
    )
    start = pd.Timestamp("2000-01-01")
    return pd.DataFrame(
        {
            "customer_id": grouped["household_key"].astype(str),
            "order_time": start + pd.to_timedelta(pd.to_numeric(grouped["day"], errors="coerce"), unit="D"),
            "order_amount": pd.to_numeric(grouped["order_amount"], errors="coerce"),
        }
    )


def load_multi_category_store(path: Path, *, max_raw_rows: int | None) -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not names:
            raise DatasetUnavailable("No CSV files were found in the archive.")
        remaining = max_raw_rows
        for name in sorted(names):
            nrows = remaining if remaining is not None else None
            with archive.open(name) as f:
                chunk = pd.read_csv(f, nrows=nrows)
            purchases = chunk.loc[chunk["event_type"].astype(str).eq("purchase")].copy()
            frames.append(
                pd.DataFrame(
                    {
                        "customer_id": purchases["user_id"].astype(str),
                        "order_time": pd.to_datetime(purchases["event_time"].str.replace(" UTC", "", regex=False), errors="coerce"),
                        "order_amount": pd.to_numeric(purchases["price"], errors="coerce"),
                    }
                )
            )
            if remaining is not None:
                remaining -= len(chunk)
                if remaining <= 0:
                    break
    return pd.concat(frames, ignore_index=True) if frames else _empty_transactions()


def run_pipeline_for_dataset(
    *,
    spec: DatasetSpec,
    raw: pd.DataFrame,
    out_dir: Path,
    horizon_days: int,
    washout_days: int,
    maxiter: int,
) -> list[dict[str, object]]:
    calib_end, adjusted_horizon = infer_window(raw, preferred_horizon_days=horizon_days)
    specs = [
        (
            "cohort_first_observed",
            PipelineConfig(
                window=WindowConfig(calib_end=calib_end, horizon_days=adjusted_horizon),
                segmentation=SegmentationConfig(min_customers_to_cluster=120, min_cluster_size=30),
                forecasting=ForecastingConfig(min_customers_per_layer_bg=120, min_repeat_customers_per_layer_gg=40, maxiter=maxiter),
            ),
        ),
        (
            f"observed_with_washout_{washout_days}d",
            PipelineConfig(
                window=WindowConfig(
                    calib_end=calib_end,
                    horizon_days=adjusted_horizon,
                    origin_policy="observed_with_washout",
                    washout_days=washout_days,
                ),
                layering=LayeringConfig(left_censored_handling="legacy_unknown"),
                segmentation=SegmentationConfig(min_customers_to_cluster=120, min_cluster_size=30),
                forecasting=ForecastingConfig(min_customers_per_layer_bg=120, min_repeat_customers_per_layer_gg=40, maxiter=maxiter),
            ),
        ),
    ]
    run_spec = RunSpec(name=f"{spec.key}_hybrid_stratified", segmentation_strategy="hybrid_rfmc", forecast_mode="stratified")
    rows: list[dict[str, object]] = []
    for label, cfg in specs:
        print(f"running {spec.key}/{label} ...", flush=True)
        run = CustomerValuePipeline(cfg).fit_predict(raw, run_spec)
        run.result_df.to_csv(out_dir / f"{label}_result.csv", index=False)
        run.truth_df.to_csv(out_dir / f"{label}_truth.csv", index=False)
        run.forecast_output.diagnostics.to_csv(out_dir / f"{label}_forecast_diagnostics.csv", index=False)
        (out_dir / f"{label}_diagnostics.json").write_text(json.dumps(_jsonable(run.diagnostics), ensure_ascii=False, indent=2), encoding="utf-8")
        origin = run.diagnostics.get("origin", {})
        rows.append(
            {
                "dataset_key": spec.key,
                "dataset_name": spec.display_name,
                "run_label": label,
                "calib_end": pd.Timestamp(calib_end).date().isoformat(),
                "horizon_days": adjusted_horizon,
                "n_raw_orders": int(len(raw)),
                "n_customers_total": origin.get("n_customers_total"),
                "share_possible_left_censored": origin.get("share_possible_left_censored"),
                "n_customers_used_for_bgnbd": origin.get("n_customers_used_for_bgnbd"),
                "n_customers_excluded_from_bgnbd": origin.get("n_customers_excluded_from_bgnbd"),
                "n_customers_in_legacy_unknown": origin.get("n_customers_in_legacy_unknown"),
                **_flat_metrics(run.metrics),
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "accuracy_summary.csv", index=False)
    return rows


def infer_window(raw: pd.DataFrame, *, preferred_horizon_days: int) -> tuple[pd.Timestamp, int]:
    dates = pd.to_datetime(raw["order_time"], errors="coerce").dropna()
    min_date = pd.Timestamp(dates.min())
    max_date = pd.Timestamp(dates.max())
    span_days = max(1, int((max_date - min_date).days))
    horizon = min(int(preferred_horizon_days), max(14, span_days // 5))
    calib_end = max_date - pd.Timedelta(days=horizon)
    return calib_end.normalize(), horizon


def _clean_screening_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.loc[:, ["customer_id", "order_time", "order_amount"]].copy()
    data["customer_id"] = data["customer_id"].astype(str)
    data["order_time"] = pd.to_datetime(data["order_time"], errors="coerce")
    data["order_amount"] = pd.to_numeric(data["order_amount"], errors="coerce")
    data = data.dropna(subset=["customer_id", "order_time", "order_amount"])
    data = data.loc[data["order_amount"] > 0].copy()
    data = data.sort_values(["order_time", "customer_id"], kind="mergesort").reset_index(drop=True)
    if data.empty:
        raise DatasetUnavailable("No positive transactions remained after normalization.")
    return data


def _limit_customers(raw: pd.DataFrame, limit: int) -> pd.DataFrame:
    customer_order = raw.groupby("customer_id", sort=False)["order_time"].min().sort_values(kind="mergesort")
    keep = set(customer_order.head(limit).index.astype(str))
    return raw.loc[raw["customer_id"].astype(str).isin(keep)].copy().reset_index(drop=True)


def _first_matching_name(archive: zipfile.ZipFile, *, suffixes: tuple[str, ...]) -> str:
    for name in archive.namelist():
        lower = name.lower()
        if not lower.endswith("/") and lower.endswith(suffixes):
            return name
    raise DatasetUnavailable(f"No file ending in {suffixes} found in {archive.filename}")


def _read_csv_from_zip(archive: zipfile.ZipFile, basename: str) -> pd.DataFrame:
    matches = [name for name in archive.namelist() if Path(name).name == basename]
    if not matches:
        raise DatasetUnavailable(f"{basename} was not found in {archive.filename}")
    with archive.open(matches[0]) as f:
        return pd.read_csv(f)


def _empty_transactions() -> pd.DataFrame:
    return pd.DataFrame(columns=["customer_id", "order_time", "order_amount"])


def _flat_metrics(metrics: dict[str, object]) -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in metrics.items():
        if isinstance(value, (str, int, float, np.integer, np.floating)) or value is None:
            flat[key] = value
    return flat


def _jsonable(value: object) -> object:
    if isinstance(value, pd.DataFrame):
        return [_jsonable(record) for record in value.to_dict(orient="records")]
    if isinstance(value, pd.Series):
        return _jsonable(value.to_dict())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return value


if __name__ == "__main__":
    main()
