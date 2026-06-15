from __future__ import annotations

import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UCI_ONLINE_RETAIL_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
DEFAULT_ZIP_PATH = PROJECT_ROOT / "dataset" / "online" / "online_retail_uci.zip"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "online_retail_accuracy"


def load_uci_online_retail(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open("Online Retail.xlsx") as excel_file:
            raw = pd.read_excel(excel_file, engine="openpyxl")

    data = raw.dropna(subset=["CustomerID", "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"]).copy()
    data["line_amount"] = data["Quantity"].astype(float) * data["UnitPrice"].astype(float)
    data = data.loc[data["line_amount"] > 0].copy()
    orders = (
        data.groupby(["CustomerID", "InvoiceNo"], as_index=False)
        .agg(order_time=("InvoiceDate", "min"), order_amount=("line_amount", "sum"))
        .copy()
    )
    orders["customer_id"] = orders["CustomerID"].astype(int).astype(str)
    orders = orders.loc[:, ["customer_id", "order_time", "order_amount"]]
    orders = orders.sort_values(["order_time", "customer_id"], kind="mergesort").reset_index(drop=True)
    return orders


def download_if_missing(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {UCI_ONLINE_RETAIL_URL} -> {path}", flush=True)
    urlretrieve(UCI_ONLINE_RETAIL_URL, path)


def limit_customers(raw: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    if limit is None:
        return raw
    keep = sorted(raw["customer_id"].drop_duplicates())[:limit]
    return raw.loc[raw["customer_id"].isin(keep)].copy()
