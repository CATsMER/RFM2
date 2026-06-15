from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.dataset_screening.availability import DatasetUnavailable
from experiments.dataset_screening.specs import DatasetSpec


def load_dataset(spec: DatasetSpec, archive: Path, *, max_raw_rows: int | None) -> pd.DataFrame:
    if spec.loader == "cdnow":
        return load_cdnow(archive)
    if spec.loader == "online_retail_ii":
        return load_online_retail_ii(archive)
    if spec.loader == "online_retail":
        return load_online_retail(archive)
    if spec.loader == "carrie1_ecommerce_data":
        return load_carrie1_ecommerce_data(archive)
    if spec.loader == "pakistan_ecommerce":
        return load_pakistan_ecommerce(archive)
    if spec.loader == "ecommerce_data_analysis":
        return load_ecommerce_data_analysis(archive)
    if spec.loader == "retail_transaction_data":
        return load_retail_transaction_data(archive)
    if spec.loader == "retail_transaction_dataset":
        return load_retail_transaction_dataset(archive)
    if spec.loader == "retail_store_sales_transactions":
        return load_retail_store_sales_transactions(archive)
    if spec.loader == "sales_forecasting":
        return load_sales_forecasting(archive)
    if spec.loader == "olist":
        return load_olist(archive)
    if spec.loader == "dunnhumby_complete_journey":
        return load_dunnhumby_complete_journey(archive)
    if spec.loader == "multi_category_store":
        return load_multi_category_store(archive, max_raw_rows=max_raw_rows)
    if spec.loader == "retail_case_study":
        return load_retail_case_study(archive)
    if spec.loader == "electronics_purchase_history":
        return load_electronics_purchase_history(archive)
    if spec.loader == "jewelry_purchase_history":
        return load_jewelry_purchase_history(archive)
    if spec.loader == "electronics_events_history":
        return load_electronics_events_history(archive)
    if spec.loader == "fuzzy_factory_ecommerce":
        return load_fuzzy_factory_ecommerce(archive)
    if spec.loader == "retail_analysis_large":
        return load_retail_analysis_large(archive)
    if spec.loader == "retail_transactional_dataset_bhavik":
        return load_retail_transactional_dataset_bhavik(archive)
    if spec.loader == "ecommerce_behavior_tr_synth":
        return load_ecommerce_behavior_tr_synth(archive)
    if spec.loader == "global_superstore_fatih":
        return load_global_superstore_fatih(archive)
    if spec.loader == "superstore_vivek":
        return load_superstore_vivek(archive)
    if spec.loader == "sample_superstore_naveen":
        return load_sample_superstore_naveen(archive)
    if spec.loader == "enhanced_superstore_sumeakash":
        return load_enhanced_superstore_sumeakash(archive)
    if spec.loader == "global_superstore_apoorva":
        return load_global_superstore_apoorva(archive)
    if spec.loader == "superstore_analytics_nafees":
        return load_superstore_analytics_nafees(archive)
    if spec.loader == "supermarket_wellkilo":
        return load_supermarket_wellkilo(archive)
    if spec.loader == "global_skincare_estore_shandeep":
        return load_global_skincare_estore_shandeep(archive)
    if spec.loader == "retail_supply_chain_shandeep":
        return load_retail_supply_chain_shandeep(archive)
    if spec.loader == "customer_cohort_analysis_utsab":
        return load_customer_cohort_analysis_utsab(archive)
    if spec.loader == "ecommerce_data_benroshan":
        return load_ecommerce_data_benroshan(archive)
    if spec.loader == "online_shop_2024_martha":
        return load_online_shop_2024_martha(archive)
    if spec.loader == "marketing_insights_rishi":
        return load_marketing_insights_rishi(archive)
    if spec.loader == "talabat_enhanced_orders_zahran":
        return load_talabat_enhanced_orders_zahran(archive)
    if spec.loader == "us_ecommerce_2020_ammara":
        return load_us_ecommerce_2020_ammara(archive)
    if spec.loader == "electronic_sales_cameron":
        return load_electronic_sales_cameron(archive)
    if spec.loader == "supermart_grocery_mohamed":
        return load_supermart_grocery_mohamed(archive)
    if spec.loader == "retail_transaction_dataset_bkcoban":
        return load_retail_transaction_dataset_bkcoban(archive)
    if spec.loader == "ecommerce_transaction_analytics_eshum":
        return load_ecommerce_transaction_analytics_eshum(archive)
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
    return _load_online_retail_sheets(sheets)


def load_online_retail(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        name = _first_matching_name(archive, suffixes=(".xlsx", ".xls"))
        with archive.open(name) as excel_file:
            sheets = pd.read_excel(excel_file, sheet_name=None, engine="openpyxl")
    return _load_online_retail_sheets(sheets)


def load_carrie1_ecommerce_data(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        matches = [name for name in archive.namelist() if Path(name).name == "data.csv"]
        if not matches:
            raise DatasetUnavailable(f"data.csv was not found in {path}")
        with archive.open(matches[0]) as f:
            data = pd.read_csv(f, encoding="latin1")
    return _normalize_online_retail_lines(data)


def load_pakistan_ecommerce(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        raw = _read_csv_from_zip(archive, "Pakistan Largest Ecommerce Dataset.csv")
    required = {"Customer ID", "increment_id", "created_at", "status", "price", "qty_ordered", "grand_total", "discount_amount"}
    if not required.issubset(raw.columns):
        raise DatasetUnavailable(f"Pakistan dataset must contain {sorted(required)}")
    data = raw.dropna(subset=["Customer ID", "increment_id", "created_at"]).copy()
    status = data["status"].astype(str).str.lower()
    data = data.loc[~status.str.contains("cancel|refund", regex=True)].copy()
    data["line_amount"] = pd.to_numeric(data["price"], errors="coerce") * pd.to_numeric(data["qty_ordered"], errors="coerce")
    data["line_amount"] = data["line_amount"] - pd.to_numeric(data["discount_amount"], errors="coerce").fillna(0.0)
    data["grand_total"] = pd.to_numeric(data["grand_total"], errors="coerce")
    data["created_at"] = pd.to_datetime(data["created_at"], errors="coerce")
    grouped = data.groupby(["Customer ID", "increment_id"], as_index=False).agg(
        order_time=("created_at", "min"),
        grand_total=("grand_total", "max"),
        line_amount=("line_amount", "sum"),
    )
    order_amount = grouped["grand_total"].where(grouped["grand_total"] > 0, grouped["line_amount"])
    return pd.DataFrame(
        {
            "customer_id": _string_id(grouped["Customer ID"]),
            "order_time": grouped["order_time"],
            "order_amount": pd.to_numeric(order_amount, errors="coerce"),
        }
    )


def load_ecommerce_data_analysis(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        fact = _read_csv_from_zip(archive, "fact_table.csv")
        time_dim = _read_csv_from_zip(archive, "time_dim.csv")
    required_fact = {"coustomer_key", "time_key", "total_price"}
    if not required_fact.issubset(fact.columns) or {"time_key", "date"}.difference(time_dim.columns):
        raise DatasetUnavailable("E-Commerce Data Analysis archive must contain fact_table.csv and time_dim.csv with expected columns.")
    merged = fact.merge(time_dim[["time_key", "date"]], on="time_key", how="left")
    merged["order_time"] = pd.to_datetime(merged["date"], errors="coerce", dayfirst=True)
    merged["line_amount"] = pd.to_numeric(merged["total_price"], errors="coerce")
    orders = merged.groupby(["coustomer_key", "time_key"], as_index=False).agg(
        order_time=("order_time", "min"),
        order_amount=("line_amount", "sum"),
    )
    return pd.DataFrame(
        {
            "customer_id": _string_id(orders["coustomer_key"]),
            "order_time": orders["order_time"],
            "order_amount": pd.to_numeric(orders["order_amount"], errors="coerce"),
        }
    )


def load_retail_transaction_data(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        txn = _read_csv_from_zip(archive, "Retail_Data_Transactions.csv")
    required = {"customer_id", "trans_date", "tran_amount"}
    if not required.issubset(txn.columns):
        raise DatasetUnavailable(f"Retail_Data_Transactions.csv must contain {sorted(required)}")
    return pd.DataFrame(
        {
            "customer_id": _string_id(txn["customer_id"]),
            "order_time": pd.to_datetime(txn["trans_date"], errors="coerce"),
            "order_amount": pd.to_numeric(txn["tran_amount"], errors="coerce"),
        }
    )


def load_retail_transaction_dataset(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        txn = _read_csv_from_zip(archive, "Retail_Transaction_Dataset.csv")
    required = {"CustomerID", "TransactionDate", "TotalAmount"}
    if not required.issubset(txn.columns):
        raise DatasetUnavailable(f"Retail_Transaction_Dataset.csv must contain {sorted(required)}")
    data = pd.DataFrame(
        {
            "customer_id": _string_id(txn["CustomerID"]),
            "order_time": pd.to_datetime(txn["TransactionDate"], errors="coerce"),
            "order_amount": pd.to_numeric(txn["TotalAmount"], errors="coerce"),
        }
    )
    return data.groupby(["customer_id", "order_time"], as_index=False).agg(order_amount=("order_amount", "sum"))


def load_retail_store_sales_transactions(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        scanner = _read_csv_from_zip(archive, "scanner_data.csv")
    required = {"Customer_ID", "Transaction_ID", "Date", "Sales_Amount"}
    if not required.issubset(scanner.columns):
        raise DatasetUnavailable(f"scanner_data.csv must contain {sorted(required)}")
    data = scanner.dropna(subset=["Customer_ID", "Transaction_ID", "Date"]).copy()
    data["order_time"] = pd.to_datetime(data["Date"], errors="coerce", dayfirst=True)
    data["line_amount"] = pd.to_numeric(data["Sales_Amount"], errors="coerce")
    grouped = data.groupby(["Customer_ID", "Transaction_ID"], as_index=False).agg(
        order_time=("order_time", "min"),
        order_amount=("line_amount", "sum"),
    )
    return pd.DataFrame(
        {
            "customer_id": _string_id(grouped["Customer_ID"]),
            "order_time": grouped["order_time"],
            "order_amount": pd.to_numeric(grouped["order_amount"], errors="coerce"),
        }
    )


def load_sales_forecasting(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        raw = _read_csv_from_zip(archive, "train.csv")
    required = {"Customer ID", "Order ID", "Order Date", "Sales"}
    if not required.issubset(raw.columns):
        raise DatasetUnavailable(f"train.csv must contain {sorted(required)}")
    data = raw.dropna(subset=["Customer ID", "Order ID", "Order Date", "Sales"]).copy()
    data["order_time"] = pd.to_datetime(data["Order Date"], errors="coerce", dayfirst=True)
    data["line_amount"] = pd.to_numeric(data["Sales"], errors="coerce")
    grouped = data.groupby(["Customer ID", "Order ID"], as_index=False).agg(
        order_time=("order_time", "min"),
        order_amount=("line_amount", "sum"),
    )
    return pd.DataFrame(
        {
            "customer_id": _string_id(grouped["Customer ID"]),
            "order_time": grouped["order_time"],
            "order_amount": pd.to_numeric(grouped["order_amount"], errors="coerce"),
        }
    )


def load_retail_case_study(path: Path) -> pd.DataFrame:
    txn = pd.read_csv(path / "Transactions.csv")
    required = {"transaction_id", "cust_id", "tran_date", "total_amt"}
    if not required.issubset(txn.columns):
        raise DatasetUnavailable(f"Transactions.csv must contain {sorted(required)}")
    data = txn.dropna(subset=["transaction_id", "cust_id", "tran_date", "total_amt"]).copy()
    data["order_time"] = pd.to_datetime(data["tran_date"], errors="coerce", dayfirst=True)
    data["order_amount"] = pd.to_numeric(data["total_amt"], errors="coerce")
    data = data.loc[data["order_amount"] > 0].copy()
    return _aggregate_orders(data, "cust_id", "transaction_id", "order_time", "order_amount")


def load_electronics_purchase_history(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path / "kz.csv")
    required = {"event_time", "order_id", "price", "user_id"}
    if not required.issubset(data.columns):
        raise DatasetUnavailable(f"kz.csv must contain {sorted(required)}")
    data["order_time"] = pd.to_datetime(data["event_time"], errors="coerce", utc=True)
    data["order_amount"] = pd.to_numeric(data["price"], errors="coerce")
    return _aggregate_orders(data, "user_id", "order_id", "order_time", "order_amount")


def load_jewelry_purchase_history(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path / "jewelry.csv", header=None)
    if raw.shape[1] < 9:
        raise DatasetUnavailable("jewelry.csv does not match the expected publisher schema")
    data = pd.DataFrame(
        {
            "order_time": pd.to_datetime(raw.iloc[:, 0], errors="coerce", utc=True),
            "order_id": raw.iloc[:, 1],
            "order_amount": pd.to_numeric(raw.iloc[:, 7], errors="coerce"),
            "customer_id": _string_id(raw.iloc[:, 8]),
        }
    )
    return _aggregate_orders(data, "customer_id", "order_id", "order_time", "order_amount")


def load_electronics_events_history(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path / "events.csv")
    required = {"event_time", "event_type", "price", "user_id", "user_session"}
    if not required.issubset(data.columns):
        raise DatasetUnavailable(f"events.csv must contain {sorted(required)}")
    data = data.loc[data["event_type"].astype(str).eq("purchase")].copy()
    data["order_time"] = pd.to_datetime(data["event_time"], errors="coerce", utc=True)
    data["order_amount"] = pd.to_numeric(data["price"], errors="coerce")
    return _aggregate_orders(data, "user_id", "user_session", "order_time", "order_amount")


def load_fuzzy_factory_ecommerce(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path / "orders.csv")
    required = {"order_id", "created_at", "user_id", "price_usd"}
    if not required.issubset(data.columns):
        raise DatasetUnavailable(f"orders.csv must contain {sorted(required)}")
    return _simple_orders_dataframe(data, "user_id", "order_id", "created_at", "price_usd")


def load_retail_analysis_large(path: Path) -> pd.DataFrame:
    return _load_transaction_amount_table(path / "new_retail_data.csv")


def load_retail_transactional_dataset_bhavik(path: Path) -> pd.DataFrame:
    return _load_transaction_amount_table(path / "retail_data.csv")


def load_ecommerce_behavior_tr_synth(path: Path) -> pd.DataFrame:
    candidate = path / "ecommerce_customer_behavior_dataset_v2.csv"
    file = candidate if candidate.exists() else path / "ecommerce_customer_behavior_dataset.csv"
    data = pd.read_csv(file)
    required = {"Order_ID", "Customer_ID", "Date", "Total_Amount"}
    if not required.issubset(data.columns):
        raise DatasetUnavailable(f"{file.name} must contain {sorted(required)}")
    return _simple_orders_dataframe(data, "Customer_ID", "Order_ID", "Date", "Total_Amount")


def load_global_superstore_fatih(path: Path) -> pd.DataFrame:
    return _load_superstore_style_csv(path, "Customer.ID", "Order.ID", "Order.Date", "Sales")


def load_superstore_vivek(path: Path) -> pd.DataFrame:
    return _load_superstore_style_csv(path, "Customer ID", "Order ID", "Order Date", "Sales", encoding="latin1")


def load_sample_superstore_naveen(path: Path) -> pd.DataFrame:
    return _load_superstore_style_csv(path, "Customer ID", "Order ID", "Order Date", "Sales", dayfirst=True)


def load_enhanced_superstore_sumeakash(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    raw_dates = data.get("Order Date")
    if raw_dates is None or raw_dates.astype(str).str.fullmatch(r"\d{2}:\d{2}\.0").all():
        raise DatasetUnavailable("Global Superstore.csv does not contain usable order dates; the date columns appear truncated to time-only values.")
    return _simple_orders_dataframe(data, "Customer ID", "Order ID", "Order Date", "Sales")


def load_global_superstore_apoorva(path: Path) -> pd.DataFrame:
    return _load_superstore_style_csv(path, "Customer ID", "Order ID", "Order Date", "Sales", dayfirst=True, encoding="latin1")


def load_superstore_analytics_nafees(path: Path) -> pd.DataFrame:
    return _load_superstore_style_csv(path, "customer_id", "order_id", "order_date", "sales")


def load_supermarket_wellkilo(path: Path) -> pd.DataFrame:
    data = pd.read_excel(path, sheet_name="Tableau Superstore")
    data["Customer Name"] = data["Customer Name"].astype(str)
    data["Sales"] = _parse_currency(data["Sales"])
    return _simple_orders_dataframe(data, "Customer Name", "Order ID", "Order Date", "Sales")


def load_global_skincare_estore_shandeep(path: Path) -> pd.DataFrame:
    data = pd.read_excel(path, sheet_name="data")
    return _simple_orders_dataframe(data, "Customer ID", "Order ID", "Order Date", "Sales")


def load_retail_supply_chain_shandeep(path: Path) -> pd.DataFrame:
    data = pd.read_excel(path, sheet_name="Retails Order Full Dataset")
    return _simple_orders_dataframe(data, "Customer ID", "Order ID", "Order Date", "Sales")


def load_customer_cohort_analysis_utsab(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, low_memory=False)
    required = {"order_id", "order_date", "qty_ordered", "price", "discount_amount", "cust_id"}
    if not required.issubset(data.columns):
        raise DatasetUnavailable(f"sales.csv must contain {sorted(required)}")
    data = data.dropna(subset=["order_id", "order_date", "cust_id"]).copy()
    data["order_time"] = pd.to_datetime(data["order_date"], errors="coerce", dayfirst=True)
    data["qty_ordered"] = pd.to_numeric(data["qty_ordered"], errors="coerce")
    data["price"] = pd.to_numeric(data["price"], errors="coerce")
    data["discount_amount"] = pd.to_numeric(data["discount_amount"], errors="coerce").fillna(0.0)
    data["order_amount"] = (data["qty_ordered"].fillna(0.0) * data["price"].fillna(0.0) - data["discount_amount"]).clip(lower=0.0)
    data = data.loc[data["order_amount"] > 0].copy()
    return _aggregate_orders(data, "cust_id", "order_id", "order_time", "order_amount")


def load_ecommerce_data_benroshan(path: Path) -> pd.DataFrame:
    orders = pd.read_csv(path / "List of Orders.csv")
    details = pd.read_csv(path / "Order Details.csv")
    required_orders = {"Order ID", "Order Date", "CustomerName"}
    required_details = {"Order ID", "Amount"}
    if not required_orders.issubset(orders.columns) or not required_details.issubset(details.columns):
        raise DatasetUnavailable("E-Commerce Data files must contain order date, customer, and amount columns")
    merged = orders.merge(details[["Order ID", "Amount"]], on="Order ID", how="inner")
    merged["Order Date"] = pd.to_datetime(merged["Order Date"], errors="coerce", dayfirst=True)
    merged["Amount"] = pd.to_numeric(merged["Amount"], errors="coerce")
    return _aggregate_orders(merged, "CustomerName", "Order ID", "Order Date", "Amount")


def load_online_shop_2024_martha(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path / "orders.csv")
    required = {"customer_id", "order_id", "order_date", "total_price"}
    if not required.issubset(data.columns):
        raise DatasetUnavailable(f"orders.csv must contain {sorted(required)}")
    return _simple_orders_dataframe(data, "customer_id", "order_id", "order_date", "total_price")


def load_marketing_insights_rishi(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path / "Online_Sales.csv")
    required = {"CustomerID", "Transaction_ID", "Transaction_Date", "Quantity", "Avg_Price", "Delivery_Charges"}
    if not required.issubset(data.columns):
        raise DatasetUnavailable(f"Online_Sales.csv must contain {sorted(required)}")
    data = data.dropna(subset=["CustomerID", "Transaction_ID", "Transaction_Date"]).copy()
    data["Transaction_Date"] = pd.to_datetime(data["Transaction_Date"], errors="coerce", dayfirst=True)
    data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
    data["Avg_Price"] = pd.to_numeric(data["Avg_Price"], errors="coerce")
    data["Delivery_Charges"] = pd.to_numeric(data["Delivery_Charges"], errors="coerce").fillna(0.0)
    discount = pd.read_csv(path / "Discount_Coupon.csv")
    tax = pd.read_excel(path / "Tax_amount.xlsx", sheet_name=0)
    if {"Month", "Product_Category", "Discount_pct"}.issubset(discount.columns):
        discount = discount.loc[:, ["Month", "Product_Category", "Discount_pct"]].copy()
        discount["Discount_pct"] = pd.to_numeric(discount["Discount_pct"], errors="coerce").fillna(0.0) / 100.0
        data["Month"] = data["Transaction_Date"].dt.strftime("%b")
        data = data.merge(discount, left_on=["Month", "Product_Category"], right_on=["Month", "Product_Category"], how="left")
    else:
        data["Discount_pct"] = 0.0
    if {"Product_Category", "GST"}.issubset(tax.columns):
        tax = tax.loc[:, ["Product_Category", "GST"]].copy()
        tax["GST"] = pd.to_numeric(tax["GST"], errors="coerce").fillna(0.0)
        data = data.merge(tax, on="Product_Category", how="left")
    else:
        data["GST"] = 0.0
    coupon_used = data["Coupon_Status"].astype(str).str.lower().eq("used") if "Coupon_Status" in data.columns else False
    applied_discount = np.where(coupon_used, data["Discount_pct"].fillna(0.0), 0.0)
    base_amount = data["Quantity"].fillna(0.0) * data["Avg_Price"].fillna(0.0)
    data["order_amount"] = ((base_amount * (1.0 - applied_discount)) * (1.0 + data["GST"].fillna(0.0)) + data["Delivery_Charges"]).clip(lower=0.0)
    data = data.loc[data["order_amount"] > 0].copy()
    return _aggregate_orders(data, "CustomerID", "Transaction_ID", "Transaction_Date", "order_amount")


def load_talabat_enhanced_orders_zahran(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"Order_ID", "User_ID", "Order_Time", "Total_Price"}
    if not required.issubset(data.columns):
        raise DatasetUnavailable(f"talabat_enhanced_orders.csv must contain {sorted(required)}")
    return _simple_orders_dataframe(data, "User_ID", "Order_ID", "Order_Time", "Total_Price")


def load_us_ecommerce_2020_ammara(path: Path) -> pd.DataFrame:
    return _load_superstore_style_csv(path, "Customer ID", "Order ID", "Order Date", "Sales", dayfirst=True, encoding="latin1")


def load_electronic_sales_cameron(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"Customer ID", "Purchase Date", "Total Price"}
    if not required.issubset(data.columns):
        raise DatasetUnavailable(f"Electronic_sales_Sep2023-Sep2024.csv must contain {sorted(required)}")
    if "Order Status" in data.columns:
        data = data.loc[~data["Order Status"].astype(str).str.lower().eq("cancelled")].copy()
    data = data.reset_index(drop=True)
    data["_pseudo_order_id"] = data.index.astype(str)
    return _simple_orders_dataframe(data, "Customer ID", "_pseudo_order_id", "Purchase Date", "Total Price")


def load_supermart_grocery_mohamed(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    order_col = data.columns[0]
    required = {order_col, "Customer Name", "Order Date", "Sales"}
    if not required.issubset(data.columns):
        raise DatasetUnavailable(f"{path.name} must contain order, customer, date, and sales columns")
    return _simple_orders_dataframe(data, "Customer Name", order_col, "Order Date", "Sales", dayfirst=True)


def load_retail_transaction_dataset_bkcoban(path: Path) -> pd.DataFrame:
    raise DatasetUnavailable("products.csv does not contain a monetary amount column, so it cannot be converted into CLV transactions.")


def load_ecommerce_transaction_analytics_eshum(path: Path) -> pd.DataFrame:
    raise DatasetUnavailable("ecommerce_10000.csv does not contain a customer identifier column, so it cannot be converted into CLV transactions.")


def _simple_orders_dataframe(
    data: pd.DataFrame,
    customer_col: str,
    order_col: str,
    date_col: str,
    amount_col: str,
    *,
    dayfirst: bool = False,
) -> pd.DataFrame:
    frame = data.dropna(subset=[customer_col, order_col, date_col, amount_col]).copy()
    frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce", dayfirst=dayfirst)
    frame[amount_col] = pd.to_numeric(frame[amount_col], errors="coerce")
    return _aggregate_orders(frame, customer_col, order_col, date_col, amount_col)


def _aggregate_orders(
    data: pd.DataFrame,
    customer_col: str,
    order_col: str,
    date_col: str,
    amount_col: str,
) -> pd.DataFrame:
    frame = data.dropna(subset=[customer_col, order_col, date_col, amount_col]).copy()
    frame[amount_col] = pd.to_numeric(frame[amount_col], errors="coerce")
    frame = frame.loc[frame[amount_col] > 0].copy()
    grouped = frame.groupby([customer_col, order_col], as_index=False).agg(
        order_time=(date_col, "min"),
        order_amount=(amount_col, "sum"),
    )
    return pd.DataFrame(
        {
            "customer_id": _string_id(grouped[customer_col]),
            "order_time": pd.to_datetime(grouped["order_time"], errors="coerce"),
            "order_amount": pd.to_numeric(grouped["order_amount"], errors="coerce"),
        }
    )


def _load_transaction_amount_table(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"Transaction_ID", "Customer_ID", "Date", "Total_Amount"}
    if not required.issubset(data.columns):
        raise DatasetUnavailable(f"{path.name} must contain {sorted(required)}")
    data = data.dropna(subset=["Transaction_ID", "Customer_ID", "Date", "Total_Amount"]).copy()
    data["order_time"] = _combine_date_time(data["Date"], data["Time"] if "Time" in data.columns else None)
    data["order_amount"] = pd.to_numeric(data["Total_Amount"], errors="coerce")
    return _aggregate_orders(data, "Customer_ID", "Transaction_ID", "order_time", "order_amount")


def _load_superstore_style_csv(
    path: Path,
    customer_col: str,
    order_col: str,
    date_col: str,
    amount_col: str,
    *,
    dayfirst: bool = False,
    encoding: str | None = None,
) -> pd.DataFrame:
    kwargs = {"encoding": encoding} if encoding else {}
    data = pd.read_csv(path, **kwargs)
    return _simple_orders_dataframe(data, customer_col, order_col, date_col, amount_col, dayfirst=dayfirst)


def _combine_date_time(date_values: pd.Series, time_values: pd.Series | None) -> pd.Series:
    date_text = date_values.astype(str).str.strip()
    if time_values is not None:
        date_text = date_text + " " + time_values.astype(str).str.strip()
    return pd.to_datetime(date_text, errors="coerce")


def _parse_currency(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False), errors="coerce")


def _load_online_retail_sheets(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = [_normalize_online_retail_lines(sheet) for sheet in sheets.values()]
    frames = [frame for frame in frames if not frame.empty]
    return pd.concat(frames, ignore_index=True) if frames else _empty_transactions()


def _normalize_online_retail_lines(data: pd.DataFrame) -> pd.DataFrame:
    invoice_col = _first_existing_column(data, ("Invoice", "InvoiceNo"))
    customer_col = _first_existing_column(data, ("Customer ID", "CustomerID"))
    date_col = _first_existing_column(data, ("InvoiceDate",))
    quantity_col = _first_existing_column(data, ("Quantity",))
    price_col = _first_existing_column(data, ("Price", "UnitPrice"))
    required = [invoice_col, customer_col, date_col, quantity_col, price_col]
    if any(col is None for col in required):
        return _empty_transactions()
    data = data.dropna(subset=[customer_col, invoice_col, date_col, quantity_col, price_col]).copy()
    invoice = data[invoice_col].astype(str)
    data = data.loc[~invoice.str.startswith("C", na=False)].copy()
    data["line_amount"] = pd.to_numeric(data[quantity_col], errors="coerce") * pd.to_numeric(data[price_col], errors="coerce")
    data = data.loc[data["line_amount"] > 0].copy()
    data["order_time"] = pd.to_datetime(data[date_col], errors="coerce")
    orders = data.groupby([customer_col, invoice_col], as_index=False).agg(
        order_time=("order_time", "min"),
        order_amount=("line_amount", "sum"),
    )
    return pd.DataFrame(
        {
            "customer_id": _string_id(orders[customer_col]),
            "order_time": orders["order_time"],
            "order_amount": pd.to_numeric(orders["order_amount"], errors="coerce"),
        }
    )


def _first_existing_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    return next((col for col in candidates if col in df.columns), None)


def _string_id(values: pd.Series) -> pd.Series:
    def _convert(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (np.integer, int)):
            return str(int(value))
        if isinstance(value, (np.floating, float)):
            numeric = float(value)
            if np.isfinite(numeric) and numeric.is_integer():
                return str(int(numeric))
        text = str(value).strip()
        return text[:-2] if text.endswith('.0') else text

    return values.map(_convert).astype(str)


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
