"""Ingest, clean and validate Online Retail II."""
from pathlib import Path
import pandas as pd

COLS = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID"]

RENAME = {"InvoiceNo": "Invoice", "UnitPrice": "Price", "CustomerID": "Customer ID"}

def load_raw(path):
    """Read one file, or every Excel/CSV file in a folder."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.glob("*.xlsx")) + sorted(path.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No data files found at {path}")
    frames = []
    for f in files:
        print(f"Reading {f.name} ...")
        if f.suffix == ".csv":
            frames.append(pd.read_csv(f, encoding="utf-8", encoding_errors="replace"))
        else:
            frames.extend(pd.read_excel(f, sheet_name=None).values())
    df = pd.concat([f.rename(columns=lambda c: str(c).strip()).rename(columns=RENAME)
                    for f in frames], ignore_index=True)
    missing = set(COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str).str.upper()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df

def clean(raw):
    """Return (sales, cancellations, report)."""
    df = raw.drop_duplicates()
    report = {"raw_rows": len(raw), "duplicates": len(raw) - len(df)}
    report["no_customer_id"] = int(df["Customer ID"].isna().sum())
    df = df.dropna(subset=["Customer ID"]).copy()
    df["Customer ID"] = df["Customer ID"].astype(int)
    df = df[df["StockCode"].str.match(r"\d")]  # drop postage, fees, manual entries
    is_cancel = df["Invoice"].str.startswith("C")
    cancels = df[is_cancel].copy()
    sales = df[~is_cancel & (df["Quantity"] > 0) & (df["Price"] > 0)].copy()
    for col in ["Quantity", "Price"]:  # cap extreme values
        sales[col] = sales[col].clip(upper=sales[col].quantile(0.999))
    sales["LineTotal"] = sales["Quantity"] * sales["Price"]
    report.update(clean_sales_rows=len(sales), cancellation_rows=len(cancels))
    validate(sales)
    return sales, cancels, report

def validate(sales):
    assert len(sales) > 0, "no sales left after cleaning"
    assert sales["Customer ID"].notna().all()
    assert (sales["LineTotal"] > 0).all()
