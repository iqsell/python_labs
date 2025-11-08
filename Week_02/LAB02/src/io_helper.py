from __future__ import annotations
from pathlib import Path
import pandas as pd

def read_customers(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path / "data" / "raw" / "customers.csv",
        dtype_backend="pyarrow",
        engine="pyarrow"
    )
    return df.astype({
        "customer_id": "Int64",
        "name": "string",
        "region_code": "string",
        "age": "Int64"
    })

def read_orders(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path / "data" / "raw" / "orders.csv",
        dtype_backend="pyarrow",
        engine="pyarrow",
        parse_dates=["order_date"]
    )
    return df.astype({
        "order_id": "Int64",
        "customer_id": "Int64",
        "amount": "Float64"
    })

def read_regions(path: Path) -> pd.DataFrame:
    df = pd.read_excel(
        path / "data" / "raw" / "regions.xlsx",
        sheet_name=0
    )
    return df.astype({
        "region_code": "string",
        "region_name": "string"
    })
