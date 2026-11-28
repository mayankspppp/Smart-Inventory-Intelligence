"""Input schemas and validation for uploaded sales and inventory data."""

from __future__ import annotations

from typing import IO

import pandas as pd

SALES_REQUIRED = ("Date", "Product_ID", "Quantity_Sold", "Unit_Price")
INVENTORY_REQUIRED = (
    "Product_ID",
    "Product_Name",
    "Category",
    "Current_Stock",
    "Unit_Cost",
    "Lead_Time_Days",
)

_COLUMN_ALIASES = {
    "date": "Date",
    "product_id": "Product_ID",
    "product_name": "Product_Name",
    "quantity_sold": "Quantity_Sold",
    "unit_price": "Unit_Price",
    "category": "Category",
    "current_stock": "Current_Stock",
    "unit_cost": "Unit_Cost",
    "lead_time_days": "Lead_Time_Days",
    "lead_time_std_days": "Lead_Time_Std_Days",
    "supplier_id": "Supplier_ID",
    "expiry_date": "Expiry_Date",
    "on_order_quantity": "On_Order_Quantity",
    "next_receipt_date": "Next_Receipt_Date",
}


def read_uploaded_file(file: IO[bytes] | bytes, filename: str) -> pd.DataFrame:
    """Read a CSV or Excel upload and reject unsupported or unreadable files."""
    try:
        if filename.lower().endswith(".csv"):
            return pd.read_csv(file)
        if filename.lower().endswith((".xlsx", ".xls")):
            return pd.read_excel(file)
    except (ValueError, OSError, ImportError) as exc:
        raise ValueError(f"Could not read {filename}: {exc}") from exc
    raise ValueError("Unsupported file type. Upload a CSV or Excel (.xlsx) file.")


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("The uploaded file is empty or is not a table.")
    result = frame.copy()
    names = {str(column).strip().lower(): column for column in result.columns}
    rename = {
        original: _COLUMN_ALIASES[key]
        for key, original in names.items()
        if key in _COLUMN_ALIASES
    }
    result = result.rename(columns=rename)
    if result.columns.duplicated().any():
        raise ValueError("The file contains duplicate column names after normalization.")
    return result


def _require_columns(frame: pd.DataFrame, required: tuple[str, ...], kind: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        expected = ", ".join(required)
        raise ValueError(
            f"{kind} data is missing required column(s): {', '.join(missing)}. "
            f"Expected: {expected}."
        )


def validate_sales_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize sales rows while retaining flagged demand outliers."""
    result = _normalize_columns(frame)
    _require_columns(result, SALES_REQUIRED, "Sales")
    result["Date"] = pd.to_datetime(result["Date"], errors="coerce")
    if result["Date"].isna().any():
        count = int(result["Date"].isna().sum())
        raise ValueError(f"{count} sales row(s) have a missing or invalid Date.")
    result["Date"] = result["Date"].dt.tz_localize(None).dt.normalize()
    result["Product_ID"] = result["Product_ID"].astype("string").str.strip()
    if result["Product_ID"].isna().any() or result["Product_ID"].eq("").any():
        raise ValueError("Product_ID must be present for every sales row.")
    for column in ("Quantity_Sold", "Unit_Price"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if result[column].isna().any():
            raise ValueError(f"{column} must contain valid numeric values.")
        if (result[column] < 0).any():
            raise ValueError(f"{column} cannot contain negative values.")
    if "Category" not in result.columns:
        result["Category"] = "Uncategorized"
    result["Category"] = result["Category"].fillna("Uncategorized").astype(str).str.strip()
    result.loc[result["Category"].eq(""), "Category"] = "Uncategorized"
    result = result.drop_duplicates().reset_index(drop=True)
    result["Outlier_Flag"] = False
    for _, indices in result.groupby("Product_ID").groups.items():
        values = result.loc[indices, "Quantity_Sold"]
        if len(values) >= 8:
            lower, upper = values.quantile([0.25, 0.75])
            spread = upper - lower
            result.loc[indices, "Outlier_Flag"] = (values < lower - 1.5 * spread) | (
                values > upper + 1.5 * spread
            )
    return result.sort_values(["Product_ID", "Date"]).reset_index(drop=True)


def validate_inventory_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate inventory attributes and retain which optional fields were supplied."""
    result = _normalize_columns(frame)
    _require_columns(result, INVENTORY_REQUIRED, "Inventory")
    result["Product_ID"] = result["Product_ID"].astype("string").str.strip()
    if result["Product_ID"].isna().any() or result["Product_ID"].eq("").any():
        raise ValueError("Product_ID must be present for every inventory row.")
    if result["Product_ID"].duplicated().any():
        duplicates = result.loc[result["Product_ID"].duplicated(), "Product_ID"].tolist()
        raise ValueError(
            f"Inventory has duplicate Product_ID values: {', '.join(duplicates[:5])}."
        )
    for column in ("Current_Stock", "Unit_Cost", "Lead_Time_Days"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if result[column].isna().any():
            raise ValueError(f"{column} must contain valid numeric values.")
        if (result[column] < 0).any():
            raise ValueError(f"{column} cannot contain negative values.")
    lead_std_raw = (
        result["Lead_Time_Std_Days"]
        if "Lead_Time_Std_Days" in result
        else pd.Series(pd.NA, index=result.index)
    )
    lead_std_supplied = (
        lead_std_raw.notna() & lead_std_raw.astype("string").str.strip().ne("")
    )
    lead_time_std = pd.to_numeric(lead_std_raw, errors="coerce")
    invalid_lead_std = lead_std_supplied & lead_time_std.isna()
    if invalid_lead_std.any():
        raise ValueError("Lead_Time_Std_Days must contain valid numeric values.")
    result["_Lead_Time_Std_Days_Provided"] = lead_std_supplied
    result["Lead_Time_Std_Days"] = lead_time_std.fillna(0.0)
    if (result["Lead_Time_Std_Days"] < 0).any():
        raise ValueError("Lead_Time_Std_Days cannot contain negative values.")
    result["Product_Name"] = result["Product_Name"].fillna(result["Product_ID"]).astype(str)
    result["Category"] = result["Category"].fillna("Uncategorized").astype(str)
    result["_Supplier_ID_Provided"] = (
        result["Supplier_ID"].notna()
        & result["Supplier_ID"].astype("string").str.strip().ne("")
        if "Supplier_ID" in result
        else False
    )
    if "Supplier_ID" not in result:
        result["Supplier_ID"] = ""
    result["Supplier_ID"] = result["Supplier_ID"].fillna("").astype(str)
    expiry_raw = result["Expiry_Date"] if "Expiry_Date" in result else pd.Series(
        pd.NaT, index=result.index
    )
    expiry_supplied = (
        expiry_raw.notna() & expiry_raw.astype("string").str.strip().ne("")
    )
    parsed_expiry = pd.to_datetime(expiry_raw, errors="coerce")
    invalid_expiry = expiry_supplied & parsed_expiry.isna()
    if invalid_expiry.any():
        raise ValueError("Expiry_Date contains an invalid date.")
    result["_Expiry_Date_Provided"] = expiry_supplied
    result["Expiry_Date"] = parsed_expiry.dt.tz_localize(None).dt.normalize()

    order_raw = result["On_Order_Quantity"] if "On_Order_Quantity" in result else pd.Series(
        pd.NA, index=result.index
    )
    order_supplied = order_raw.notna() & order_raw.astype("string").str.strip().ne("")
    order_quantity = pd.to_numeric(order_raw, errors="coerce")
    invalid_order = order_supplied & order_quantity.isna()
    if invalid_order.any():
        raise ValueError("On_Order_Quantity must contain valid numeric values.")
    if (order_quantity.dropna() < 0).any():
        raise ValueError("On_Order_Quantity cannot contain negative values.")
    result["_On_Order_Quantity_Provided"] = order_supplied
    result["On_Order_Quantity"] = order_quantity.fillna(0.0)

    receipt_raw = result["Next_Receipt_Date"] if "Next_Receipt_Date" in result else pd.Series(
        pd.NaT, index=result.index
    )
    receipt_supplied = (
        receipt_raw.notna() & receipt_raw.astype("string").str.strip().ne("")
    )
    parsed_receipt = pd.to_datetime(receipt_raw, errors="coerce")
    if (receipt_supplied & parsed_receipt.isna()).any():
        raise ValueError("Next_Receipt_Date contains an invalid date.")
    result["_Next_Receipt_Date_Provided"] = receipt_supplied
    result["Next_Receipt_Date"] = parsed_receipt.dt.tz_localize(None).dt.normalize()
    return result.reset_index(drop=True)
