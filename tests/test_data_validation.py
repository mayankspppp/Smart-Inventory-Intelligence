from io import BytesIO

import pandas as pd
import pytest

from src.preprocessing.data_cleaner import clean_sales_data, daily_demand_series
from src.utils.validators import (
    read_uploaded_file,
    validate_inventory_data,
    validate_sales_data,
)


def test_upload_reader_accepts_csv_and_excel():
    frame = pd.DataFrame({"Product_ID": ["A"], "Current_Stock": [5]})
    csv_buffer = BytesIO(frame.to_csv(index=False).encode("utf-8"))
    assert read_uploaded_file(csv_buffer, "inventory.csv").equals(frame)
    excel_buffer = BytesIO()
    frame.to_excel(excel_buffer, index=False)
    excel_buffer.seek(0)
    assert read_uploaded_file(excel_buffer, "inventory.xlsx").equals(frame)


def test_sales_validation_normalizes_columns_deduplicates_and_preserves_zero_days():
    frame = pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-01", "2025-01-03"],
            "product_id": ["A", "A", "A"],
            "quantity_sold": [2, 2, 0],
            "unit_price": [4, 4, 4],
        }
    )
    validated = validate_sales_data(frame)
    assert len(validated) == 2
    assert validated["Category"].eq("Uncategorized").all()
    cleaned = clean_sales_data(frame)
    daily = daily_demand_series(cleaned, "A")
    assert daily.tolist() == [2.0, 0.0, 0.0]


def test_sales_validation_reports_missing_and_negative_values():
    with pytest.raises(ValueError, match="missing required"):
        validate_sales_data(pd.DataFrame({"Product_ID": ["A"]}))
    invalid = pd.DataFrame(
        {"Date": ["2025-01-01"], "Product_ID": ["A"], "Quantity_Sold": [-1], "Unit_Price": [2]}
    )
    with pytest.raises(ValueError, match="negative"):
        validate_sales_data(invalid)


def test_inventory_validation_rejects_duplicate_ids_and_bad_numbers():
    duplicate = pd.DataFrame(
        {
            "Product_ID": ["A", "A"],
            "Product_Name": ["one", "two"],
            "Category": ["x", "x"],
            "Current_Stock": [1, 2],
            "Unit_Cost": [1, 1],
            "Lead_Time_Days": [2, 2],
        }
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_inventory_data(duplicate)


def test_inventory_validation_tracks_optional_fields_and_rejects_invalid_inbound():
    base = pd.DataFrame(
        {
            "Product_ID": ["A"],
            "Product_Name": ["Alpha"],
            "Category": ["Tools"],
            "Current_Stock": [5],
            "Unit_Cost": [2],
            "Lead_Time_Days": [3],
        }
    )
    validated = validate_inventory_data(base)
    assert validated.loc[0, "On_Order_Quantity"] == 0
    assert not validated.loc[0, "_On_Order_Quantity_Provided"]
    assert not validated.loc[0, "_Supplier_ID_Provided"]
    blank_optionals = validate_inventory_data(
        base.assign(
            Lead_Time_Std_Days=[""],
            On_Order_Quantity=[""],
            Next_Receipt_Date=[""],
        )
    )
    assert not blank_optionals.loc[0, "_Lead_Time_Std_Days_Provided"]
    assert not blank_optionals.loc[0, "_On_Order_Quantity_Provided"]
    assert not blank_optionals.loc[0, "_Next_Receipt_Date_Provided"]

    inbound = validate_inventory_data(
        base.assign(on_order_quantity=[8], next_receipt_date=["2025-02-01"])
    )
    assert inbound.loc[0, "On_Order_Quantity"] == 8
    assert inbound.loc[0, "_On_Order_Quantity_Provided"]
    assert inbound.loc[0, "Next_Receipt_Date"] == pd.Timestamp("2025-02-01")

    with pytest.raises(ValueError, match="On_Order_Quantity"):
        validate_inventory_data(base.assign(On_Order_Quantity=[-1]))
    with pytest.raises(ValueError, match="Next_Receipt_Date"):
        validate_inventory_data(base.assign(Next_Receipt_Date=["not-a-date"]))
