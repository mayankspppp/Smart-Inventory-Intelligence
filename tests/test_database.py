import sqlite3

import pandas as pd

from src.database.db_manager import DatabaseManager
from src.utils.validators import validate_inventory_data


def test_database_persists_records_and_upserts_only_matching_keys(tmp_path):
    database = DatabaseManager(tmp_path / "inventory.sqlite")
    inventory = pd.DataFrame(
        {
            "Product_ID": ["A"],
            "Product_Name": ["Alpha"],
            "Category": ["Tools"],
            "Current_Stock": [10],
            "Unit_Cost": [2.5],
            "Lead_Time_Days": [4],
            "Lead_Time_Std_Days": [1],
            "Supplier_ID": ["S1"],
            "Expiry_Date": [pd.NaT],
        }
    )
    database.save_inventory(inventory)
    sales = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
            "Product_ID": ["A", "A"],
            "Quantity_Sold": [2, 1],
            "Unit_Price": [5, 8],
            "Category": ["Tools", "Tools"],
        }
    )
    database.save_sales(sales)
    conflicting_sales_category = sales.assign(Category="Wrong sales category")
    database.save_sales(conflicting_sales_category)
    database.save_inventory(inventory.assign(Current_Stock=8))
    assert database.get_inventory().iloc[0]["Current_Stock"] == 8
    assert len(database.get_sales()) == 1
    persisted_sale = database.get_sales().iloc[0]
    assert persisted_sale["Quantity_Sold"] == 3
    assert persisted_sale["Unit_Price"] == 6
    assert persisted_sale["Category"] == "Tools"
    assert bool(persisted_sale["Inventory_Matched"])

    unmatched = sales.assign(Product_ID="OUTSIDE", Category="Uncategorized")
    database.save_sales(unmatched)
    unmatched_sale = database.get_sales().query("Product_ID == 'OUTSIDE'").iloc[0]
    assert unmatched_sale["Category"] == "Unmatched Product"
    assert not bool(unmatched_sale["Inventory_Matched"])


def test_optional_inventory_upload_fields_do_not_clear_saved_values(tmp_path):
    database = DatabaseManager(tmp_path / "inventory.sqlite")
    original = pd.DataFrame(
        {
            "Product_ID": ["A"],
            "Product_Name": ["Alpha"],
            "Category": ["Tools"],
            "Current_Stock": [10],
            "Unit_Cost": [2.5],
            "Lead_Time_Days": [4],
            "Lead_Time_Std_Days": [1.5],
            "Supplier_ID": ["S1"],
            "Expiry_Date": ["2026-06-01"],
            "On_Order_Quantity": [12],
            "Next_Receipt_Date": ["2025-03-01"],
        }
    )
    database.save_inventory(validate_inventory_data(original))
    minimal_upload = validate_inventory_data(
        original[
            [
                "Product_ID",
                "Product_Name",
                "Category",
                "Current_Stock",
                "Unit_Cost",
                "Lead_Time_Days",
            ]
        ].assign(Current_Stock=8)
    )
    database.save_inventory(minimal_upload)

    saved = database.get_inventory().iloc[0]
    assert saved["Current_Stock"] == 8
    assert saved["Lead_Time_Std_Days"] == 1.5
    assert saved["Supplier_ID"] == "S1"
    assert saved["Expiry_Date"] == "2026-06-01"
    assert saved["On_Order_Quantity"] == 12
    assert saved["Next_Receipt_Date"] == "2025-03-01"


def test_inventory_schema_migration_preserves_existing_rows(tmp_path):
    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE products (
                product_id TEXT PRIMARY KEY, product_name TEXT NOT NULL,
                category TEXT NOT NULL, supplier_id TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE inventory (
                product_id TEXT PRIMARY KEY, current_stock REAL NOT NULL,
                unit_cost REAL NOT NULL, lead_time_days REAL NOT NULL,
                lead_time_std_days REAL NOT NULL DEFAULT 0, expiry_date TEXT
            );
            INSERT INTO products VALUES ('A', 'Alpha', 'Tools', 'S1');
            INSERT INTO inventory VALUES ('A', 15, 2.5, 4, 1, NULL);
            """
        )

    database = DatabaseManager(path)
    saved = database.get_inventory().iloc[0]
    assert saved["Product_ID"] == "A"
    assert saved["Current_Stock"] == 15
    assert saved["Supplier_ID"] == "S1"
    assert saved["On_Order_Quantity"] == 0
    assert pd.isna(saved["Next_Receipt_Date"])
