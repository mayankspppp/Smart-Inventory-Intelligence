"""Small SQLite repository for sales, products, and inventory."""

from pathlib import Path
from datetime import datetime, timezone
import sqlite3
from typing import Any
import uuid
import math

import pandas as pd


class DatabaseManager:
    """Persistent SQLite store; schema initialization never seeds or overwrites data."""

    def __init__(self, path: str | Path = "data/inventory.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS products (
                    product_id TEXT PRIMARY KEY,
                    product_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    supplier_id TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS inventory (
                    product_id TEXT PRIMARY KEY REFERENCES products(product_id) ON DELETE CASCADE,
                    current_stock REAL NOT NULL,
                    unit_cost REAL NOT NULL,
                    lead_time_days REAL NOT NULL,
                    lead_time_std_days REAL NOT NULL DEFAULT 0,
                    expiry_date TEXT,
                    on_order_quantity REAL NOT NULL DEFAULT 0,
                    next_receipt_date TEXT
                );
                CREATE TABLE IF NOT EXISTS sales (
                    sale_date TEXT NOT NULL,
                    product_id TEXT NOT NULL REFERENCES products(product_id) ON DELETE CASCADE,
                    quantity_sold REAL NOT NULL,
                    unit_price REAL NOT NULL,
                    category TEXT NOT NULL,
                    data_origin TEXT NOT NULL DEFAULT 'real',
                    PRIMARY KEY (sale_date, product_id)
                );
                CREATE TABLE IF NOT EXISTS forecast_predictions (
                    forecast_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    forecast_date TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    forecast_demand REAL NOT NULL,
                    forecast_lower_90 REAL,
                    forecast_upper_90 REAL,
                    data_origin TEXT NOT NULL,
                    PRIMARY KEY (forecast_id, product_id, forecast_date)
                );
                CREATE INDEX IF NOT EXISTS idx_forecast_actual_lookup
                    ON forecast_predictions(product_id, forecast_date, created_at);
                CREATE TABLE IF NOT EXISTS audit_log (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    occurred_at TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    entity TEXT NOT NULL,
                    records_affected INTEGER NOT NULL
                );
                """
            )
            inventory_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(inventory)")
            }
            if "on_order_quantity" not in inventory_columns:
                connection.execute(
                    "ALTER TABLE inventory ADD COLUMN on_order_quantity REAL NOT NULL DEFAULT 0"
                )
            if "next_receipt_date" not in inventory_columns:
                connection.execute(
                    "ALTER TABLE inventory ADD COLUMN next_receipt_date TEXT"
                )

    @staticmethod
    def _record_audit(
        connection: sqlite3.Connection,
        actor: str,
        action: str,
        entity: str,
        records_affected: int,
    ) -> None:
        connection.execute(
            """INSERT INTO audit_log(occurred_at, actor, action, entity, records_affected)
            VALUES (?, ?, ?, ?, ?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                actor,
                action,
                entity,
                records_affected,
            ),
        )

    def save_inventory(self, frame: pd.DataFrame, actor: str = "local") -> None:
        with self._connect() as connection:
            for row in frame.to_dict(orient="records"):
                product_id = str(row["Product_ID"])
                supplier_provided = bool(
                    row.get("_Supplier_ID_Provided", "Supplier_ID" in row)
                )
                connection.execute(
                    """INSERT INTO products(product_id, product_name, category, supplier_id)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(product_id) DO UPDATE SET
                    product_name=excluded.product_name, category=excluded.category,
                    supplier_id=CASE WHEN ? THEN excluded.supplier_id
                    ELSE products.supplier_id END""",
                    (
                        product_id,
                        str(row["Product_Name"]),
                        str(row["Category"]),
                        str(row.get("Supplier_ID", "")),
                        supplier_provided,
                    ),
                )
                expiry = row.get("Expiry_Date")
                expiry_string = pd.Timestamp(expiry).date().isoformat() if pd.notna(expiry) else None
                receipt = row.get("Next_Receipt_Date")
                receipt_string = (
                    pd.Timestamp(receipt).date().isoformat() if pd.notna(receipt) else None
                )
                lead_std_provided = bool(
                    row.get("_Lead_Time_Std_Days_Provided", "Lead_Time_Std_Days" in row)
                )
                expiry_provided = bool(
                    row.get("_Expiry_Date_Provided", "Expiry_Date" in row)
                )
                order_quantity_provided = bool(
                    row.get("_On_Order_Quantity_Provided", "On_Order_Quantity" in row)
                )
                receipt_date_provided = bool(
                    row.get("_Next_Receipt_Date_Provided", "Next_Receipt_Date" in row)
                )
                connection.execute(
                    """INSERT INTO inventory(product_id, current_stock, unit_cost,
                    lead_time_days, lead_time_std_days, expiry_date,
                    on_order_quantity, next_receipt_date)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(product_id) DO UPDATE SET current_stock=excluded.current_stock,
                    unit_cost=excluded.unit_cost, lead_time_days=excluded.lead_time_days,
                    lead_time_std_days=CASE WHEN ? THEN excluded.lead_time_std_days
                    ELSE inventory.lead_time_std_days END,
                    expiry_date=CASE WHEN ? THEN excluded.expiry_date
                    ELSE inventory.expiry_date END,
                    on_order_quantity=CASE WHEN ? THEN excluded.on_order_quantity
                    ELSE inventory.on_order_quantity END,
                    next_receipt_date=CASE WHEN ? THEN excluded.next_receipt_date
                    ELSE inventory.next_receipt_date END""",
                    (
                        product_id,
                        float(row["Current_Stock"]),
                        float(row["Unit_Cost"]),
                        float(row["Lead_Time_Days"]),
                        float(row.get("Lead_Time_Std_Days", 0) or 0),
                        expiry_string,
                        float(row.get("On_Order_Quantity", 0) or 0),
                        receipt_string,
                        lead_std_provided,
                        expiry_provided,
                        order_quantity_provided,
                        receipt_date_provided,
                    ),
                )
            if not frame.empty:
                self._record_audit(
                    connection, actor, "upsert", "inventory", len(frame)
                )

    def save_sales(
        self, frame: pd.DataFrame, origin: str = "real", actor: str = "local"
    ) -> None:
        sales = frame.copy()
        sales["Line_Revenue"] = sales["Quantity_Sold"] * sales["Unit_Price"]
        sales = (
            sales.groupby(["Date", "Product_ID"], as_index=False)
            .agg(
                Quantity_Sold=("Quantity_Sold", "sum"),
                Line_Revenue=("Line_Revenue", "sum"),
                Unit_Price=("Unit_Price", "mean"),
                Category=("Category", "last"),
            )
        )
        sold_mask = sales["Quantity_Sold"] > 0
        sales.loc[sold_mask, "Unit_Price"] = (
            sales.loc[sold_mask, "Line_Revenue"] / sales.loc[sold_mask, "Quantity_Sold"]
        )
        with self._connect() as connection:
            for row in sales.to_dict(orient="records"):
                product_id = str(row["Product_ID"])
                connection.execute(
                    """INSERT INTO products(product_id, product_name, category, supplier_id)
                    VALUES (?, ?, ?, '')
                    ON CONFLICT(product_id) DO UPDATE SET category=
                    CASE WHEN EXISTS (
                        SELECT 1 FROM inventory i WHERE i.product_id=excluded.product_id
                    ) THEN products.category
                    WHEN excluded.category != 'Uncategorized' THEN excluded.category
                    ELSE products.category END""",
                    (product_id, product_id, str(row.get("Category", "Uncategorized"))),
                )
                connection.execute(
                    """INSERT INTO sales(sale_date, product_id, quantity_sold, unit_price,
                    category, data_origin) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(sale_date, product_id) DO UPDATE SET
                    quantity_sold=excluded.quantity_sold, unit_price=excluded.unit_price,
                    category=excluded.category, data_origin=excluded.data_origin""",
                    (
                        pd.Timestamp(row["Date"]).date().isoformat(),
                        product_id,
                        float(row["Quantity_Sold"]),
                        float(row["Unit_Price"]),
                        str(row.get("Category", "Uncategorized")),
                        origin,
                    ),
                )
            if not sales.empty:
                self._record_audit(connection, actor, "upsert", "sales", len(sales))

    def get_inventory(self) -> pd.DataFrame:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT p.product_id AS Product_ID, p.product_name AS Product_Name,
                p.category AS Category, p.supplier_id AS Supplier_ID,
                i.current_stock AS Current_Stock, i.unit_cost AS Unit_Cost,
                i.lead_time_days AS Lead_Time_Days,
                i.lead_time_std_days AS Lead_Time_Std_Days, i.expiry_date AS Expiry_Date,
                i.on_order_quantity AS On_Order_Quantity,
                i.next_receipt_date AS Next_Receipt_Date
                FROM products p JOIN inventory i USING(product_id) ORDER BY p.product_id"""
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def get_products(self) -> pd.DataFrame:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT p.product_id AS Product_ID, p.product_name AS Product_Name,
                p.category AS Category, p.supplier_id AS Supplier_ID,
                i.current_stock AS Current_Stock, i.unit_cost AS Unit_Cost,
                i.lead_time_days AS Lead_Time_Days, i.lead_time_std_days AS Lead_Time_Std_Days,
                i.expiry_date AS Expiry_Date, i.on_order_quantity AS On_Order_Quantity,
                i.next_receipt_date AS Next_Receipt_Date
                FROM products p LEFT JOIN inventory i USING(product_id)
                ORDER BY p.product_id"""
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def get_sales(self, include_synthetic: bool = True) -> pd.DataFrame:
        where = "" if include_synthetic else "WHERE data_origin != 'synthetic'"
        with self._connect() as connection:
            rows = connection.execute(
                f"""SELECT s.sale_date AS Date, s.product_id AS Product_ID,
                s.quantity_sold AS Quantity_Sold, s.unit_price AS Unit_Price,
                CASE
                    WHEN i.product_id IS NULL THEN 'Unmatched Product'
                    ELSE COALESCE(
                        NULLIF(NULLIF(TRIM(p.category), ''), 'Uncategorized'),
                        NULLIF(NULLIF(TRIM(s.category), ''), 'Uncategorized'),
                        'Uncategorized'
                    )
                END AS Category,
                (i.product_id IS NOT NULL) AS Inventory_Matched,
                s.data_origin AS Data_Origin
                FROM sales s
                LEFT JOIN inventory i ON i.product_id = s.product_id
                LEFT JOIN products p ON p.product_id = s.product_id
                {where.replace('data_origin', 's.data_origin')}
                ORDER BY s.sale_date, s.product_id"""
            ).fetchall()
        result = pd.DataFrame([dict(row) for row in rows])
        if not result.empty:
            result["Date"] = pd.to_datetime(result["Date"])
        return result

    def save_product(self, values: dict[str, Any], actor: str = "local") -> None:
        product_id = str(values["Product_ID"]).strip()
        if not product_id:
            raise ValueError("Product_ID cannot be empty.")
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO products(product_id, product_name, category, supplier_id)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(product_id) DO UPDATE SET product_name=excluded.product_name,
                category=excluded.category, supplier_id=excluded.supplier_id""",
                (
                    product_id,
                    str(values["Product_Name"]),
                    str(values["Category"]),
                    str(values.get("Supplier_ID", "")),
                ),
            )
            if values.get("Current_Stock") is not None:
                connection.execute(
                    """INSERT INTO inventory(product_id, current_stock, unit_cost,
                    lead_time_days, lead_time_std_days, expiry_date,
                    on_order_quantity, next_receipt_date)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(product_id) DO UPDATE SET current_stock=excluded.current_stock,
                    unit_cost=excluded.unit_cost, lead_time_days=excluded.lead_time_days,
                    lead_time_std_days=excluded.lead_time_std_days,
                    expiry_date=excluded.expiry_date,
                    on_order_quantity=excluded.on_order_quantity,
                    next_receipt_date=excluded.next_receipt_date""",
                    (
                        product_id,
                        float(values["Current_Stock"]),
                        float(values["Unit_Cost"]),
                        float(values["Lead_Time_Days"]),
                        float(values.get("Lead_Time_Std_Days", 0)),
                        values.get("Expiry_Date"),
                        float(values.get("On_Order_Quantity", 0)),
                        values.get("Next_Receipt_Date"),
                    ),
                )
            self._record_audit(connection, actor, "upsert", "product", 1)

    def delete_product(self, product_id: str, actor: str = "local") -> None:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM products WHERE product_id = ?", (product_id,)
            )
            if cursor.rowcount:
                self._record_audit(connection, actor, "delete", "product", 1)

    def save_forecast_run(
        self,
        forecasts: pd.DataFrame,
        artifacts: dict[str, dict],
        data_origin: str = "real",
        actor: str = "local",
    ) -> str:
        """Persist a forecast run for later realized-accuracy monitoring."""
        if forecasts.empty:
            raise ValueError("Cannot persist an empty forecast run.")
        if data_origin not in {"real", "synthetic", "mixed"}:
            raise ValueError("data_origin must be real, synthetic, or mixed.")
        required = {"Date", "Product_ID", "Forecast_Demand"}
        if not required.issubset(forecasts.columns):
            raise ValueError(
                "Forecast data must include Date, Product_ID, and Forecast_Demand."
            )
        forecast_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            for row in forecasts.to_dict(orient="records"):
                product_id = str(row["Product_ID"])
                artifact = artifacts.get(product_id)
                if artifact is None:
                    raise ValueError(
                        f"Forecast run is missing model metadata for {product_id}."
                    )
                forecast_value = float(row["Forecast_Demand"])
                if not math.isfinite(forecast_value):
                    raise ValueError("Forecast values must be finite.")
                lower = row.get("Forecast_Lower_90")
                upper = row.get("Forecast_Upper_90")
                lower = float(lower) if pd.notna(lower) else None
                upper = float(upper) if pd.notna(upper) else None
                connection.execute(
                    """INSERT INTO forecast_predictions(
                        forecast_id, created_at, product_id, forecast_date, model_name,
                        horizon_days, forecast_demand, forecast_lower_90,
                        forecast_upper_90, data_origin
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        forecast_id,
                        created_at,
                        product_id,
                        pd.Timestamp(row["Date"]).date().isoformat(),
                        str(artifact["model_name"]),
                        int(artifact.get("evaluation_horizon_days", len(forecasts))),
                        forecast_value,
                        lower,
                        upper,
                        data_origin,
                    ),
                )
            self._record_audit(
                connection, actor, "create", "forecast_run", len(forecasts)
            )
        return forecast_id

    def get_forecast_accuracy(self, include_non_real: bool = False) -> pd.DataFrame:
        """Return forecast dates matched to observed sales, excluding synthetic by default."""
        origin_filter = "" if include_non_real else (
            "WHERE f.data_origin = 'real' AND s.data_origin = 'real'"
        )
        with self._connect() as connection:
            rows = connection.execute(
                f"""SELECT f.forecast_id AS Forecast_ID, f.created_at AS Created_At,
                f.product_id AS Product_ID, f.forecast_date AS Date,
                f.model_name AS Model, f.horizon_days AS Horizon_Days,
                f.forecast_demand AS Forecast_Demand,
                f.forecast_lower_90 AS Forecast_Lower_90,
                f.forecast_upper_90 AS Forecast_Upper_90,
                s.quantity_sold AS Actual_Demand,
                CASE WHEN f.forecast_lower_90 IS NOT NULL
                    AND f.forecast_upper_90 IS NOT NULL
                    AND s.quantity_sold BETWEEN f.forecast_lower_90 AND f.forecast_upper_90
                    THEN 1
                    WHEN f.forecast_lower_90 IS NOT NULL
                    AND f.forecast_upper_90 IS NOT NULL THEN 0
                    ELSE NULL END AS Within_Interval_90
                FROM forecast_predictions f
                JOIN sales s ON s.product_id = f.product_id
                    AND s.sale_date = f.forecast_date
                {origin_filter}
                ORDER BY f.created_at DESC, f.product_id, f.forecast_date"""
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def get_audit_log(self, limit: int = 100) -> pd.DataFrame:
        """Return recent metadata-only write events."""
        if not 1 <= limit <= 1000:
            raise ValueError("Audit limit must be between 1 and 1000.")
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT occurred_at AS Occurred_At, actor AS Actor,
                action AS Action, entity AS Entity, records_affected AS Records_Affected
                FROM audit_log ORDER BY audit_id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def backup_bytes(self) -> bytes:
        """Create a consistent SQLite backup in memory without touching source data."""
        with self._connect() as source, sqlite3.connect(":memory:") as destination:
            source.backup(destination)
            return destination.serialize()
