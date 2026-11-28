"""Clearly labelled, deterministic synthetic datasets for demos and templates."""

from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_data(
    days: int = 365, product_count: int = 20, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate seasonal illustrative sales and inventory, never real-world evidence."""
    if days < 1 or product_count < 1:
        raise ValueError("days and product_count must be positive.")
    rng = np.random.default_rng(seed)
    categories = ["Electronics", "Grocery", "Home", "Personal Care", "Pharma"]
    patterns = ["steady", "weekend", "seasonal", "sparse"]
    end_date = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    dates = pd.date_range(end=end_date, periods=days, freq="D")
    sales_rows = []
    inventory_rows = []
    for index in range(product_count):
        product_id = f"DEMO-{index + 1:03d}"
        category = categories[index % len(categories)]
        pattern = patterns[index % len(patterns)]
        baseline = float(rng.integers(8, 70))
        demand = []
        for date in dates:
            seasonal = 1 + 0.18 * np.sin(2 * np.pi * date.dayofyear / 365.25)
            weekday = 1.25 if pattern == "weekend" and date.dayofweek >= 5 else 1.0
            sporadic = 0.18 if pattern == "sparse" and rng.random() < 0.65 else 1.0
            quantity = max(0, int(rng.poisson(baseline * seasonal * weekday * sporadic)))
            demand.append(quantity)
            sales_rows.append(
                {
                    "Date": date,
                    "Product_ID": product_id,
                    "Quantity_Sold": quantity,
                    "Unit_Price": round(float(rng.uniform(8, 250)), 2),
                    "Category": category,
                    "Data_Origin": "synthetic",
                }
            )
        inventory_rows.append(
            {
                "Product_ID": product_id,
                "Product_Name": f"Demo {category} Product {index + 1:02d}",
                "Category": category,
                "Current_Stock": int(np.mean(demand[-30:]) * rng.integers(5, 65)),
                "Unit_Cost": round(float(rng.uniform(4, 150)), 2),
                "Lead_Time_Days": int(rng.integers(2, 22)),
                "Lead_Time_Std_Days": round(float(rng.uniform(0, 3)), 1),
                "Supplier_ID": f"SUP-{index % 6 + 1:02d}",
                "Expiry_Date": pd.NaT,
            }
        )
    return pd.DataFrame(sales_rows), pd.DataFrame(inventory_rows)


def ensure_sample_files(directory: str | Path = "data/sample") -> tuple[Path, Path]:
    """Create sample files if absent; existing files are never replaced."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sales_path = directory / "synthetic_sales_demo.csv"
    inventory_path = directory / "synthetic_inventory_demo.csv"
    if not sales_path.exists() or not inventory_path.exists():
        sales, inventory = generate_synthetic_data()
        if not sales_path.exists():
            sales.to_csv(sales_path, index=False)
        if not inventory_path.exists():
            inventory.to_csv(inventory_path, index=False)
    return sales_path, inventory_path
