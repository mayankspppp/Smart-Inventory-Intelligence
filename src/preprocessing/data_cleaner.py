"""Preprocessing helpers for historical and product-level demand."""

import pandas as pd

from src.utils.validators import validate_sales_data


def clean_sales_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate sales and collapse duplicate product/date observations."""
    sales = validate_sales_data(frame)
    aggregated = (
        sales.groupby(["Date", "Product_ID"], as_index=False)
        .agg(
            Quantity_Sold=("Quantity_Sold", "sum"),
            Unit_Price=("Unit_Price", "mean"),
            Category=("Category", "last"),
            Outlier_Flag=("Outlier_Flag", "max"),
        )
        .sort_values(["Product_ID", "Date"])
    )
    return aggregated.reset_index(drop=True)


def daily_demand_series(sales: pd.DataFrame, product_id: str) -> pd.Series:
    """Return a continuous daily demand series with unobserved days set to zero."""
    subset = sales.loc[sales["Product_ID"].astype(str).eq(str(product_id))]
    if subset.empty:
        return pd.Series(dtype=float, name="Quantity_Sold")
    daily = subset.groupby("Date")["Quantity_Sold"].sum().sort_index()
    calendar = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    demand = daily.reindex(calendar, fill_value=0).astype(float)
    demand.index.name = "Date"
    demand.name = "Quantity_Sold"
    return demand
