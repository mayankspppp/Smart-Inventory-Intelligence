"""End-to-end inventory policy and risk calculations."""

import math

import numpy as np
import pandas as pd

from src.optimization.abc_analysis import classify_abc
from src.optimization.eoq import economic_order_quantity
from src.optimization.reorder_point import reorder_point


def optimize_inventory(
    inventory: pd.DataFrame,
    sales: pd.DataFrame | None = None,
    service_level: float = 0.95,
    order_cost: float = 50.0,
    holding_cost_rate: float = 0.25,
    dead_stock_days: int = 90,
    excess_coverage_days: int = 120,
) -> pd.DataFrame:
    """Add replenishment, valuation, movement, and stockout risk recommendations."""
    if inventory.empty:
        return inventory.copy()
    result = inventory.copy()
    demand_summary = pd.DataFrame(
        columns=["Product_ID", "Daily_Demand_Mean", "Daily_Demand_Std", "Last_Sale_Date"]
    )
    if sales is not None and not sales.empty:
        sales = sales.copy()
        sales["Date"] = pd.to_datetime(sales["Date"])
        end_date = sales["Date"].max()
        window_start = end_date - pd.Timedelta(days=89)
        summary_rows = []
        for product_id, product_sales in sales.groupby("Product_ID"):
            first_day = product_sales["Date"].min()
            start = max(first_day, window_start)
            daily = (
                product_sales.loc[product_sales["Date"] >= start]
                .groupby("Date")["Quantity_Sold"]
                .sum()
                .reindex(pd.date_range(start, end_date, freq="D"), fill_value=0)
            )
            sold = product_sales.loc[product_sales["Quantity_Sold"] > 0, "Date"]
            summary_rows.append(
                {
                    "Product_ID": product_id,
                    "Daily_Demand_Mean": float(daily.mean()) if not daily.empty else 0.0,
                    "Daily_Demand_Std": float(daily.std(ddof=1)) if len(daily) > 1 else 0.0,
                    "Last_Sale_Date": sold.max() if not sold.empty else pd.NaT,
                }
            )
        demand_summary = pd.DataFrame(summary_rows)
    result = result.merge(demand_summary, on="Product_ID", how="left")
    result["Daily_Demand_Mean"] = pd.to_numeric(
        result["Daily_Demand_Mean"], errors="coerce"
    ).fillna(0).clip(lower=0)
    result["Daily_Demand_Std"] = pd.to_numeric(
        result["Daily_Demand_Std"], errors="coerce"
    ).fillna(0).clip(lower=0)
    if "On_Order_Quantity" not in result.columns:
        result["On_Order_Quantity"] = 0.0
    result["On_Order_Quantity"] = pd.to_numeric(
        result["On_Order_Quantity"], errors="coerce"
    ).fillna(0).clip(lower=0)
    if "Next_Receipt_Date" not in result.columns:
        result["Next_Receipt_Date"] = pd.NaT
    result["Next_Receipt_Date"] = pd.to_datetime(
        result["Next_Receipt_Date"], errors="coerce"
    )
    result["Inventory_Position"] = result["Current_Stock"] + result["On_Order_Quantity"]
    result["Inventory_Position_Value"] = result["Inventory_Position"] * result["Unit_Cost"]
    if "Lead_Time_Std_Days" not in result.columns:
        result["Lead_Time_Std_Days"] = 0.0
    result["Lead_Time_Std_Days"] = pd.to_numeric(
        result["Lead_Time_Std_Days"], errors="coerce"
    ).fillna(0).clip(lower=0)
    result["Safety_Stock"] = result.apply(
        lambda row: max(
            0.0,
            reorder_point(
                row["Daily_Demand_Mean"],
                row["Daily_Demand_Std"],
                float(row["Lead_Time_Days"]),
                row["Lead_Time_Std_Days"],
                service_level,
            )
            - row["Daily_Demand_Mean"] * float(row["Lead_Time_Days"]),
        ),
        axis=1,
    )
    result["Reorder_Point"] = (
        result["Daily_Demand_Mean"] * result["Lead_Time_Days"] + result["Safety_Stock"]
    )
    result["Annual_Demand"] = result["Daily_Demand_Mean"] * 365
    result["Annual_Value"] = result["Annual_Demand"] * result["Unit_Cost"]
    result["EOQ"] = result.apply(
        lambda row: economic_order_quantity(
            row["Annual_Demand"],
            order_cost,
            float(row["Unit_Cost"]) * holding_cost_rate,
        ),
        axis=1,
    )
    result["Optimal_Reorder_Quantity"] = np.where(
        result["Inventory_Position"] <= result["Reorder_Point"],
        np.maximum(result["EOQ"], result["Reorder_Point"] - result["Inventory_Position"]),
        0.0,
    )
    result["Days_of_Inventory_On_Hand"] = np.where(
        result["Daily_Demand_Mean"] > 0,
        result["Current_Stock"] / result["Daily_Demand_Mean"],
        np.inf,
    )
    result["Inventory_Turnover"] = np.where(
        result["Unit_Cost"] * result["Current_Stock"] > 0,
        result["Annual_Value"] / (result["Unit_Cost"] * result["Current_Stock"]),
        0.0,
    )
    lead_demand_mean = result["Daily_Demand_Mean"] * result["Lead_Time_Days"]
    standard_deviation = np.sqrt(
        result["Lead_Time_Days"] * result["Daily_Demand_Std"] ** 2
        + result["Daily_Demand_Mean"] ** 2 * result["Lead_Time_Std_Days"] ** 2
    )
    z_values = (result["Current_Stock"] - lead_demand_mean) / standard_deviation.replace(0, np.nan)
    cdf = 0.5 * (1 + z_values.map(lambda value: math.erf(value / np.sqrt(2)) if pd.notna(value) else 0))
    result["Stockout_Risk"] = np.where(
        standard_deviation > 0,
        (1 - cdf).clip(0, 1),
        (result["Current_Stock"] < lead_demand_mean).astype(float),
    )
    result["Status"] = np.select(
        [
            result["Current_Stock"] <= 0,
            result["Inventory_Position"] <= result["Reorder_Point"],
        ],
        ["OUT OF STOCK", "REORDER NOW"],
        default="STABLE",
    )
    result["Days_of_Inventory_Position"] = np.where(
        result["Daily_Demand_Mean"] > 0,
        result["Inventory_Position"] / result["Daily_Demand_Mean"],
        np.inf,
    )
    result["Excess_Inventory"] = result["Daily_Demand_Mean"].gt(0) & (
        result["Days_of_Inventory_Position"] > excess_coverage_days
    )
    result["Dead_Stock"] = result["Daily_Demand_Mean"].eq(0)
    if "Last_Sale_Date" in result.columns and sales is not None and not sales.empty:
        age = (sales["Date"].max() - pd.to_datetime(result["Last_Sale_Date"])).dt.days
        result["Dead_Stock"] = result["Dead_Stock"] | age.ge(dead_stock_days).fillna(False)
    positive_demands = result.loc[result["Daily_Demand_Mean"] > 0, "Daily_Demand_Mean"]
    high_demand_threshold = positive_demands.median() * 1.5 if not positive_demands.empty else float("inf")
    result["High_Demand"] = result["Daily_Demand_Mean"] >= high_demand_threshold
    result = classify_abc(result)
    return result.sort_values(["Stockout_Risk", "Annual_Value"], ascending=[False, False])
