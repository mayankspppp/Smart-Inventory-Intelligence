import math

import pandas as pd
import pytest

from src.optimization.abc_analysis import classify_abc
from src.analytics.inventory_metrics import build_alerts
from src.optimization.eoq import economic_order_quantity
from src.optimization.engine import optimize_inventory
from src.optimization.reorder_point import reorder_point
from src.optimization.safety_stock import safety_stock


def test_safety_stock_and_reorder_point_include_lead_time_variability():
    base = safety_stock(10, 2, 5, 0)
    variable = safety_stock(10, 2, 5, 2)
    assert variable > base
    assert reorder_point(10, 2, 5, 2) == pytest.approx(50 + variable)


def test_eoq_and_zero_value_abc_are_safe():
    assert economic_order_quantity(100, 50, 5) == pytest.approx(math.sqrt(2000))
    result = classify_abc(pd.DataFrame({"Annual_Value": [0, 0]}))
    assert result["ABC_Category"].eq("C (Low Value)").all()


def test_inventory_engine_returns_reorder_risk_and_zero_demand_status():
    inventory = pd.DataFrame(
        {
            "Product_ID": ["A", "B"],
            "Product_Name": ["active", "inactive"],
            "Category": ["x", "x"],
            "Current_Stock": [1, 4],
            "Unit_Cost": [10, 5],
            "Lead_Time_Days": [5, 2],
            "Lead_Time_Std_Days": [1, 0],
        }
    )
    sales = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2025-01-01"] * 3),
            "Product_ID": ["A", "A", "B"],
            "Quantity_Sold": [10, 10, 0],
            "Unit_Price": [20, 20, 5],
            "Category": ["x", "x", "x"],
        }
    )
    optimized = optimize_inventory(inventory, sales)
    active = optimized.set_index("Product_ID").loc["A"]
    inactive = optimized.set_index("Product_ID").loc["B"]
    assert active["Status"] == "OUT OF STOCK" or active["Status"] == "REORDER NOW"
    assert 0 <= active["Stockout_Risk"] <= 1
    assert bool(inactive["Dead_Stock"])


def test_on_order_stock_changes_reorder_position_but_not_on_hand_coverage():
    inventory = pd.DataFrame(
        {
            "Product_ID": ["A"],
            "Product_Name": ["active"],
            "Category": ["x"],
            "Current_Stock": [5],
            "On_Order_Quantity": [30],
            "Unit_Cost": [10],
            "Lead_Time_Days": [2],
        }
    )
    sales = pd.DataFrame(
        {
            "Date": pd.date_range("2025-01-01", periods=5),
            "Product_ID": ["A"] * 5,
            "Quantity_Sold": [1] * 5,
            "Unit_Price": [20] * 5,
        }
    )
    result = optimize_inventory(inventory, sales).iloc[0]
    assert result["Inventory_Position"] == 35
    assert result["Status"] == "STABLE"
    assert result["Optimal_Reorder_Quantity"] == 0
    assert result["Days_of_Inventory_On_Hand"] == pytest.approx(5)
    assert result["Days_of_Inventory_Position"] == pytest.approx(35)


def test_forecast_stockout_uses_lead_time_and_dated_receipts():
    inventory = pd.DataFrame(
        {
            "Product_ID": ["A"],
            "Product_Name": ["active"],
            "Category": ["x"],
            "Current_Stock": [10],
            "On_Order_Quantity": [10],
            "Next_Receipt_Date": ["2025-01-05"],
            "Unit_Cost": [10],
            "Lead_Time_Days": [3],
        }
    )
    sales = pd.DataFrame(
        {
            "Date": pd.date_range("2025-01-01", periods=3),
            "Product_ID": ["A"] * 3,
            "Quantity_Sold": [4] * 3,
            "Unit_Price": [20] * 3,
        }
    )
    optimized = optimize_inventory(inventory, sales)
    forecast = pd.DataFrame(
        {
            "Product_ID": ["A"] * 3,
            "Date": pd.date_range("2025-01-04", periods=3),
            "Forecast_Demand": [4.0, 4.0, 4.0],
        }
    )
    alerts = build_alerts(optimized, forecast)
    assert not alerts["Alert"].eq("Predicted stockout").any()

    inventory["Next_Receipt_Date"] = "2025-01-07"
    alerts_after_lead = build_alerts(optimize_inventory(inventory, sales), forecast)
    predicted = alerts_after_lead[alerts_after_lead["Alert"].eq("Predicted stockout")]
    assert len(predicted) == 1
    assert "3-day supplier lead time" in predicted.iloc[0]["Details"]


def test_demand_outside_lead_time_does_not_trigger_predicted_stockout():
    inventory = pd.DataFrame(
        {
            "Product_ID": ["A"],
            "Product_Name": ["active"],
            "Category": ["x"],
            "Current_Stock": [100],
            "Unit_Cost": [10],
            "Lead_Time_Days": [2],
        }
    )
    sales = pd.DataFrame(
        {
            "Date": pd.date_range("2025-01-01", periods=5),
            "Product_ID": ["A"] * 5,
            "Quantity_Sold": [1] * 5,
            "Unit_Price": [20] * 5,
        }
    )
    forecast = pd.DataFrame(
        {
            "Product_ID": ["A"] * 7,
            "Date": pd.date_range("2025-01-06", periods=7),
            "Forecast_Demand": [1, 1, 50, 50, 50, 50, 50],
        }
    )
    alerts = build_alerts(optimize_inventory(inventory, sales), forecast)
    assert forecast["Forecast_Demand"].sum() > inventory.loc[0, "Current_Stock"]
    assert not alerts["Alert"].eq("Predicted stockout").any()
