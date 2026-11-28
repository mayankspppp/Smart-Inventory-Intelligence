import sys

import numpy as np
import pandas as pd
import pytest

from src.analytics.advanced_metrics import (
    classify_abc_xyz,
    seasonal_demand_profiles,
    working_capital_metrics,
)
from src.analytics.assistant import answer_inventory_question
from src.forecasting.explainability import (
    feature_importance,
    product_forecast_context,
    shap_summary_figure,
    ShapUnavailableError,
)
from src.forecasting.train import MovingAverageBaseline, SeasonalNaiveBaseline
from src.optimization.decision_engine import build_inventory_recommendations
from src.optimization.engine import optimize_inventory
from src.optimization.scenarios import (
    ScenarioAssumptions,
    simulate_inventory_scenario,
)


def _inventory() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Product_ID": ["A"],
            "Product_Name": ["Alpha"],
            "Category": ["Tools"],
            "Current_Stock": [1.0],
            "On_Order_Quantity": [0.0],
            "Unit_Cost": [10.0],
            "Lead_Time_Days": [2.0],
            "Supplier_ID": [""],
        }
    )


def _sales(days: int = 100) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.date_range("2025-01-01", periods=days),
            "Product_ID": ["A"] * days,
            "Quantity_Sold": np.full(days, 3.0),
            "Unit_Price": np.full(days, 20.0),
        }
    )


def test_explainability_feature_drivers_and_product_context():
    features = feature_importance(
        MovingAverageBaseline(), ["rolling_mean_7", "lag_7"]
    )
    assert features.iloc[0]["Feature"] == "rolling_mean_7"
    seasonal = feature_importance(
        SeasonalNaiveBaseline(), ["rolling_mean_7", "lag_7"]
    )
    assert seasonal.iloc[0]["Feature"] == "lag_7"

    sample_sales = _sales(35)
    row, context = product_forecast_context(sample_sales, "A")
    assert row.loc[0, "lag_1"] == 3
    assert row.loc[0, "rolling_mean_7"] == 3
    assert context["Forecast_Date"] == "2025-02-05"
    assert context["Historical_Days"] == 35


def test_shap_request_reports_missing_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "shap", None)
    background = pd.DataFrame(columns=["day_of_week"])
    with pytest.raises(ShapUnavailableError, match="requirements-advanced"):
        shap_summary_figure(object(), background)


def test_abc_xyz_classifies_stable_variable_and_irregular_demand():
    dates = pd.date_range("2025-01-01", periods=4)
    quantities = {
        "A": [10, 10, 10, 10],
        "B": [5, 15, 5, 15],
        "C": [0, 20, 0, 20],
    }
    sales = pd.DataFrame(
        [
            {"Date": date, "Product_ID": product, "Quantity_Sold": quantity}
            for product, values in quantities.items()
            for date, quantity in zip(dates, values)
        ]
    )
    inventory = pd.DataFrame(
        {
            "Product_ID": ["A", "B", "C", "MISSING"],
            "ABC_Category": ["A", "B", "C", "C"],
            "Annual_Value": [100, 50, 25, 0],
        }
    )
    result = classify_abc_xyz(inventory, sales, window_days=4).set_index("Product_ID")
    assert result.loc["A", "XYZ_Category"] == "X (Stable)"
    assert result.loc["B", "XYZ_Category"] == "Y (Variable)"
    assert result.loc["C", "XYZ_Category"] == "Z (Irregular)"
    assert result.loc["MISSING", "XYZ_Category"] == "Unclassified"
    assert result.loc["A", "ABC_XYZ"] == "A-X"


def test_seasonal_profiles_and_working_capital_use_observed_history():
    sales = _sales(14)
    weekday, monthly = seasonal_demand_profiles(sales, "A")
    assert weekday["Mean_Daily_Demand"].eq(3).all()
    assert monthly.iloc[0]["Mean_Daily_Demand"] == 3

    optimized = optimize_inventory(_inventory(), sales)
    metrics = working_capital_metrics(
        optimized, holding_cost_rate=0.25, excess_coverage_days=2
    )
    assert metrics["on_hand_value"] == 10
    assert metrics["inventory_position_value"] == 10
    assert metrics["excess_position_value"] == 0


def test_decision_recommendations_include_formula_basis_and_evidence():
    sales = _sales(200)
    optimized = optimize_inventory(_inventory(), sales)
    recommendations = build_inventory_recommendations(optimized, sales)
    row = recommendations.iloc[0]
    assert row["Recommendation"] == "Reorder"
    assert row["Recommended_Quantity"] > 0
    assert row["Confidence"] == "High"
    assert "200 distinct recorded dates" in row["Confidence_Basis"]
    assert "Supplier_ID" in row["Supplier_Selection"]
    assert "ROP" in row["Reason"]


def test_scenario_changes_assumptions_without_mutating_source_data():
    inventory = _inventory()
    sales = _sales(100)
    inventory_before = inventory.copy(deep=True)
    sales_before = sales.copy(deep=True)
    assumptions = ScenarioAssumptions(
        demand_growth_pct=100,
        lead_time_change_days=2,
        unit_cost_change_pct=10,
        holding_cost_rate=0.30,
        order_cost=100,
        purchase_budget=50,
        service_level=0.99,
    )
    summary, details = simulate_inventory_scenario(inventory, sales, assumptions)
    baseline = summary.set_index("Scenario").loc["Baseline"]
    scenario = summary.set_index("Scenario").loc["Scenario"]
    assert scenario["Purchase_Cost"] <= 50
    assert scenario["Budget_Exceeded"] == 0
    assert scenario["Estimated_Annual_Carrying_Cost"] > baseline["Estimated_Annual_Carrying_Cost"]
    assert details.loc[0, "Lead_Time_Days"] == 4
    pd.testing.assert_frame_equal(inventory, inventory_before)
    pd.testing.assert_frame_equal(sales, sales_before)

    with pytest.raises(ValueError, match="below -100"):
        ScenarioAssumptions(demand_growth_pct=-101).validate()


def test_assistant_answers_only_from_structured_inventory_inputs():
    sales = _sales(40)
    optimized = optimize_inventory(_inventory(), sales)
    stock_answer = answer_inventory_question("How much stock is available for A?", optimized, sales)
    assert "1.0 units on hand" in stock_answer
    forecast_answer = answer_inventory_question("Forecast demand for A", optimized, sales)
    assert "No generated forecast" in forecast_answer
    supplier_answer = answer_inventory_question("Who is the best supplier?", optimized, sales)
    assert "no Supplier_ID" in supplier_answer
    unsupported = answer_inventory_question("Tell me a joke", optimized, sales)
    assert "cannot place or approve orders" in unsupported
