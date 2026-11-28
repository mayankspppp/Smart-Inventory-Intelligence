"""Seasonal demand profiles and ABC-XYZ inventory segmentation."""

import numpy as np
import pandas as pd


def seasonal_demand_profiles(
    sales: pd.DataFrame, product_id: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return observed weekday and month-of-year mean demand profiles."""
    if sales.empty:
        empty = pd.DataFrame()
        return empty, empty
    data = sales.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="raise")
    if product_id is not None:
        data = data.loc[data["Product_ID"].astype(str).eq(str(product_id))]
    if data.empty:
        empty = pd.DataFrame()
        return empty, empty
    daily_parts = []
    for current_product, group in data.groupby("Product_ID"):
        observed = group.groupby("Date")["Quantity_Sold"].sum()
        calendar = pd.date_range(observed.index.min(), observed.index.max(), freq="D")
        series = observed.reindex(calendar, fill_value=0.0)
        daily_parts.append(
            pd.DataFrame(
                {
                    "Product_ID": str(current_product),
                    "Date": calendar,
                    "Quantity_Sold": series.to_numpy(),
                }
            )
        )
    daily = pd.concat(daily_parts, ignore_index=True)
    daily["Weekday"] = daily["Date"].dt.day_name()
    daily["Month_Number"] = daily["Date"].dt.month
    weekday = (
        daily.groupby(["Product_ID", "Weekday"], as_index=False)["Quantity_Sold"]
        .mean()
        .rename(columns={"Quantity_Sold": "Mean_Daily_Demand"})
    )
    monthly = (
        daily.groupby(["Product_ID", "Month_Number"], as_index=False)["Quantity_Sold"]
        .mean()
        .rename(columns={"Quantity_Sold": "Mean_Daily_Demand"})
    )
    return weekday, monthly


def classify_abc_xyz(
    inventory: pd.DataFrame,
    sales: pd.DataFrame,
    cv_thresholds: tuple[float, float] = (0.5, 1.0),
    window_days: int = 90,
) -> pd.DataFrame:
    """Add XYZ demand variability classes alongside existing ABC value classes."""
    if not 0 < cv_thresholds[0] < cv_thresholds[1]:
        raise ValueError("XYZ CV thresholds must be positive and increasing.")
    if window_days < 2:
        raise ValueError("window_days must be at least 2.")
    if inventory.empty:
        result = inventory.copy()
        result["Demand_CV"] = pd.Series(dtype=float)
        result["XYZ_Category"] = pd.Series(dtype=str)
        result["ABC_XYZ"] = pd.Series(dtype=str)
        return result
    if sales.empty:
        result = inventory.copy()
        result["Demand_CV"] = np.nan
        result["XYZ_Category"] = "Unclassified"
        result["ABC_XYZ"] = result.get("ABC_Category", "Unclassified") + "-Unclassified"
        return result

    data = sales.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="raise")
    end_date = data["Date"].max().normalize()
    dates = pd.date_range(end_date - pd.Timedelta(days=window_days - 1), end_date, freq="D")
    rows = []
    for product_id, product_sales in data.groupby("Product_ID"):
        first_observed = product_sales["Date"].min().normalize()
        product_dates = dates[dates >= first_observed]
        if product_dates.empty:
            continue
        daily = (
            product_sales.groupby("Date")["Quantity_Sold"]
            .sum()
            .reindex(product_dates, fill_value=0)
        )
        mean = float(daily.mean())
        cv = float(daily.std(ddof=1) / mean) if mean > 0 else np.nan
        if mean == 0:
            category = "Z (Irregular)"
        elif cv <= cv_thresholds[0]:
            category = "X (Stable)"
        elif cv <= cv_thresholds[1]:
            category = "Y (Variable)"
        else:
            category = "Z (Irregular)"
        rows.append(
            {
                "Product_ID": str(product_id),
                "Demand_CV": cv,
                "XYZ_Category": category,
                "Demand_Window_Days": window_days,
                "Demand_Window_End": end_date.date().isoformat(),
            }
        )
    profiles = pd.DataFrame(rows)
    result = inventory.merge(profiles, on="Product_ID", how="left")
    result["XYZ_Category"] = result["XYZ_Category"].fillna("Unclassified")
    if "ABC_Category" not in result.columns:
        result["ABC_Category"] = "Unclassified"
    result["ABC_XYZ"] = (
        result["ABC_Category"].astype(str).str[0]
        + "-"
        + result["XYZ_Category"].str[0]
    )
    return result


def working_capital_metrics(
    optimized_inventory: pd.DataFrame,
    holding_cost_rate: float = 0.25,
    excess_coverage_days: int = 120,
) -> dict[str, float]:
    """Estimate stock value and carrying exposure using explicit unit-cost assumptions."""
    if holding_cost_rate < 0:
        raise ValueError("holding_cost_rate cannot be negative.")
    if excess_coverage_days <= 0:
        raise ValueError("excess_coverage_days must be positive.")
    if optimized_inventory.empty:
        return {
            "on_hand_value": 0.0,
            "inventory_position_value": 0.0,
            "annual_carrying_cost": 0.0,
            "excess_position_value": 0.0,
            "excess_annual_carrying_cost": 0.0,
        }
    frame = optimized_inventory.copy()
    on_hand_value = frame["Current_Stock"] * frame["Unit_Cost"]
    position = frame.get(
        "Inventory_Position",
        frame["Current_Stock"] + frame.get("On_Order_Quantity", 0.0),
    )
    position_value = position * frame["Unit_Cost"]
    expected_coverage = frame["Daily_Demand_Mean"].clip(lower=0) * excess_coverage_days
    excess_units = (position - expected_coverage).clip(lower=0)
    excess_value = excess_units * frame["Unit_Cost"]
    return {
        "on_hand_value": float(on_hand_value.sum()),
        "inventory_position_value": float(position_value.sum()),
        "annual_carrying_cost": float(position_value.sum() * holding_cost_rate),
        "excess_position_value": float(excess_value.sum()),
        "excess_annual_carrying_cost": float(excess_value.sum() * holding_cost_rate),
    }
