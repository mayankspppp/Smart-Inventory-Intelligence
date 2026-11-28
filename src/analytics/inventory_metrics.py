"""Aggregated business metrics and actionable inventory alerts."""

import math

import pandas as pd


def inventory_kpis(inventory: pd.DataFrame) -> dict[str, float | int]:
    if inventory.empty:
        return {
            "products": 0,
            "inventory_value": 0.0,
            "reorder_count": 0,
            "out_of_stock_count": 0,
            "average_turnover": 0.0,
        }
    return {
        "products": int(inventory["Product_ID"].nunique()),
        "inventory_value": float((inventory["Current_Stock"] * inventory["Unit_Cost"]).sum()),
        "reorder_count": int(inventory["Status"].isin(["REORDER NOW", "OUT OF STOCK"]).sum()),
        "out_of_stock_count": int(inventory["Current_Stock"].le(0).sum()),
        "average_turnover": float(inventory["Inventory_Turnover"].mean()),
    }


def build_alerts(inventory: pd.DataFrame, forecast: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return high-priority inventory and forecast alerts."""
    alerts: list[dict] = []
    if inventory.empty:
        return pd.DataFrame(columns=["Severity", "Alert", "Product_ID", "Details"])
    for row in inventory.itertuples(index=False):
        on_order = float(getattr(row, "On_Order_Quantity", 0) or 0)
        stock_position = float(
            getattr(row, "Inventory_Position", row.Current_Stock + on_order)
        )
        if row.Current_Stock <= 0:
            alerts.append(
                {"Severity": "Critical", "Alert": "Out of stock", "Product_ID": row.Product_ID,
                 "Details": f"On-hand inventory is zero; {on_order:.0f} unit(s) are on order."}
            )
        elif stock_position <= row.Reorder_Point:
            alerts.append(
                {"Severity": "High", "Alert": "Low stock / reorder", "Product_ID": row.Product_ID,
                 "Details": (
                     f"Stock position is {stock_position:.0f} "
                     f"({row.Current_Stock:.0f} on hand + {on_order:.0f} on order), "
                     f"at/below ROP {row.Reorder_Point:.0f}."
                 )}
            )
        if row.Excess_Inventory:
            alerts.append(
                {"Severity": "Medium", "Alert": "Excess inventory", "Product_ID": row.Product_ID,
                 "Details": (
                     f"{getattr(row, 'Days_of_Inventory_Position', row.Days_of_Inventory_On_Hand):.0f} "
                     "days of demand covered by on-hand and on-order inventory."
                 )}
            )
        if row.Dead_Stock:
            alerts.append(
                {"Severity": "Medium", "Alert": "Dead stock", "Product_ID": row.Product_ID,
                 "Details": "No recent demand is available for this product."}
            )
        if getattr(row, "High_Demand", False):
            alerts.append(
                {"Severity": "Medium", "Alert": "High demand", "Product_ID": row.Product_ID,
                 "Details": "Daily demand is at least 1.5× the median active-product demand."}
            )
        expiry = getattr(row, "Expiry_Date", None)
        if expiry is not None and pd.notna(expiry):
            days = (pd.Timestamp(expiry) - pd.Timestamp.today().normalize()).days
            if 0 <= days <= 30:
                alerts.append(
                    {"Severity": "High", "Alert": "Near expiry", "Product_ID": row.Product_ID,
                     "Details": f"Expiry date is in {days} day(s)."}
                )
    if forecast is not None and not forecast.empty:
        inventory_by_id = inventory.set_index("Product_ID")
        for product_id, product_forecast in forecast.groupby("Product_ID"):
            if product_id not in inventory_by_id.index:
                continue
            item = inventory_by_id.loc[product_id]
            lead_time = max(0, math.ceil(float(item["Lead_Time_Days"])))
            if lead_time == 0:
                continue
            product_forecast = product_forecast.sort_values("Date").head(lead_time)
            if len(product_forecast) < lead_time:
                continue
            available = float(item["Current_Stock"])
            ordered = float(item.get("On_Order_Quantity", 0) or 0)
            receipt_date = pd.to_datetime(
                item.get("Next_Receipt_Date"), errors="coerce"
            )
            receipt_applied = False
            cumulative_demand = 0.0
            stockout_date = None
            for forecast_row in product_forecast.itertuples(index=False):
                forecast_date = pd.to_datetime(forecast_row.Date)
                if (
                    ordered > 0
                    and not receipt_applied
                    and pd.notna(receipt_date)
                    and forecast_date >= receipt_date
                ):
                    available += ordered
                    receipt_applied = True
                cumulative_demand += max(0.0, float(forecast_row.Forecast_Demand))
                if cumulative_demand >= available:
                    stockout_date = forecast_date
                    break
            if stockout_date is not None:
                receipt_note = (
                    f" {ordered:.0f} on-order unit(s) have no receipt date and were not counted."
                    if ordered > 0 and pd.isna(receipt_date)
                    else ""
                )
                alerts.append(
                    {
                        "Severity": "High",
                        "Alert": "Predicted stockout",
                        "Product_ID": product_id,
                        "Details": (
                            f"Forecast demand reaches {cumulative_demand:.0f} units by "
                            f"{stockout_date.date()} within the {lead_time}-day supplier lead time; "
                            f"{float(item['Current_Stock']):.0f} units are on hand."
                            f"{receipt_note}"
                        ),
                    }
                )
    alerts.sort(key=lambda item: {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}[item["Severity"]])
    return pd.DataFrame(alerts, columns=["Severity", "Alert", "Product_ID", "Details"])


def sales_analytics(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build monthly revenue, category revenue, and best-selling summaries."""
    if sales.empty:
        empty = pd.DataFrame()
        return empty, empty, empty
    data = sales.copy()
    data["Revenue"] = data["Quantity_Sold"] * data["Unit_Price"]
    data["Month"] = pd.to_datetime(data["Date"]).dt.to_period("M").astype(str)
    monthly = data.groupby("Month", as_index=False)["Revenue"].sum()
    category = data.groupby("Category", as_index=False)["Revenue"].sum().sort_values(
        "Revenue", ascending=False
    )
    products = (
        data.groupby("Product_ID", as_index=False)
        .agg(Units_Sold=("Quantity_Sold", "sum"), Revenue=("Revenue", "sum"))
        .sort_values("Units_Sold", ascending=False)
    )
    return monthly, category, products
