"""Restricted, query-only assistant backed by validated inventory data."""

import pandas as pd


def answer_inventory_question(
    question: str,
    inventory: pd.DataFrame,
    sales: pd.DataFrame,
    forecast: pd.DataFrame | None = None,
) -> str:
    """Answer supported intents with calculated values; never initiate transactions."""
    prompt = question.strip().casefold()
    if not prompt:
        return "Enter a question about stock, forecasts, reorder actions, risk, valuation, sales, or suppliers."
    if inventory.empty:
        return "Inventory records are unavailable. Upload inventory data before requesting an inventory answer."

    products = inventory.copy()
    products["Product_ID"] = products["Product_ID"].astype(str)
    matches = [
        product_id
        for product_id in sorted(products["Product_ID"], key=len, reverse=True)
        if product_id.casefold() in prompt
    ]
    product_id = matches[0] if matches else None
    product = (
        products.loc[products["Product_ID"].eq(product_id)].iloc[0]
        if product_id is not None
        else None
    )

    if any(term in prompt for term in ("supplier", "vendor", "warehouse", "allocation")):
        if "warehouse" in prompt or "allocation" in prompt:
            return "Warehouse-level allocation is unavailable: the current data has no warehouse/location field."
        suppliers = products.get("Supplier_ID", pd.Series(dtype=str)).fillna("").astype(str).str.strip()
        if not suppliers.ne("").any():
            return "Supplier performance cannot be calculated: no Supplier_ID values are recorded."
        return "Supplier IDs exist, but performance history and supplier-level outcomes are not available."

    if any(term in prompt for term in ("valuation", "working capital", "inventory value", "carrying cost")):
        if product is not None:
            value = float(product["Inventory_Position_Value"])
            return (
                f"{product_id} inventory-position value is ${value:,.2f}, calculated from "
                f"on-hand plus on-order units at unit cost. This is a valuation, not a purchase approval."
            )
        value = float(products["Inventory_Position_Value"].sum())
        return f"Total inventory-position value is ${value:,.2f}, using saved unit costs and stock position."

    if any(term in prompt for term in ("forecast", "predict", "demand next")):
        if forecast is None or forecast.empty:
            return "No generated forecast is available. Train or load a compatible model first."
        view = forecast
        if product_id is not None:
            view = view.loc[view["Product_ID"].astype(str).eq(product_id)]
        if view.empty:
            return f"No generated forecast is available for {product_id or 'the requested products'}."
        if product_id is None:
            totals = view.groupby("Product_ID")["Forecast_Demand"].sum().nlargest(5)
            rendered = ", ".join(f"{key}: {value:.1f} units" for key, value in totals.items())
            return f"Forecast totals over the generated horizon for the five highest products: {rendered}."
        total = float(view["Forecast_Demand"].sum())
        mean = float(view["Forecast_Demand"].mean())
        return (
            f"{product_id} forecast is {total:.1f} units over {len(view)} days "
            f"(mean {mean:.2f} units/day). It is a model estimate, not a guarantee."
        )

    if any(term in prompt for term in ("reorder", "replenish", "purchase quantity", "order quantity")):
        view = products
        if product is not None:
            view = products.loc[products["Product_ID"].eq(product_id)]
        view = view.loc[view["Optimal_Reorder_Quantity"].gt(0)]
        if view.empty:
            return f"No reorder quantity is currently indicated for {product_id or 'the available products'}."
        rows = view.head(5)
        details = "; ".join(
            f"{row.Product_ID}: {row.Optimal_Reorder_Quantity:.1f} units "
            f"(position {row.Inventory_Position:.1f}, ROP {row.Reorder_Point:.1f})"
            for row in rows.itertuples(index=False)
        )
        return f"Current formula-based reorder recommendations: {details}. No order has been placed."

    if any(term in prompt for term in ("stockout", "stock-out", "risk", "probability")):
        if product is not None:
            risk = float(product["Stockout_Risk"])
            return (
                f"{product_id} estimated lead-time stockout risk is {risk:.1%}, based on the "
                "current normal-tail approximation. It is not a calibrated probability."
            )
        highest = products.nlargest(5, "Stockout_Risk")
        rendered = ", ".join(
            f"{row.Product_ID}: {row.Stockout_Risk:.1%}"
            for row in highest.itertuples(index=False)
        )
        return f"Highest estimated lead-time stockout risks: {rendered}. These are approximate."

    if any(term in prompt for term in ("sales", "revenue", "best seller", "trend")):
        if sales.empty:
            return "Sales history is unavailable, so sales trends cannot be calculated."
        data = sales.copy()
        data["Revenue"] = data["Quantity_Sold"] * data["Unit_Price"]
        if product_id is not None:
            data = data.loc[data["Product_ID"].astype(str).eq(product_id)]
        if data.empty:
            return f"No sales history is available for {product_id or 'the requested product'}."
        units = float(data["Quantity_Sold"].sum())
        revenue = float(data["Revenue"].sum())
        return f"Recorded sales: {units:,.1f} units and ${revenue:,.2f} revenue in the available history."

    if any(term in prompt for term in ("stock", "available", "availability")):
        if product is not None:
            on_hand = float(product["Current_Stock"])
            on_order = float(product.get("On_Order_Quantity", 0) or 0)
            return (
                f"{product_id} has {on_hand:.1f} units on hand and {on_order:.1f} on order "
                f"(inventory position {on_hand + on_order:.1f}). On-order stock is not on-hand."
            )
        low_stock = products.loc[
            products["Status"].isin(["OUT OF STOCK", "REORDER NOW"]),
            ["Product_ID", "Current_Stock", "Status"],
        ]
        if low_stock.empty:
            return f"{len(products)} inventory products are available; none are currently out of stock or at/below ROP."
        rendered = ", ".join(
            f"{row.Product_ID} ({row.Status}, {row.Current_Stock:.1f} on hand)"
            for row in low_stock.head(10).itertuples(index=False)
        )
        return f"Products needing attention: {rendered}."

    return (
        "I can answer only from saved data: stock availability, demand forecasts, reorder quantities, "
        "stockout risk, inventory value, sales, and supplier-data availability. I cannot place or approve orders."
    )
