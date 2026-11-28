"""Explainable, data-backed inventory actions and confidence evidence."""

import pandas as pd


def build_inventory_recommendations(
    optimized: pd.DataFrame,
    sales: pd.DataFrame,
    holding_cost_rate: float = 0.25,
    excess_coverage_days: int = 120,
) -> pd.DataFrame:
    """Explain reorder actions and quantify evidence without implying certainty."""
    if not 0 <= holding_cost_rate:
        raise ValueError("holding_cost_rate cannot be negative.")
    if excess_coverage_days <= 0:
        raise ValueError("excess_coverage_days must be positive.")
    if optimized.empty:
        return pd.DataFrame(
            columns=[
                "Product_ID",
                "Recommendation",
                "Purchase_Timing",
                "Recommended_Quantity",
                "Estimated_Purchase_Cost",
                "Confidence",
                "Confidence_Basis",
                "Supplier_Selection",
                "Reason",
            ]
        )

    demand_coverage: dict[str, tuple[int, int]] = {}
    if not sales.empty:
        sales_dates = sales[["Product_ID", "Date"]].copy()
        sales_dates["Date"] = pd.to_datetime(sales_dates["Date"], errors="raise")
        for product_id, rows in sales_dates.groupby("Product_ID"):
            demand_coverage[str(product_id)] = (
                int(rows["Date"].nunique()),
                int((rows["Date"].max() - rows["Date"].min()).days + 1),
            )

    recommendations = []
    for row in optimized.itertuples(index=False):
        product_id = str(row.Product_ID)
        observed_dates, span_days = demand_coverage.get(product_id, (0, 0))
        if observed_dates >= 180 and span_days >= 180:
            confidence = "High"
        elif observed_dates >= 90 and span_days >= 90:
            confidence = "Moderate"
        elif observed_dates > 0:
            confidence = "Low"
        else:
            confidence = "Insufficient"

        quantity = max(0.0, float(row.Optimal_Reorder_Quantity))
        demand_mean = max(0.0, float(row.Daily_Demand_Mean))
        position = float(getattr(row, "Inventory_Position", row.Current_Stock))
        reorder_point = max(0.0, float(row.Reorder_Point))
        if quantity > 0:
            recommendation = "Reorder"
            timing = "Now: inventory position is at or below reorder point."
        elif demand_mean > 0 and position > reorder_point:
            days_to_rop = (position - reorder_point) / demand_mean
            recommendation = "Monitor"
            timing = (
                f"Estimated {days_to_rop:.1f} days to ROP at recent mean demand; "
                "not adjusted for review cadence."
            )
        else:
            recommendation = "No reorder indicated"
            timing = "No reliable time-to-reorder estimate from available demand."

        supplier_id = str(getattr(row, "Supplier_ID", "") or "").strip()
        supplier_selection = (
            f"Supplier {supplier_id} is recorded; no performance ranking is available."
            if supplier_id
            else "Unavailable: no Supplier_ID is recorded."
        )
        reason = (
            f"On hand {float(row.Current_Stock):.1f} + on order "
            f"{float(getattr(row, 'On_Order_Quantity', 0) or 0):.1f} = position "
            f"{position:.1f}; ROP {reorder_point:.1f}; EOQ "
            f"{float(row.EOQ):.1f}; lead time {float(row.Lead_Time_Days):.1f} days; "
            f"recent mean demand {demand_mean:.2f} units/day."
        )
        recommendations.append(
            {
                "Product_ID": product_id,
                "Recommendation": recommendation,
                "Purchase_Timing": timing,
                "Recommended_Quantity": quantity,
                "Estimated_Purchase_Cost": quantity * float(row.Unit_Cost),
                "Confidence": confidence,
                "Confidence_Basis": (
                    f"{observed_dates} distinct recorded dates across a {span_days}-day span; "
                    "evidence label only, not a calibrated probability."
                ),
                "Supplier_Selection": supplier_selection,
                "Reason": reason,
            }
        )
    return pd.DataFrame(recommendations).sort_values(
        ["Recommended_Quantity", "Estimated_Purchase_Cost"],
        ascending=[False, False],
    )
