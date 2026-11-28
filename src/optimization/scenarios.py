"""Deterministic, non-persisting inventory policy scenario simulation."""

from dataclasses import dataclass
import math

import pandas as pd

from src.optimization.engine import optimize_inventory


@dataclass(frozen=True)
class ScenarioAssumptions:
    """Assumptions applied to a what-if run, never to stored source data."""

    demand_growth_pct: float = 0.0
    lead_time_change_days: float = 0.0
    unit_cost_change_pct: float = 0.0
    holding_cost_rate: float = 0.25
    order_cost: float = 50.0
    purchase_budget: float | None = None
    service_level: float = 0.95

    def validate(self) -> None:
        numeric_values = (
            self.demand_growth_pct,
            self.lead_time_change_days,
            self.unit_cost_change_pct,
            self.holding_cost_rate,
            self.order_cost,
            self.service_level,
        )
        if not all(math.isfinite(value) for value in numeric_values):
            raise ValueError("Scenario values must be finite numbers.")
        if self.demand_growth_pct < -100:
            raise ValueError("Demand growth cannot be below -100%.")
        if self.unit_cost_change_pct < -100:
            raise ValueError("Unit cost change cannot be below -100%.")
        if self.holding_cost_rate < 0 or self.order_cost < 0:
            raise ValueError("Holding cost and order cost cannot be negative.")
        if self.purchase_budget is not None and self.purchase_budget < 0:
            raise ValueError("Purchase budget cannot be negative.")
        if self.purchase_budget is not None and not math.isfinite(self.purchase_budget):
            raise ValueError("Purchase budget must be finite.")
        if not 0 < self.service_level < 1:
            raise ValueError("Service level must be between 0 and 1.")


def _allocate_budget(frame: pd.DataFrame, budget: float | None) -> pd.Series:
    proposed = frame["Optimal_Reorder_Quantity"].clip(lower=0).astype(float)
    if budget is None:
        return proposed
    remaining = float(budget)
    allocation = pd.Series(0.0, index=frame.index)
    priority = frame.sort_values(
        ["Stockout_Risk", "Annual_Value"], ascending=[False, False]
    )
    for index, row in priority.iterrows():
        quantity = float(row["Optimal_Reorder_Quantity"])
        unit_cost = float(row["Unit_Cost"])
        if quantity <= 0:
            continue
        if unit_cost <= 0:
            allocation.loc[index] = quantity
            continue
        affordable = min(quantity, math.nextafter(remaining / unit_cost, 0.0))
        allocation.loc[index] = max(0.0, affordable)
        remaining = max(0.0, remaining - allocation.loc[index] * unit_cost)
        if remaining <= 1e-9:
            break
    return allocation


def _summary_row(
    name: str,
    frame: pd.DataFrame,
    order_cost: float,
    purchase_budget: float | None,
) -> dict[str, float | str | bool]:
    active = frame.loc[frame["Daily_Demand_Mean"] > 0, "Stockout_Risk"]
    on_hand_value = float((frame["Current_Stock"] * frame["Unit_Cost"]).sum())
    position_value = float(frame["Inventory_Position_Value"].sum())
    purchase_value = float(
        (frame["Simulated_Reorder_Quantity"] * frame["Unit_Cost"]).sum()
    )
    return {
        "Scenario": name,
        "Mean_Stockout_Risk": float(active.mean()) if not active.empty else float("nan"),
        "Estimated_Service_Level": (
            1.0 - float(active.mean()) if not active.empty else float("nan")
        ),
        "Inventory_Position_Value": position_value,
        "Estimated_Annual_Carrying_Cost": position_value
        * frame.attrs.get("holding_cost_rate", 0.25),
        "Reorder_Quantity": float(frame["Simulated_Reorder_Quantity"].sum()),
        "Purchase_Cost": purchase_value,
        "Working_Capital_Requirement": position_value + purchase_value,
        "Purchase_Budget": (
            float(purchase_budget) if purchase_budget is not None else float("nan")
        ),
        "Budget_Exceeded": bool(
            purchase_budget is not None and purchase_value > purchase_budget + 1e-8
        ),
        "Order_Cost_Assumption": float(order_cost),
        "On_Hand_Value": on_hand_value,
    }


def simulate_inventory_scenario(
    inventory: pd.DataFrame,
    sales: pd.DataFrame,
    assumptions: ScenarioAssumptions,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare current policy to a budget-constrained, non-persisted scenario."""
    assumptions.validate()
    if inventory.empty:
        raise ValueError("Inventory data is required for scenario simulation.")
    if sales.empty:
        raise ValueError("Sales history is required for demand-based scenario simulation.")

    base = optimize_inventory(inventory.copy(), sales.copy())
    base["Simulated_Reorder_Quantity"] = base["Optimal_Reorder_Quantity"]
    base.attrs["holding_cost_rate"] = 0.25

    scenario_inventory = inventory.copy()
    scenario_inventory["Lead_Time_Days"] = (
        pd.to_numeric(scenario_inventory["Lead_Time_Days"], errors="raise")
        + assumptions.lead_time_change_days
    ).clip(lower=0)
    scenario_inventory["Unit_Cost"] = (
        pd.to_numeric(scenario_inventory["Unit_Cost"], errors="raise")
        * (1 + assumptions.unit_cost_change_pct / 100)
    )
    scenario_sales = sales.copy()
    scenario_sales["Quantity_Sold"] = (
        pd.to_numeric(scenario_sales["Quantity_Sold"], errors="raise")
        * (1 + assumptions.demand_growth_pct / 100)
    )
    simulated = optimize_inventory(
        scenario_inventory,
        scenario_sales,
        service_level=assumptions.service_level,
        order_cost=assumptions.order_cost,
        holding_cost_rate=assumptions.holding_cost_rate,
    )
    simulated["Simulated_Reorder_Quantity"] = _allocate_budget(
        simulated, assumptions.purchase_budget
    )
    simulated["Unfunded_Reorder_Quantity"] = (
        simulated["Optimal_Reorder_Quantity"] - simulated["Simulated_Reorder_Quantity"]
    ).clip(lower=0)
    simulated.attrs["holding_cost_rate"] = assumptions.holding_cost_rate
    base["Unfunded_Reorder_Quantity"] = 0.0

    summary = pd.DataFrame(
        [
            _summary_row("Baseline", base, 50.0, None),
            _summary_row(
                "Scenario",
                simulated,
                assumptions.order_cost,
                assumptions.purchase_budget,
            ),
        ]
    )
    summary["Assumptions"] = [
        "Current stored demand, inventory, lead times, and default 95% / $50 / 25% policy.",
        (
            f"Demand {assumptions.demand_growth_pct:+.1f}%; lead time "
            f"{assumptions.lead_time_change_days:+.1f} days; unit cost "
            f"{assumptions.unit_cost_change_pct:+.1f}%; service level "
            f"{assumptions.service_level:.0%}; order cost ${assumptions.order_cost:.2f}; "
            f"holding rate {assumptions.holding_cost_rate:.0%}; budget "
            f"{'unlimited' if assumptions.purchase_budget is None else f'${assumptions.purchase_budget:,.2f}'}."
        ),
    ]
    details = simulated[
        [
            "Product_ID",
            "Daily_Demand_Mean",
            "Lead_Time_Days",
            "Current_Stock",
            "Inventory_Position",
            "Stockout_Risk",
            "Reorder_Point",
            "EOQ",
            "Optimal_Reorder_Quantity",
            "Simulated_Reorder_Quantity",
            "Unfunded_Reorder_Quantity",
            "Unit_Cost",
        ]
    ].copy()
    details["Simulated_Purchase_Cost"] = (
        details["Simulated_Reorder_Quantity"] * details["Unit_Cost"]
    )
    return summary, details
