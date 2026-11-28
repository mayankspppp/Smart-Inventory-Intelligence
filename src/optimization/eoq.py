"""Economic order quantity calculation."""

import math


def economic_order_quantity(
    annual_demand: float, order_cost: float, annual_holding_cost_per_unit: float
) -> float:
    """Return sqrt(2DS/H); zero when demand is zero."""
    if min(annual_demand, order_cost, annual_holding_cost_per_unit) < 0:
        raise ValueError("EOQ inputs cannot be negative.")
    if annual_demand == 0 or annual_holding_cost_per_unit == 0:
        return 0.0
    return math.sqrt(2 * annual_demand * order_cost / annual_holding_cost_per_unit)
