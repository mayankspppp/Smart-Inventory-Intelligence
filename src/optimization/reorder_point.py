"""Reorder-point calculation."""

from src.optimization.safety_stock import safety_stock


def reorder_point(
    mean_daily_demand: float,
    demand_std: float,
    lead_time_days: float,
    lead_time_std_days: float = 0.0,
    service_level: float = 0.95,
) -> float:
    """Return expected lead-time demand plus service-level safety stock."""
    buffer = safety_stock(
        mean_daily_demand,
        demand_std,
        lead_time_days,
        lead_time_std_days,
        service_level,
    )
    return mean_daily_demand * lead_time_days + buffer
