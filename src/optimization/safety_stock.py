"""Safety stock calculation for demand and lead-time variability."""

import math
from statistics import NormalDist


def safety_stock(
    mean_daily_demand: float,
    demand_std: float,
    lead_time_days: float,
    lead_time_std_days: float = 0.0,
    service_level: float = 0.95,
) -> float:
    """Calculate safety stock using independent demand and lead-time variance."""
    if not 0 < service_level < 1:
        raise ValueError("service_level must be strictly between 0 and 1.")
    if min(mean_daily_demand, demand_std, lead_time_days, lead_time_std_days) < 0:
        raise ValueError("Demand and lead-time inputs cannot be negative.")
    z_score = NormalDist().inv_cdf(service_level)
    variance = lead_time_days * demand_std**2 + mean_daily_demand**2 * lead_time_std_days**2
    return max(0.0, z_score * math.sqrt(variance))
