"""Compatibility entry point for calculating inventory recommendations."""

import pandas as pd

from src.optimization.engine import optimize_inventory


def load_data() -> pd.DataFrame:
    """Return an empty inventory frame; use uploaded or persisted data instead."""
    return pd.DataFrame(
        columns=[
            "Product_ID",
            "Category",
            "Daily_Demand_Mean",
            "Daily_Demand_Std",
            "Lead_Time_Days",
            "Current_Stock",
            "Unit_Cost",
        ]
    )


if __name__ == "__main__":
    inventory = load_data()
    print(optimize_inventory(inventory).to_string(index=False))
