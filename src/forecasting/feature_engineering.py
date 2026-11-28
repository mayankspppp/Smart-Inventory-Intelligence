"""Leakage-aware calendar, lag, and rolling demand features."""

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "day_of_week",
    "month",
    "quarter",
    "is_weekend",
    "trend_index",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_30",
    "rolling_std_7",
    "week_sin",
    "week_cos",
    "year_sin",
    "year_cos",
]


def make_feature_row(history: pd.Series, date: pd.Timestamp) -> dict[str, float]:
    """Create predictors using observations strictly before the target date."""
    values = history.astype(float).to_numpy()

    def lag(days: int) -> float:
        return float(values[-days]) if len(values) >= days else 0.0

    day_of_week = int(date.day_of_week)
    day_of_year = int(date.day_of_year)
    if len(history.index):
        trend_index = float((date - pd.Timestamp(history.index[0])).days)
    else:
        trend_index = 0.0
    return {
        "day_of_week": float(day_of_week),
        "month": float(date.month),
        "quarter": float(date.quarter),
        "is_weekend": float(day_of_week >= 5),
        "trend_index": trend_index,
        "lag_1": lag(1),
        "lag_7": lag(7),
        "lag_14": lag(14),
        "lag_28": lag(28),
        "rolling_mean_7": float(np.mean(values[-7:])) if len(values) else 0.0,
        "rolling_mean_14": float(np.mean(values[-14:])) if len(values) else 0.0,
        "rolling_mean_30": float(np.mean(values[-30:])) if len(values) else 0.0,
        "rolling_std_7": float(np.std(values[-7:], ddof=1)) if len(values[-7:]) > 1 else 0.0,
        "week_sin": float(np.sin(2 * np.pi * day_of_week / 7)),
        "week_cos": float(np.cos(2 * np.pi * day_of_week / 7)),
        "year_sin": float(np.sin(2 * np.pi * day_of_year / 365.25)),
        "year_cos": float(np.cos(2 * np.pi * day_of_year / 365.25)),
    }


def make_supervised_frame(demand: pd.Series) -> pd.DataFrame:
    """Create one-step-ahead examples; all rolling inputs are shifted by one day."""
    demand = demand.astype(float).sort_index()
    rows = []
    for position in range(28, len(demand)):
        target_date = pd.Timestamp(demand.index[position])
        row = make_feature_row(demand.iloc[:position], target_date)
        row["Date"] = target_date
        row["Target"] = float(demand.iloc[position])
        rows.append(row)
    return pd.DataFrame(rows, columns=["Date", *FEATURE_COLUMNS, "Target"])
