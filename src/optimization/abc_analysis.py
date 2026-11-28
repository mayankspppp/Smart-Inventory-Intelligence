"""ABC classification by descending annual consumption value."""

import pandas as pd


def classify_abc(
    frame: pd.DataFrame,
    value_column: str = "Annual_Value",
    thresholds: tuple[float, float] = (0.70, 0.90),
) -> pd.DataFrame:
    """Classify products as A/B/C by cumulative share; safely handles zero values."""
    if not 0 < thresholds[0] < thresholds[1] <= 1:
        raise ValueError("ABC thresholds must be increasing fractions in (0, 1].")
    if value_column not in frame.columns:
        raise ValueError(f"Missing ABC value column: {value_column}.")
    result = frame.copy()
    result[value_column] = pd.to_numeric(result[value_column], errors="coerce").fillna(0).clip(
        lower=0
    )
    total = float(result[value_column].sum())
    result = result.sort_values(value_column, ascending=False).reset_index(drop=True)
    result["Cumulative_Value_Share"] = result[value_column].cumsum() / total if total > 0 else 0.0
    if total == 0:
        result["ABC_Category"] = "C (Low Value)"
        return result
    share_before = result["Cumulative_Value_Share"] - result[value_column] / total
    result["ABC_Category"] = "C (Low Value)"
    result.loc[share_before < thresholds[1], "ABC_Category"] = "B (Medium Value)"
    result.loc[share_before < thresholds[0], "ABC_Category"] = "A (High Value)"
    return result
