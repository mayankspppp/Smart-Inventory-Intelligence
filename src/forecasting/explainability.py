"""Model drivers and optional SHAP explanations for product forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.forecasting.feature_engineering import FEATURE_COLUMNS, make_feature_row
from src.preprocessing.data_cleaner import daily_demand_series

FEATURE_LABELS = {
    "day_of_week": "Day of week",
    "month": "Calendar month",
    "quarter": "Calendar quarter",
    "is_weekend": "Weekend indicator",
    "trend_index": "Elapsed days in history",
    "lag_1": "Demand yesterday",
    "lag_7": "Demand 7 days ago",
    "lag_14": "Demand 14 days ago",
    "lag_28": "Demand 28 days ago",
    "rolling_mean_7": "Average demand, last 7 days",
    "rolling_mean_14": "Average demand, last 14 days",
    "rolling_mean_30": "Average demand, last 30 days",
    "rolling_std_7": "Demand variability, last 7 days",
    "week_sin": "Weekly seasonal cycle",
    "week_cos": "Weekly seasonal cycle",
    "year_sin": "Annual seasonal cycle",
    "year_cos": "Annual seasonal cycle",
}


class ShapUnavailableError(RuntimeError):
    """Raised when an optional SHAP visualization is requested but not installed."""


def feature_importance(
    model: object,
    feature_columns: list[str] | None = None,
    background: pd.DataFrame | None = None,
    target: pd.Series | None = None,
) -> pd.DataFrame:
    """Return normalized model importance, or permutation importance if needed."""
    columns = feature_columns or FEATURE_COLUMNS
    if hasattr(model, "models") and getattr(model, "models"):
        component_importances = [
            feature_importance(component, columns, background, target)
            for component in model.models
        ]
        combined = pd.concat(component_importances).groupby("Feature")["Importance"].mean()
        values = combined.reindex(columns, fill_value=0.0).to_numpy()
    elif type(model).__name__ == "MovingAverageBaseline":
        values = np.asarray([float(name == "rolling_mean_7") for name in columns])
    elif type(model).__name__ == "SeasonalNaiveBaseline":
        values = np.asarray([float(name == "lag_7") for name in columns])
    elif hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype=float))
        if values.ndim > 1:
            values = values.mean(axis=0)
    elif background is not None and target is not None:
        result = permutation_importance(
            model,
            background[columns],
            target,
            scoring="neg_mean_absolute_error",
            n_repeats=5,
            random_state=42,
            n_jobs=1,
        )
        values = np.maximum(result.importances_mean, 0)
    else:
        values = np.zeros(len(columns), dtype=float)
    if values.size != len(columns):
        raise ValueError("Model importance does not match the forecast feature schema.")
    total = float(values.sum())
    normalized = values / total if total > 0 else np.zeros(len(columns), dtype=float)
    return (
        pd.DataFrame(
            {
                "Feature": columns,
                "Business_Factor": [FEATURE_LABELS.get(name, name) for name in columns],
                "Importance": normalized,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


def product_forecast_context(
    sales: pd.DataFrame, product_id: str
) -> tuple[pd.DataFrame, dict[str, float | str]]:
    """Describe observed demand signals used for the next product prediction."""
    history = daily_demand_series(sales, product_id)
    if history.empty:
        raise ValueError(f"No historical demand exists for product {product_id}.")
    next_date = pd.Timestamp(history.index.max()) + pd.Timedelta(days=1)
    row = make_feature_row(history, next_date)
    weekdays = history.groupby(history.index.day_of_week).mean()
    weekday_mean = float(weekdays.get(next_date.day_of_week, 0.0))
    context: dict[str, float | str] = {
        "Forecast_Date": next_date.date().isoformat(),
        "Weekday": next_date.day_name(),
        "Most_Recent_Demand": float(history.iloc[-1]),
        "Mean_Demand_7_Days": float(history.tail(7).mean()),
        "Mean_Demand_30_Days": float(history.tail(30).mean()),
        "Historical_Mean_For_Weekday": weekday_mean,
        "Historical_Days": float(len(history)),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS), context


def shap_summary_figure(
    model: object, background: pd.DataFrame, sample_size: int = 20
):
    """Build an optional SHAP beeswarm figure from real historical feature rows."""
    try:
        import shap
    except ImportError as exc:
        raise ShapUnavailableError(
            "SHAP is optional. Install it from requirements-advanced.txt to enable this view."
        ) from exc
    import matplotlib.pyplot as plt

    sample = background[FEATURE_COLUMNS].tail(sample_size)
    reference = background[FEATURE_COLUMNS].tail(min(40, len(background)))
    if hasattr(model, "models"):
        explainer = shap.Explainer(model.predict, reference, algorithm="permutation")
    else:
        explainer = shap.Explainer(model, reference)
    explanations = explainer(sample)
    shap.summary_plot(explanations, sample, show=False)
    return plt.gcf()
