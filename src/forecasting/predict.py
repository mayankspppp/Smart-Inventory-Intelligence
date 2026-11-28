"""Recursive product-level forecasts from persisted model artifacts."""

from pathlib import Path
from hashlib import sha256

import joblib
import pandas as pd

from src.forecasting.feature_engineering import FEATURE_COLUMNS, make_feature_row
from src.preprocessing.data_cleaner import daily_demand_series

VALID_HORIZONS = (7, 15, 30, 60)


def _safe_filename(product_id: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9_.-]+", "_", product_id)


def _versioned_stem(product_id: str) -> str:
    digest = sha256(product_id.encode("utf-8")).hexdigest()[:10]
    return f"{_safe_filename(product_id)}__{digest}"


def load_model(product_id: str, model_dir: str | Path = "models/saved_models") -> dict:
    """Load the newest versioned model, falling back to the legacy product file."""
    directory = Path(model_dir)
    versioned = sorted(directory.glob(f"{_versioned_stem(product_id)}__*.joblib"))
    path = versioned[-1] if versioned else directory / f"{_safe_filename(product_id)}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No saved forecast model exists for product {product_id}.")
    artifact = joblib.load(path)
    if artifact.get("Product_ID") != product_id:
        raise ValueError(f"Saved model at {path} does not match product {product_id}.")
    if artifact.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError(
            f"Saved model for product {product_id} uses an outdated feature schema; retrain it."
        )
    return artifact


def recursive_predict(model, history: pd.Series, horizon: int) -> pd.Series:
    """Forecast sequentially, updating lag/rolling inputs with each prior prediction."""
    if horizon < 1:
        raise ValueError("Forecast horizon must be positive.")
    if history.empty:
        raise ValueError("At least one historical observation is required.")
    history = history.astype(float).sort_index().copy()
    dates = pd.date_range(history.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D")
    values = []
    for date in dates:
        row = make_feature_row(history, pd.Timestamp(date))
        features = pd.DataFrame([row], columns=FEATURE_COLUMNS)
        prediction = max(0.0, float(model.predict(features)[0]))
        values.append(prediction)
        history.loc[date] = prediction
    return pd.Series(values, index=dates, name="Forecast_Demand")


def forecast_product(
    sales: pd.DataFrame, product_id: str, artifact: dict, horizon: int
) -> pd.DataFrame:
    """Predict daily demand recursively for a product and chosen horizon."""
    if horizon not in VALID_HORIZONS:
        raise ValueError(f"Horizon must be one of {VALID_HORIZONS}.")
    history = daily_demand_series(sales, product_id)
    if history.empty:
        raise ValueError(f"No historical sales are available for product {product_id}.")
    if artifact.get("model_type") == "native_time_series":
        values = artifact["model"].forecast(horizon)
        if len(values) != horizon:
            raise ValueError(
                f"Native model returned {len(values)} forecasts; expected {horizon}."
            )
        dates = pd.date_range(
            history.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D"
        )
        forecast = pd.Series(values, index=dates, name="Forecast_Demand").clip(lower=0)
    else:
        forecast = recursive_predict(artifact["model"], history, horizon)
    interval_radius = artifact.get("interval_radius_90")
    if interval_radius is None:
        lower = pd.Series(float("nan"), index=forecast.index)
        upper = pd.Series(float("nan"), index=forecast.index)
    else:
        lower = (forecast - float(interval_radius)).clip(lower=0)
        upper = forecast + float(interval_radius)
    return pd.DataFrame(
        {
            "Date": forecast.index,
            "Product_ID": product_id,
            "Forecast_Demand": forecast.to_numpy(),
            "Forecast_Lower_90": lower.to_numpy(),
            "Forecast_Upper_90": upper.to_numpy(),
        }
    )


def forecast_all_products(
    sales: pd.DataFrame, artifacts: dict[str, dict], horizon: int
) -> pd.DataFrame:
    forecasts = [
        forecast_product(sales, product_id, artifact, horizon)
        for product_id, artifact in artifacts.items()
    ]
    return (
        pd.concat(forecasts, ignore_index=True)
        if forecasts
        else pd.DataFrame(
            columns=[
                "Date",
                "Product_ID",
                "Forecast_Demand",
                "Forecast_Lower_90",
                "Forecast_Upper_90",
            ]
        )
    )
