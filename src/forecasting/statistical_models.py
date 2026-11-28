"""Optional native time-series estimators loaded only when selected."""

from importlib.util import find_spec

import numpy as np
import pandas as pd


def available_statistical_models() -> dict[str, bool]:
    """Report optional statistical models available in the active environment."""
    return {
        "SARIMA": find_spec("statsmodels") is not None,
        "Prophet": find_spec("prophet") is not None,
    }


class SarimaModel:
    """Univariate seasonal ARIMA adapter with a weekly seasonal period."""

    def __init__(self) -> None:
        self._result = None

    def fit(self, history: pd.Series) -> "SarimaModel":
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        history = history.astype(float).sort_index()
        seasonal_order = (1, 0, 1, 7) if len(history) >= 90 else (0, 0, 0, 0)
        fitted = SARIMAX(
            history.to_numpy(),
            order=(1, 1, 1),
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        self._result = fitted
        return self

    def forecast(self, horizon: int) -> np.ndarray:
        if self._result is None:
            raise RuntimeError("SARIMA must be fit before forecasting.")
        values = np.asarray(self._result.get_forecast(steps=horizon).predicted_mean, dtype=float)
        return np.maximum(values, 0.0)


class ProphetModel:
    """Prophet adapter for daily univariate demand, when Prophet is installed."""

    def __init__(self) -> None:
        self._model = None
        self._last_date: pd.Timestamp | None = None

    def fit(self, history: pd.Series) -> "ProphetModel":
        from prophet import Prophet

        history = history.astype(float).sort_index()
        frame = pd.DataFrame(
            {"ds": pd.to_datetime(history.index), "y": history.to_numpy()}
        )
        self._model = Prophet(
            weekly_seasonality=True,
            yearly_seasonality=len(history) >= 180,
            daily_seasonality=False,
        )
        self._model.fit(frame)
        self._last_date = pd.Timestamp(history.index.max())
        return self

    def forecast(self, horizon: int) -> np.ndarray:
        if self._model is None or self._last_date is None:
            raise RuntimeError("Prophet must be fit before forecasting.")
        future = pd.DataFrame(
            {"ds": pd.date_range(self._last_date + pd.Timedelta(days=1), periods=horizon)}
        )
        predictions = self._model.predict(future)["yhat"].to_numpy(dtype=float)
        return np.maximum(predictions, 0.0)


def create_statistical_model(name: str):
    """Construct an optional native estimator by display name."""
    if name == "SARIMA":
        return SarimaModel()
    if name == "Prophet":
        return ProphetModel()
    raise ValueError(f"Unknown optional statistical model: {name}")
