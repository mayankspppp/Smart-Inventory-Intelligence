import numpy as np
import pandas as pd
import pytest

from src.forecasting.evaluation import regression_metrics
from src.forecasting.feature_engineering import make_feature_row, make_supervised_frame
from src.forecasting.predict import forecast_product, load_model, recursive_predict
from src.forecasting.train import train_forecasting_models


def test_metrics_handle_zero_actual_values_without_infinite_mape():
    result = regression_metrics([0, 2, 4], [1, 3, 5])
    assert result["MAE"] == pytest.approx(1.0)
    assert result["MAPE"] == pytest.approx(37.5)
    assert result["WAPE"] == pytest.approx(50.0)
    assert np.isnan(regression_metrics([0, 0], [1, 2])["MAPE"])


def test_features_use_only_observations_before_target_date():
    history = pd.Series(range(1, 36), index=pd.date_range("2025-01-01", periods=35), dtype=float)
    features = make_feature_row(history, pd.Timestamp("2025-02-05"))
    assert features["lag_1"] == 35.0
    assert features["lag_28"] == 8.0
    assert features["trend_index"] == 35.0
    frame = make_supervised_frame(history)
    assert frame.iloc[-1]["Target"] == 35.0
    assert frame.iloc[-1]["lag_1"] == 34.0


def test_forecast_rejects_unsupported_horizon():
    sales = pd.DataFrame(
        {"Date": pd.to_datetime(["2025-01-01"]), "Product_ID": ["A"], "Quantity_Sold": [1]}
    )
    with pytest.raises(ValueError, match="Horizon"):
        forecast_product(sales, "A", {"model": object()}, 10)


def test_recursive_prediction_uses_each_prior_prediction():
    class IncrementFromLag:
        def predict(self, features):
            return features["lag_1"].to_numpy() + 1

    history = pd.Series(
        [1.0, 2.0], index=pd.date_range("2025-01-01", periods=2)
    )
    forecast = recursive_predict(IncrementFromLag(), history, 3)
    assert forecast.tolist() == [3.0, 4.0, 5.0]


def test_native_statistical_model_forecast_uses_its_multi_step_adapter():
    class NativeModel:
        def forecast(self, horizon):
            return np.arange(horizon, dtype=float)

    sales = pd.DataFrame(
        {
            "Date": pd.date_range("2025-01-01", periods=35),
            "Product_ID": "A",
            "Quantity_Sold": 2.0,
            "Unit_Price": 5.0,
        }
    )
    result = forecast_product(
        sales,
        "A",
        {"model": NativeModel(), "model_type": "native_time_series"},
        7,
    )
    assert result["Forecast_Demand"].tolist() == list(map(float, range(7)))


def test_training_selects_saves_and_reloads_product_model(tmp_path):
    dates = pd.date_range("2025-01-01", periods=100)
    sales = pd.DataFrame(
        {
            "Date": dates,
            "Product_ID": "A",
            "Quantity_Sold": 10 + np.arange(100) % 4,
            "Unit_Price": 5.0,
            "Category": "Tools",
        }
    )
    legacy_model = tmp_path / "A.joblib"
    legacy_model.write_bytes(b"preserve pre-existing artifact")
    artifacts, comparison = train_forecasting_models(
        sales, tmp_path, evaluation_horizon=7
    )
    assert set(artifacts) == {"A"}
    assert {
        "Moving Average",
        "Seasonal Naive",
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting",
        "Ensemble",
    } <= set(comparison["Model"])
    assert set(comparison["Model"]) - {
        "Moving Average",
        "Seasonal Naive",
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting",
        "Ensemble",
    } <= {"XGBoost", "LightGBM"}
    assert comparison["Evaluation_Type"].eq("Recursive").all()
    assert comparison.loc[comparison["Selected"], "CV_MAE"].is_monotonic_increasing
    assert artifacts["A"]["training_start"] == "2025-01-01"
    assert artifacts["A"]["evaluation_horizon_days"] == 7
    assert legacy_model.read_bytes() == b"preserve pre-existing artifact"
    loaded = load_model("A", tmp_path)
    forecast = forecast_product(sales, "A", loaded, 7)
    assert len(forecast) == 7
    assert forecast["Forecast_Demand"].ge(0).all()
    assert forecast["Forecast_Lower_90"].le(forecast["Forecast_Demand"]).all()
    assert forecast["Forecast_Upper_90"].ge(forecast["Forecast_Demand"]).all()
