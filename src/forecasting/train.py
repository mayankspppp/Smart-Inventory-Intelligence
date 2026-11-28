"""Chronological model comparison, cross-validation, and model persistence."""

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

from src.forecasting.evaluation import regression_metrics
from src.forecasting.feature_engineering import FEATURE_COLUMNS, make_supervised_frame
from src.forecasting.predict import VALID_HORIZONS, recursive_predict
from src.forecasting.statistical_models import (
    available_statistical_models,
    create_statistical_model,
)
from src.preprocessing.data_cleaner import daily_demand_series


class MovingAverageBaseline:
    """A transparent seven-day moving-average predictor."""

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "MovingAverageBaseline":
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return features["rolling_mean_7"].to_numpy(dtype=float)


class SeasonalNaiveBaseline:
    """Repeat the demand observed on the same weekday one week earlier."""

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "SeasonalNaiveBaseline":
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return features["lag_7"].to_numpy(dtype=float)


class MeanEnsemble:
    """A fixed, equal-weight ensemble that avoids validation-fitted weights."""

    def __init__(self, models: list[object]) -> None:
        self.prototypes = models
        self.models: list[object] = []

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "MeanEnsemble":
        self.models = [deepcopy(model) for model in self.prototypes]
        for model in self.models:
            model.fit(features, target)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if not self.models:
            raise RuntimeError("The ensemble must be fit before prediction.")
        predictions = [model.predict(features) for model in self.models]
        return np.mean(np.vstack(predictions), axis=0)


def _new_models() -> dict[str, object]:
    models: dict[str, object] = {
        "Moving Average": MovingAverageBaseline(),
        "Seasonal Naive": SeasonalNaiveBaseline(),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    try:
        from xgboost import XGBRegressor
    except ImportError:
        pass
    else:
        models["XGBoost"] = XGBRegressor(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )
    try:
        from lightgbm import LGBMRegressor
    except ImportError:
        pass
    else:
        models["LightGBM"] = LGBMRegressor(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
    models["Ensemble"] = MeanEnsemble(list(models.values()))
    return models


def _slug(product_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", product_id)


def _versioned_path(model_dir: Path, product_id: str, trained_at: datetime) -> Path:
    digest = sha256(product_id.encode("utf-8")).hexdigest()[:10]
    timestamp = trained_at.strftime("%Y%m%dT%H%M%S%fZ")
    stem = f"{_slug(product_id)}__{digest}__{timestamp}"
    return model_dir / f"{stem}.joblib"


def train_forecasting_models(
    sales: pd.DataFrame,
    model_dir: str | Path = "models/saved_models",
    minimum_examples: int = 45,
    evaluation_horizon: int = 30,
    optional_models: tuple[str, ...] = (),
) -> tuple[dict[str, dict], pd.DataFrame]:
    """Select models using recursive chronological CV, then refit and persist them."""
    if evaluation_horizon not in VALID_HORIZONS:
        raise ValueError(f"evaluation_horizon must be one of {VALID_HORIZONS}.")
    available = available_statistical_models()
    unavailable = [name for name in optional_models if not available.get(name, False)]
    if unavailable:
        raise ValueError(
            "Optional statistical model(s) are unavailable: "
            + ", ".join(unavailable)
            + ". Install the optional requirements first."
        )
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    fitted: dict[str, dict] = {}
    metric_rows: list[dict] = []
    for product_id in sorted(sales["Product_ID"].astype(str).unique()):
        demand = daily_demand_series(sales, product_id)
        supervised = make_supervised_frame(demand).dropna(subset=FEATURE_COLUMNS + ["Target"])
        if len(supervised) < minimum_examples:
            continue
        x = supervised[FEATURE_COLUMNS]
        y = supervised["Target"]
        split_at = max(1, int(len(supervised) * 0.8))
        if split_at >= len(supervised):
            continue
        x_train = x.iloc[:split_at]
        y_train, y_test = y.iloc[:split_at], y.iloc[split_at:]
        holdout_size = min(evaluation_horizon, len(y_test))
        holdout_actual = y_test.iloc[:holdout_size]
        holdout_start = pd.Timestamp(supervised.iloc[split_at]["Date"])
        training_end = pd.Timestamp(supervised.iloc[split_at - 1]["Date"])
        holdout_history = demand.loc[:training_end]
        splitter = TimeSeriesSplit(n_splits=3) if len(x_train) >= 16 else None
        candidate_models = _new_models()
        cv_scores = {name: [] for name in candidate_models}
        cv_residuals = {name: [] for name in candidate_models}
        if splitter:
            for train_indices, validation_indices in splitter.split(x_train):
                validation_size = min(evaluation_horizon, len(validation_indices))
                fold_end = pd.Timestamp(supervised.iloc[train_indices[-1]]["Date"])
                fold_history = demand.loc[:fold_end]
                actual = y_train.iloc[validation_indices[:validation_size]].to_numpy()
                for name, prototype in candidate_models.items():
                    model = deepcopy(prototype)
                    model.fit(x_train.iloc[train_indices], y_train.iloc[train_indices])
                    predicted = recursive_predict(
                        model, fold_history, validation_size
                    ).to_numpy()
                    cv_scores[name].append(
                        regression_metrics(actual, predicted)["MAE"]
                    )
                    cv_residuals[name].extend((actual - predicted).tolist())

        candidates: list[tuple[float, str, object, dict[str, float]]] = []
        product_rows: list[dict] = []
        for name, prototype in candidate_models.items():
            model = deepcopy(prototype)
            model.fit(x_train, y_train)
            holdout_predictions = recursive_predict(
                model, holdout_history, holdout_size
            ).to_numpy()
            holdout = regression_metrics(holdout_actual, holdout_predictions)
            selection_score = (
                float(np.mean(cv_scores[name])) if cv_scores[name] else holdout["MAE"]
            )
            product_rows.append(
                {
                    "Product_ID": product_id,
                    "Model": name,
                    **holdout,
                    "CV_MAE": selection_score,
                    "CV_Folds": len(cv_scores[name]),
                    "Training_Rows": len(x_train),
                    "Test_Rows": holdout_size,
                    "Holdout_Period_Start": holdout_start.date().isoformat(),
                    "Holdout_Period_End": (
                        holdout_start + pd.Timedelta(days=holdout_size - 1)
                    ).date().isoformat(),
                    "Evaluation_Horizon_Days": holdout_size,
                    "Evaluation_Type": "Recursive",
                    "Selected": False,
                }
            )
            candidates.append((selection_score, name, model, holdout))
        for name in optional_models:
            optional_scores: list[float] = []
            optional_residuals: list[float] = []
            if splitter:
                for train_indices, validation_indices in splitter.split(x_train):
                    validation_size = min(evaluation_horizon, len(validation_indices))
                    fold_end = pd.Timestamp(supervised.iloc[train_indices[-1]]["Date"])
                    fold_history = demand.loc[:fold_end]
                    model = create_statistical_model(name).fit(fold_history)
                    predicted = model.forecast(validation_size)
                    actual = y_train.iloc[
                        validation_indices[:validation_size]
                    ].to_numpy()
                    optional_scores.append(
                        regression_metrics(actual, predicted)["MAE"]
                    )
                    optional_residuals.extend((actual - predicted).tolist())
            model = create_statistical_model(name).fit(holdout_history)
            holdout_predictions = model.forecast(holdout_size)
            holdout = regression_metrics(holdout_actual, holdout_predictions)
            selection_score = (
                float(np.mean(optional_scores)) if optional_scores else holdout["MAE"]
            )
            product_rows.append(
                {
                    "Product_ID": product_id,
                    "Model": name,
                    **holdout,
                    "CV_MAE": selection_score,
                    "CV_Folds": len(optional_scores),
                    "Training_Rows": len(x_train),
                    "Test_Rows": holdout_size,
                    "Holdout_Period_Start": holdout_start.date().isoformat(),
                    "Holdout_Period_End": (
                        holdout_start + pd.Timedelta(days=holdout_size - 1)
                    ).date().isoformat(),
                    "Evaluation_Horizon_Days": holdout_size,
                    "Evaluation_Type": "Native multi-step time-series",
                    "Selected": False,
                }
            )
            cv_residuals[name] = optional_residuals
            candidates.append((selection_score, name, model, holdout))
        if not candidates:
            continue
        _, selected_name, selected_model, holdout_metrics = min(
            candidates, key=lambda candidate: candidate[0]
        )
        for row in product_rows:
            row["Selected"] = row["Model"] == selected_name
        metric_rows.extend(product_rows)
        if selected_name in optional_models:
            selected_model.fit(demand)
            model_type = "native_time_series"
        else:
            selected_model.fit(x, y)
            model_type = "feature_regressor"
        selected_residuals = np.asarray(cv_residuals[selected_name], dtype=float)
        interval_radius = (
            float(np.quantile(np.abs(selected_residuals), 0.90, method="higher"))
            if selected_residuals.size
            else None
        )
        trained_at = datetime.now(timezone.utc)
        model_path = _versioned_path(model_dir, product_id, trained_at)
        artifact = {
            "Product_ID": product_id,
            "model_name": selected_name,
            "model_type": model_type,
            "model": selected_model,
            "feature_columns": FEATURE_COLUMNS,
            "metrics": holdout_metrics,
            "candidate_metrics": product_rows,
            "selection_metric": "mean recursive chronological CV MAE (recursive holdout fallback)",
            "interval_method": (
                "90% empirical absolute recursive out-of-fold residual"
                if interval_radius is not None
                else None
            ),
            "interval_radius_90": interval_radius,
            "cv_mae": min(candidates, key=lambda candidate: candidate[0])[0],
            "evaluation_horizon_days": evaluation_horizon,
            "training_start": pd.Timestamp(demand.index.min()).date().isoformat(),
            "training_end": pd.Timestamp(demand.index.max()).date().isoformat(),
            "holdout_start": holdout_start.date().isoformat(),
            "holdout_end": (
                holdout_start + pd.Timedelta(days=holdout_size - 1)
            ).date().isoformat(),
            "trained_at": trained_at.isoformat(),
            "training_rows": len(x),
            "model_path": str(model_path),
        }
        joblib.dump(artifact, model_path)
        fitted[product_id] = artifact
    return fitted, pd.DataFrame(metric_rows)
