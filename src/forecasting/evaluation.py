"""Forecast error metrics with well-defined zero-demand behavior."""

import numpy as np


def regression_metrics(actual, predicted) -> dict[str, float]:
    """Return MAE, RMSE, zero-safe MAPE, and WAPE."""
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    if actual_array.size == 0 or actual_array.shape != predicted_array.shape:
        raise ValueError("Actual and predicted values must be non-empty and equal in shape.")
    errors = predicted_array - actual_array
    nonzero = actual_array != 0
    mape = (
        float(np.mean(np.abs(errors[nonzero] / actual_array[nonzero])) * 100)
        if nonzero.any()
        else float("nan")
    )
    denominator = float(np.abs(actual_array).sum())
    wape = float(np.abs(errors).sum() / denominator * 100) if denominator > 0 else float("nan")
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(np.square(errors)))),
        "MAPE": mape,
        "WAPE": wape,
    }
