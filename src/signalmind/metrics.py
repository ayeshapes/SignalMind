import numpy as np


def evaluate(y_true, y_pred):
    """Return mae, rmse, r2 and wape (a fraction, not a percentage)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_true - y_pred
    total = np.sum((y_true - y_true.mean()) ** 2)
    volume = np.sum(np.abs(y_true))
    return {
        'mae': float(np.mean(np.abs(error))),
        'rmse': float(np.sqrt(np.mean(error**2))),
        'r2': float(1 - np.sum(error**2) / total) if total else float('nan'),
        'wape': float(np.sum(np.abs(error)) / volume) if volume else float('nan'),
    }
