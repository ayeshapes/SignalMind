from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from signalmind.features import build_features

MIN_HISTORY = 200


def predict_bundle(bundle, X):
    """Return (point, lower, upper), clipped at 0 with lower <= point <= upper."""
    X = X[bundle['features']]
    point, q10, q90 = (np.clip(bundle[k].predict(X), 0, None) for k in ('point', 'q10', 'q90'))
    return point, np.minimum(q10, point), np.maximum(q90, point)


class ForecastService:
    def __init__(self, models_dir='models', horizons=(1, 3, 6, 12, 24)):
        self.bundles = {}
        for horizon in horizons:
            path = Path(models_dir) / f'lgbm_h{horizon}.joblib'
            if path.exists():
                self.bundles[horizon] = joblib.load(path)

    def forecast(self, history):
        """Forecast from the last hour of an hourly frame indexed by date_time."""
        if len(history) < MIN_HISTORY:
            raise ValueError(f'need at least {MIN_HISTORY} hours of history, got {len(history)}')
        recent = history.iloc[-MIN_HISTORY:]
        steps = recent.index.to_series().diff().iloc[1:]
        if steps.ne(pd.Timedelta(hours=1)).any() or recent['traffic_volume'].isna().any():
            raise ValueError(f'gap in the last {MIN_HISTORY} hours of history')

        origin = history.index[-1]
        rows = []
        for horizon, bundle in sorted(self.bundles.items()):
            X = build_features(history, horizon, 'rich', inference=True).loc[[origin]]
            point, lower, upper = predict_bundle(bundle, X)
            rows.append(
                {
                    'horizon_h': horizon,
                    'target_time': origin + pd.Timedelta(hours=horizon),
                    'forecast': float(point[0]),
                    'lower': float(lower[0]),
                    'upper': float(upper[0]),
                }
            )
        return rows
