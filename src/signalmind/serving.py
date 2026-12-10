from pathlib import Path

import joblib
import pandas as pd

MIN_HISTORY = 200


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

        from signalmind.features import build_features

        origin = history.index[-1]
        rows = []
        for horizon, bundle in sorted(self.bundles.items()):
            x = build_features(history, horizon).loc[[origin], bundle['features']]
            values = {
                name: max(0.0, float(bundle[key].predict(x)[0]))
                for name, key in (('forecast', 'model'), ('lower', 'lower'), ('upper', 'upper'))
            }
            target = origin + pd.Timedelta(hours=horizon)
            rows.append({'horizon_h': horizon, 'target_time': target, **values})
        return rows
