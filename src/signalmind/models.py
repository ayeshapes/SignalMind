from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KEYS = ['t_day_of_week', 't_hour']


class ColumnBaseline(RegressorMixin, BaseEstimator):
    """Predict the value of one feature column."""

    def __init__(self, column='vol_now'):
        self.column = column

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def predict(self, X):
        return X[self.column].to_numpy(dtype=float)


class HistoricalAverage(RegressorMixin, BaseEstimator):
    """Training mean for the target weekday and hour."""

    def fit(self, X, y):
        self.table_ = y.groupby([X[k] for k in KEYS]).mean().rename('mean')
        self.overall_ = float(y.mean())
        return self

    def predict(self, X):
        joined = X[KEYS].join(self.table_, on=KEYS)
        return joined['mean'].fillna(self.overall_).to_numpy(dtype=float)


def make_models(seed=42):
    return {
        'persistence': ColumnBaseline('vol_now'),
        'seasonal_naive_week': ColumnBaseline('same_hour_prev_week'),
        'historical_average': HistoricalAverage(),
        'ridge': make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        'random_forest': RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=seed
        ),
        # early_stopping off: scikit-learn would hold out a random, not a later, sample
        'hist_gradient_boosting': HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=500, early_stopping=False, random_state=seed
        ),
        'lightgbm': LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            num_leaves=63,
            subsample=0.9,
            subsample_freq=1,
            colsample_bytree=0.9,
            random_state=seed,
            verbose=-1,
        ),
    }
