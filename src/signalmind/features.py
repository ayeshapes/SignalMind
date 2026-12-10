"""Features known at origin time t; only t_ columns describe the target time t + horizon."""

import numpy as np
import pandas as pd

BASIC_LAGS = (1, 24, 168)
RICH_LAGS = (1, 2, 3, 6, 12, 24, 48, 168)
WINDOWS = (3, 6, 24, 168)
WEATHER = ('temp_c', 'rain_1h', 'snow_1h', 'clouds_all')


def build_features(df, horizon=1, feature_set='basic', inference=False):
    """Return (X, y) indexed by origin time, or only X in inference mode.

    df must have a regular hourly index. Inference mode keeps every row.
    """
    if feature_set not in ('basic', 'rich'):
        raise ValueError(f'unknown feature_set: {feature_set}')
    volume = df['traffic_volume']
    target_time = df.index + pd.Timedelta(hours=horizon)

    cols = {'vol_now': volume}
    for lag in BASIC_LAGS if feature_set == 'basic' else RICH_LAGS:
        cols[f'lag_{lag}'] = volume.shift(lag)
    # Latest value at or before t with the same hour (and weekday) as the target.
    cols['same_hour_prev_day'] = volume.shift(-horizon % 24)
    cols['same_hour_prev_week'] = volume.shift(-horizon % 168)
    for name in WEATHER:
        cols[name] = df[name]

    cols['t_hour'] = target_time.hour
    cols['t_day_of_week'] = target_time.day_of_week
    cols['t_month'] = target_time.month
    cols['t_is_weekend'] = (target_time.day_of_week >= 5).astype('int8')
    cols['t_is_holiday'] = df['is_holiday'].shift(-horizon)

    if feature_set == 'rich':
        for window in WINDOWS:
            cols[f'roll_mean_{window}'] = volume.rolling(window).mean()
            cols[f'roll_std_{window}'] = volume.rolling(window).std()
        cols['diff_1'] = volume.diff()
        cols['rain_6h'] = df['rain_1h'].rolling(6).sum()
        for name, values, period in (
            ('hour', target_time.hour, 24),
            ('day_of_week', target_time.day_of_week, 7),
        ):
            angle = 2 * np.pi * np.asarray(values) / period
            cols[f't_{name}_sin'] = np.sin(angle)
            cols[f't_{name}_cos'] = np.cos(angle)

    X = pd.DataFrame(cols, index=df.index)
    if inference:
        X['t_is_holiday'] = X['t_is_holiday'].fillna(0)
        return X

    y = volume.shift(-horizon).rename('y')
    keep = X.notna().all(axis=1) & y.notna()
    if 'observed' in df:  # never train or score on interpolated targets
        keep &= df['observed'].shift(-horizon).eq(1)
    return X[keep], y[keep]


def split_by_target_time(X, y, horizon, train_end, val_end):
    """Return (X, y) pairs for train, validation and test, assigned by target time."""
    target_time = X.index + pd.Timedelta(hours=horizon)
    train_end, val_end = pd.Timestamp(train_end), pd.Timestamp(val_end)
    masks = (
        target_time <= train_end,
        (target_time > train_end) & (target_time <= val_end),
        target_time > val_end,
    )
    return tuple((X[mask], y[mask]) for mask in masks)


def build_dataset(df, horizon=1, feature_set='basic'):
    """X and y in one frame indexed by target time (used by prepare_data.py)."""
    X, y = build_features(df, horizon, feature_set)
    data = X.assign(y=y)
    data.index = data.index + pd.Timedelta(hours=horizon)
    return data
