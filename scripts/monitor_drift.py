"""Report forecast drift on the test period. Prints only; writes no files."""

import argparse

import numpy as np
import pandas as pd

from signalmind.config import load_config
from signalmind.data import PROCESSED
from signalmind.features import build_features
from signalmind.serving import MIN_HISTORY, ForecastService

ALERT_RATIO = 1.5


def absolute_errors(hourly, horizon):
    """Absolute error for each usable observed target hour."""
    bundles = ForecastService(horizons=(horizon,)).bundles
    if horizon not in bundles:
        raise SystemExit(f'no model for horizon {horizon} in models/')
    bundle = bundles[horizon]
    features = build_features(hourly, horizon)
    complete = hourly['traffic_volume'].rolling(MIN_HISTORY).count().eq(MIN_HISTORY)
    origins = features.index.intersection(hourly.index[complete])
    targets = origins + pd.Timedelta(hours=horizon)
    keep = targets.isin(hourly.index[hourly['observed'] == 1])
    predicted = bundle['model'].predict(features.loc[origins[keep], bundle['features']])
    actual = hourly.loc[targets[keep], 'traffic_volume']
    return (actual - np.clip(predicted, 0, None)).abs()


def psi(expected, actual, bins=10):
    """Population stability index, with bins from the quantiles of expected."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1))[1:-1])
    shares = [
        np.bincount(np.searchsorted(edges, values), minlength=len(edges) + 1) / len(values)
        for values in (expected, actual)
    ]
    e, a = (np.clip(s, 1e-6, None) for s in shares)
    return float(np.sum((a - e) * np.log(a / e)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon', type=int, default=24)
    args = parser.parse_args()

    split = load_config()['split']
    train_end = pd.Timestamp(split['train_end'])
    val_end = pd.Timestamp(split['val_end'])
    hourly = pd.read_parquet(PROCESSED)

    errors = absolute_errors(hourly, args.horizon)
    val = errors[(errors.index > train_end) & (errors.index <= val_end)]
    test = errors[errors.index > val_end]
    if val.empty or test.empty:
        raise SystemExit('no usable hours in the validation or test period')

    weekly = test.resample('W').agg(['mean', 'count'])
    weekly = weekly[weekly['count'] > 0].rename(columns={'mean': 'mae', 'count': 'hours'})
    weekly['ratio'] = weekly['mae'] / val.mean()

    volume = hourly.loc[hourly['observed'] == 1, 'traffic_volume'].dropna()
    drift = psi(volume[volume.index <= train_end], volume[volume.index > val_end])

    print(f'horizon: {args.horizon} h, validation MAE: {val.mean():.1f}')
    print('weekly test MAE (week ending):')
    print(weekly.round(2).to_string())
    above = int((weekly['ratio'] > ALERT_RATIO).sum())
    print(f'weeks above {ALERT_RATIO} x validation MAE: {above} of {len(weekly)}')
    print(f'PSI, training vs test volume: {drift:.4f}')


if __name__ == '__main__':
    main()
