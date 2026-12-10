"""Report forecast drift on the test period. Prints only; writes no files."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from signalmind.config import load_config
from signalmind.data import PROCESSED

RESULTS = Path('results')
ALERT_RATIO = 1.5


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
    parser.add_argument('horizon', type=int, nargs='?', default=24)
    horizon = parser.parse_args().horizon

    split = load_config()['split']
    train_end = pd.Timestamp(split['train_end'])
    val_end = pd.Timestamp(split['val_end'])

    # val_mae comes from the train-only model, so it is a fair reference.
    table = pd.read_csv(RESULTS / 'part2_horizons.csv').set_index('horizon')
    val_mae = table.at[horizon, 'val_mae']
    preds = pd.read_parquet(RESULTS / f'preds_h{horizon}.parquet')
    errors = (preds['y'] - preds['pred']).abs().set_axis(preds['target_time'])

    weekly = errors.resample('W').agg(['mean', 'count'])
    weekly = weekly[weekly['count'] > 0].rename(columns={'mean': 'mae', 'count': 'hours'})
    weekly['ratio'] = weekly['mae'] / val_mae

    hourly = pd.read_parquet(PROCESSED)
    volume = hourly.loc[hourly['observed'] == 1, 'traffic_volume'].dropna()
    drift = psi(volume[volume.index <= train_end], volume[volume.index > val_end])

    print(f'horizon: {horizon} h, validation MAE: {val_mae:.1f}')
    print('weekly test MAE (week ending):')
    print(weekly.round(2).to_string())
    above = int((weekly['ratio'] > ALERT_RATIO).sum())
    print(f'weeks above {ALERT_RATIO} x validation MAE: {above} of {len(weekly)}')
    print(f'PSI, training vs test volume: {drift:.4f}')


if __name__ == '__main__':
    main()
