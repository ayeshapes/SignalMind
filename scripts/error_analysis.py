"""Show where the forecast for one horizon fails on the test period."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

from signalmind.data import PROCESSED

matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = Path('results')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('horizon', type=int, nargs='?', default=24)
    horizon = parser.parse_args().horizon

    preds = pd.read_parquet(RESULTS / f'preds_h{horizon}.parquet')
    weather = pd.read_parquet(PROCESSED).loc[preds['target_time']]
    preds['abs_error'] = (preds['y'] - preds['pred']).abs()
    for name in ('rain_1h', 'snow_1h', 'is_holiday'):
        preds[name] = weather[name].to_numpy()

    by_condition = pd.Series(
        {
            label: preds.loc[mask, 'abs_error'].mean()
            for label, mask in (
                ('all', preds['y'].notna()),
                ('rain', preds['rain_1h'] > 0),
                ('snow', preds['snow_1h'] > 0),
                ('holiday', preds['is_holiday'] == 1),
            )
        }
    )
    panels = (
        ('Hour of day', preds.groupby(preds['target_time'].dt.hour)['abs_error'].mean()),
        (
            'Weekday (0 = Monday)',
            preds.groupby(preds['target_time'].dt.day_of_week)['abs_error'].mean(),
        ),
        ('Condition', by_condition),
    )
    _, ax = plt.subplots(1, 3, figsize=(15, 4))
    for axis, (title, values) in zip(ax, panels, strict=True):
        values.plot.bar(ax=axis)
        axis.set_title(title)
        axis.set_xlabel('')
        axis.set_ylabel('MAE (vehicles per hour)')
    plt.tight_layout()
    plt.savefig(RESULTS / f'error_analysis_h{horizon}.png', dpi=150)

    worst = preds.nlargest(10, 'abs_error')[
        ['target_time', 'y', 'pred', 'abs_error', 'rain_1h', 'snow_1h', 'is_holiday']
    ]
    worst.to_csv(RESULTS / f'worst_errors_h{horizon}.csv', index_label='origin_time')
    print(by_condition.round(1).to_string())
    print(worst.to_string(index=False))


if __name__ == '__main__':
    main()
