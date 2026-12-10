"""Illustrative signal timing comparison on the test period.

The sensor is on a freeway, not at a junction. Its volume is scaled and split into two
invented approaches, so the delays are not estimates for any real location. The split is
assumed known, so only the total volume is forecast.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from signalmind.config import load_config
from signalmind.data import PROCESSED
from signalmind.features import build_features
from signalmind.serving import MIN_HISTORY, ForecastService
from signalmind.signal import avg_delay, fixed_plan, webster_plan

matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS = Path('results')
PLANS = ('fixed', 'forecast', 'oracle')


def share_a(hour):
    if 6 <= hour <= 10:
        return 0.6
    if 15 <= hour <= 19:
        return 0.4
    return 0.5


def approach_flows(volume, hour, scale):
    total = volume * scale
    return [total * share_a(hour), total * (1 - share_a(hour))]


def test_demand(hourly, horizon, val_end):
    """Actual and forecast volume for each usable target hour in the test period."""
    bundles = ForecastService(horizons=(horizon,)).bundles
    if horizon not in bundles:
        raise SystemExit(f'no model for horizon {horizon} in models/')
    bundle = bundles[horizon]
    features = build_features(hourly, horizon)
    complete = hourly['traffic_volume'].rolling(MIN_HISTORY).count().eq(MIN_HISTORY)
    origins = features.index.intersection(hourly.index[complete])
    targets = origins + pd.Timedelta(hours=horizon)
    observed = hourly.index[hourly['observed'] == 1]
    keep = (targets > val_end) & targets.isin(observed)
    if not keep.any():
        raise SystemExit('no usable hours in the test period')
    predicted = bundle['model'].predict(features.loc[origins[keep], bundle['features']])
    return pd.DataFrame(
        {
            'actual': hourly.loc[targets[keep], 'traffic_volume'],
            'forecast': np.clip(predicted, 0, None),
        },
        index=targets[keep],
    )


def score(demand, scale):
    """One row per hour and plan, every plan scored against actual demand."""
    rows = []
    for when, row in demand.iterrows():
        actual = approach_flows(row['actual'], when.hour, scale)
        plans = {
            'fixed': fixed_plan(),
            'forecast': webster_plan(approach_flows(row['forecast'], when.hour, scale)),
            'oracle': webster_plan(actual),
        }
        for name in PLANS:
            delay, oversaturated = avg_delay(actual, *plans[name])
            rows.append((when.hour, name, delay, oversaturated, sum(actual)))
    return pd.DataFrame(rows, columns=['hour', 'plan', 'delay', 'oversaturated', 'vehicles'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scale', type=float, default=0.25)
    parser.add_argument('--horizon', type=int, default=1)
    args = parser.parse_args()

    val_end = pd.Timestamp(load_config()['split']['val_end'])
    demand = test_demand(pd.read_parquet(PROCESSED), args.horizon, val_end)
    scored = score(demand, args.scale)
    scored['vehicle_delay'] = scored['delay'] * scored['vehicles']

    totals = scored.groupby('plan')[['vehicle_delay', 'vehicles']].sum()
    summary = pd.DataFrame(
        {
            'mean_delay_s': totals['vehicle_delay'] / totals['vehicles'],
            'oversaturated_share': scored.groupby('plan')['oversaturated'].mean(),
            'hours': scored.groupby('plan').size(),
        }
    ).loc[list(PLANS)]

    RESULTS.mkdir(exist_ok=True)
    summary.to_csv(RESULTS / 'part6_signal.csv')

    by_hour = scored.groupby(['hour', 'plan'])[['vehicle_delay', 'vehicles']].sum()
    by_hour = (by_hour['vehicle_delay'] / by_hour['vehicles']).unstack()[list(PLANS)]
    ax = by_hour.plot(figsize=(9, 5), marker='o')
    ax.set_xlabel('Hour of day')
    ax.set_ylabel('Average delay (s per vehicle)')
    ax.set_title('Illustrative only: freeway sensor, not a junction')
    plt.tight_layout()
    plt.savefig(RESULTS / 'part6_delay_by_hour.png', dpi=150)

    print('Illustrative only: the sensor is on a freeway, not at a junction.')
    print(summary.round(3).to_string())


if __name__ == '__main__':
    main()
