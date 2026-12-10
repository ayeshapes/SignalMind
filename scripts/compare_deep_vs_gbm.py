"""Compare a deep model with LightGBM on identical origin times."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from signalmind.config import load_config
from signalmind.stats import paired_block_bootstrap

RESULTS = Path('results')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arch', choices=['lstm', 'transformer'], nargs='?', default='lstm')
    arch = parser.parse_args().arch

    rows = []
    for horizon in load_config()['horizons']:
        net = pd.read_parquet(RESULTS / f'deep_{arch}_preds_h{horizon}.parquet')
        gbm = pd.read_parquet(RESULTS / f'preds_h{horizon}.parquet')
        common = net.index.intersection(gbm.index).sort_values()
        assert len(common), f'no common origin times at horizon {horizon}'
        net, gbm = net.loc[common], gbm.loc[common]
        assert np.allclose(net['y'], gbm['y'], rtol=0, atol=0.5), 'targets differ'

        # pred_trainonly: both models were fitted on the training period only.
        net_error = net['y'] - net['pred']
        gbm_error = gbm['y'] - gbm['pred_trainonly']
        result = paired_block_bootstrap(net_error, gbm_error)
        low, high = result['ci95']
        rows.append(
            {
                'horizon': horizon,
                'n': len(common),
                f'{arch}_mae': net_error.abs().mean(),
                'lgbm_mae': gbm_error.abs().mean(),
                'mean_diff': result['mean_diff'],
                'ci95_low': low,
                'ci95_high': high,
                'verdict': result['verdict'],
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / f'part3_compare_{arch}.csv', index=False)
    print(f'A = {arch}, B = LightGBM')
    print(table.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
