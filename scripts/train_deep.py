"""Train a sequence model and predict the test period."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from signalmind import deep
from signalmind.config import load_config
from signalmind.data import PROCESSED
from signalmind.metrics import evaluate

ARCHS = {'lstm': deep.LSTMForecaster, 'transformer': deep.TransformerForecaster}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', choices=sorted(ARCHS), default='lstm')
    parser.add_argument('--epochs', type=int, default=40)
    args = parser.parse_args()

    cfg = load_config()
    hourly = pd.read_parquet(PROCESSED)
    splits, scaler = deep.make_windows(hourly, cfg['split']['train_end'], cfg['split']['val_end'])

    torch.manual_seed(cfg['seed'])
    model = deep.train_model(
        ARCHS[args.arch](),
        splits['train'],
        splits['val'],
        epochs=args.epochs,
        seed=cfg['seed'],
    )

    models, results = Path('models'), Path('results')
    models.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    torch.save(
        {
            'arch': args.arch,
            'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
            'mean': scaler['mean'].tolist(),
            'std': scaler['std'].tolist(),
        },
        models / f'{args.arch}.pt',
    )

    X_test, _, origins = splits['test']
    predicted = deep.predict(model, X_test) * scaler['std'][0] + scaler['mean'][0]
    predicted = np.clip(predicted, 0, None)

    rows = []
    for horizon in cfg['horizons']:
        targets = origins + pd.Timedelta(hours=horizon)
        observed = hourly.loc[targets, 'observed'].to_numpy() == 1  # skip interpolated
        preds = pd.DataFrame(
            {
                'y': hourly.loc[targets, 'traffic_volume'].to_numpy()[observed],
                'pred': predicted[observed, horizon - 1],
            },
            index=origins[observed],
        )
        preds.to_parquet(results / f'deep_{args.arch}_preds_h{horizon}.parquet')
        rows.append({'horizon': horizon, **evaluate(preds['y'], preds['pred'])})

    table = pd.DataFrame(rows)
    table.to_csv(results / f'part3_{args.arch}.csv', index=False)
    print(table.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
