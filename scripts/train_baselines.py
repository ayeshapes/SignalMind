"""Fit every model on train, score validation and test, and rank by validation MAE."""

import argparse
from pathlib import Path

import joblib
import matplotlib
import pandas as pd

from signalmind.config import load_config
from signalmind.data import PROCESSED
from signalmind.features import build_features, split_by_target_time
from signalmind.metrics import evaluate
from signalmind.models import make_models

matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS = Path('models')
RESULTS = Path('results')
PLOT_HOURS = 336


def to_markdown(table):
    lines = ['| ' + ' | '.join(['model', *table.columns]) + ' |']
    lines.append('|' + ' --- |' * (len(table.columns) + 1))
    for name, row in table.iterrows():
        lines.append('| ' + ' | '.join([name, *(f'{v:.3f}' for v in row)]) + ' |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon', type=int, default=1)
    parser.add_argument('--feature-set', choices=['basic', 'rich'], default='basic')
    parser.add_argument('--tag', default='part1')
    args = parser.parse_args()

    cfg = load_config()
    hourly = pd.read_parquet(PROCESSED)
    X, y = build_features(hourly, args.horizon, args.feature_set)
    train, val, test = split_by_target_time(
        X, y, args.horizon, cfg['split']['train_end'], cfg['split']['val_end']
    )

    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    rows, predictions = {}, {}
    for name, model in make_models(cfg['seed']).items():
        model.fit(*train)
        joblib.dump(model, MODELS / f'{args.tag}_{name}_h{args.horizon}.joblib')
        predictions[name] = model.predict(test[0])
        scores = {'val': evaluate(val[1], model.predict(val[0]))}
        scores['test'] = evaluate(test[1], predictions[name])
        rows[name] = {f'{split}_{k}': v for split, m in scores.items() for k, v in m.items()}

    table = pd.DataFrame.from_dict(rows, orient='index').sort_values('val_mae')
    table.index.name = 'model'
    best = table.index[0]

    stem = f'{args.tag}_h{args.horizon}'
    table.to_csv(RESULTS / f'{stem}.csv')
    (RESULTS / f'{stem}.md').write_text(to_markdown(table), encoding='utf-8')

    times = test[1].index + pd.Timedelta(hours=args.horizon)
    plt.figure(figsize=(12, 4))
    plt.plot(times[:PLOT_HOURS], test[1].iloc[:PLOT_HOURS], label='actual')
    plt.plot(times[:PLOT_HOURS], predictions[best][:PLOT_HOURS], label=best)
    plt.ylabel('Vehicles per hour')
    plt.title(f'First {PLOT_HOURS} test hours, horizon {args.horizon} h')
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / f'{stem}_plot.png', dpi=150)

    print(table[['val_mae', 'test_mae']].round(1).to_string())
    print(f'best by validation MAE: {best}')


if __name__ == '__main__':
    main()
