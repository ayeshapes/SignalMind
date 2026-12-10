"""Train point and interval models for every horizon and compare with a simple baseline."""

import json
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMRegressor

from signalmind.config import load_config
from signalmind.data import PROCESSED
from signalmind.features import build_features, split_by_target_time
from signalmind.metrics import evaluate
from signalmind.models import make_models
from signalmind.serving import predict_bundle
from signalmind.stats import paired_block_bootstrap

MODELS = Path('models')
RESULTS = Path('results')
BASELINES = ('persistence', 'seasonal_naive_week', 'historical_average')
DEFAULTS = {
    'n_estimators': 1000,
    'learning_rate': 0.03,
    'num_leaves': 63,
    'subsample': 0.9,
    'colsample_bytree': 0.9,
}


def pick_params(horizon):
    """Tuned parameters from the nearest tuned horizon, else DEFAULTS."""
    tuned = [json.loads(p.read_text()) for p in RESULTS.glob('best_params_h*.json')]
    if not tuned:
        return DEFAULTS
    return min(tuned, key=lambda t: (abs(t['horizon'] - horizon), t['horizon']))['params']


def fit_bundle(X, y, horizon, params, seed):
    common = {**params, 'subsample_freq': 1, 'random_state': seed, 'verbose': -1}
    bundle = {
        'point': LGBMRegressor(objective='regression_l1', **common),
        'q10': LGBMRegressor(objective='quantile', alpha=0.1, **common),
        'q90': LGBMRegressor(objective='quantile', alpha=0.9, **common),
    }
    for model in bundle.values():
        model.fit(X, y)
    return {**bundle, 'features': list(X.columns), 'horizon': horizon}


def main():
    cfg = load_config()
    seed = cfg['seed']
    hourly = pd.read_parquet(PROCESSED)
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    rows, comparisons = [], []

    for horizon in cfg['horizons']:
        X, y = build_features(hourly, horizon, 'rich')
        train, val, test = split_by_target_time(
            X, y, horizon, cfg['split']['train_end'], cfg['split']['val_end']
        )
        X_test, y_test = test
        params = pick_params(horizon)

        # Fit on train: validation scores and baseline choice.
        first = fit_bundle(*train, horizon, params, seed)
        val_mae = evaluate(val[1], predict_bundle(first, val[0])[0])['mae']
        baseline_val = {}
        for name in BASELINES:
            model = make_models(seed)[name].fit(*train)
            baseline_val[name] = evaluate(val[1], model.predict(val[0]))['mae']
        baseline = min(baseline_val, key=baseline_val.get)

        # Refit on train + validation: test scores.
        X_full = pd.concat([train[0], val[0]])
        y_full = pd.concat([train[1], val[1]])
        final = fit_bundle(X_full, y_full, horizon, params, seed)
        joblib.dump(final, MODELS / f'lgbm_h{horizon}.joblib')
        pred, q10, q90 = predict_bundle(final, X_test)
        base_pred = make_models(seed)[baseline].fit(X_full, y_full).predict(X_test)

        pd.DataFrame(
            {
                'y': y_test,
                'pred': pred,
                'pred_trainonly': predict_bundle(first, X_test)[0],
                'q10': q10,
                'q90': q90,
                'target_time': X_test.index + pd.Timedelta(hours=horizon),
            },
            index=X_test.index,
        ).to_parquet(RESULTS / f'preds_h{horizon}.parquet')

        scores = evaluate(y_test, pred)
        rows.append(
            {
                'horizon': horizon,
                'val_mae': val_mae,
                **{f'test_{k}': v for k, v in scores.items()},
                'baseline': baseline,
                'baseline_val_mae': baseline_val[baseline],
                'baseline_test_mae': evaluate(y_test, base_pred)['mae'],
                'coverage': float(((y_test >= q10) & (y_test <= q90)).mean()),
            }
        )
        result = paired_block_bootstrap(y_test - pred, y_test - base_pred)
        comparisons.append({'horizon': horizon, 'baseline': baseline, **result})
        print(f'h={horizon}: test MAE {scores["mae"]:.1f}, vs {baseline}: {result["verdict"]}')

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / 'part2_horizons.csv', index=False)
    lines = ['| ' + ' | '.join(table.columns) + ' |', '|' + ' --- |' * len(table.columns)]
    for row in rows:
        cells = [f'{v:.3f}' if isinstance(v, float) else str(v) for v in row.values()]
        lines.append('| ' + ' | '.join(cells) + ' |')
    (RESULTS / 'part2_horizons.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (RESULTS / 'part2_compare.json').write_text(json.dumps(comparisons, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
