"""Tune LightGBM with Optuna on the training period only."""

import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import TimeSeriesSplit

from signalmind.config import load_config
from signalmind.data import PROCESSED
from signalmind.features import build_features, split_by_target_time
from signalmind.metrics import evaluate

RESULTS = Path('results')


def search_space(trial):
    return {
        'n_estimators': trial.suggest_int('n_estimators', 300, 2000, step=100),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 15, 255, log=True),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10, log=True),
    }


def cv_mae(params, X, y, horizon, seed):
    scores = []
    for fit_rows, score_rows in TimeSeriesSplit(n_splits=4, gap=horizon).split(X):
        model = LGBMRegressor(**params, subsample_freq=1, random_state=seed, verbose=-1)
        model.fit(X.iloc[fit_rows], y.iloc[fit_rows])
        predicted = model.predict(X.iloc[score_rows])
        scores.append(evaluate(y.iloc[score_rows], predicted)['mae'])
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon', type=int, default=24)
    parser.add_argument('--trials', type=int, default=60)
    args = parser.parse_args()

    cfg = load_config()
    X, y = build_features(pd.read_parquet(PROCESSED), args.horizon, 'rich')
    (X_train, y_train), _, _ = split_by_target_time(
        X, y, args.horizon, cfg['split']['train_end'], cfg['split']['val_end']
    )

    sampler = optuna.samplers.TPESampler(seed=cfg['seed'])
    study = optuna.create_study(direction='minimize', sampler=sampler)
    study.optimize(
        lambda trial: cv_mae(search_space(trial), X_train, y_train, args.horizon, cfg['seed']),
        n_trials=args.trials,
    )

    result = {'horizon': args.horizon, 'cv_mae': study.best_value, 'params': {**study.best_params}}
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f'best_params_h{args.horizon}.json'
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
