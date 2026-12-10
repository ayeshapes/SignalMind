"""SHAP summary of the 24-hour point model."""

from pathlib import Path

import joblib
import matplotlib
import pandas as pd
import shap

from signalmind.data import PROCESSED
from signalmind.features import build_features

matplotlib.use('Agg')
import matplotlib.pyplot as plt

SAMPLE_ROWS = 2000


def main():
    bundle = joblib.load(Path('models') / 'lgbm_h24.joblib')
    X, _ = build_features(pd.read_parquet(PROCESSED), 24, 'rich')
    sample = X[bundle['features']].sample(min(SAMPLE_ROWS, len(X)), random_state=0)
    values = shap.TreeExplainer(bundle['point']).shap_values(sample)

    results = Path('results')
    results.mkdir(exist_ok=True)
    shap.summary_plot(values, sample, show=False)
    plt.tight_layout()
    plt.savefig(results / 'shap_h24.png', dpi=150)
    print(f'wrote {results / "shap_h24.png"} from {len(sample)} rows')


if __name__ == '__main__':
    main()
