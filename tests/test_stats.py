import numpy as np

from signalmind.stats import paired_block_bootstrap


def test_clear_winner():
    rng = np.random.default_rng(0)
    result = paired_block_bootstrap(rng.normal(0, 1, 1000), rng.normal(0, 5, 1000), n_boot=500)
    assert result['verdict'] == 'A better'
    assert result['ci95'][1] < 0


def test_identical_models():
    errors = np.random.default_rng(0).normal(0, 1, 1000)
    result = paired_block_bootstrap(errors, errors, n_boot=500)
    assert result['mean_diff'] == 0
    assert result['verdict'] == 'not distinguishable'
