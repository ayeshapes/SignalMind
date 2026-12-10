import numpy as np


def paired_block_bootstrap(err_a, err_b, block=24, n_boot=5000, seed=0):
    """Compare two models' errors on the same time-ordered samples.

    mean_diff is MAE(A) - MAE(B), so a negative value favours A. Whole blocks are
    resampled to keep the correlation between neighbouring hours.
    """
    err_a, err_b = np.asarray(err_a, dtype=float), np.asarray(err_b, dtype=float)
    if err_a.shape != err_b.shape or err_a.ndim != 1 or not err_a.size:
        raise ValueError('err_a and err_b must be non-empty 1-D arrays of equal length')
    diff = np.abs(err_a) - np.abs(err_b)
    n = diff.size
    block = min(block, n)
    n_blocks = int(np.ceil(n / block))
    offsets = np.arange(block)

    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        means[i] = diff[(starts[:, None] + offsets).ravel()[:n]].mean()

    low, high = np.percentile(means, [2.5, 97.5])
    verdict = 'A better' if high < 0 else 'A worse' if low > 0 else 'not distinguishable'
    return {'mean_diff': float(diff.mean()), 'ci95': [float(low), float(high)], 'verdict': verdict}
