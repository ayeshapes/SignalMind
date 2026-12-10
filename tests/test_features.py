import pandas as pd

from signalmind.features import build_features, split_by_target_time


def test_future_volume_does_not_change_past_features(toy_df):
    changed = toy_df.copy()
    changed.iloc[500:, changed.columns.get_loc('traffic_volume')] += 1000
    before, _ = build_features(toy_df, 3, 'rich')
    after, _ = build_features(changed, 3, 'rich')
    cutoff = toy_df.index[500]
    pd.testing.assert_frame_equal(before[before.index < cutoff], after[after.index < cutoff])


def test_no_train_target_reaches_validation(toy_df):
    X, y = build_features(toy_df, 6)
    train_end, val_end = toy_df.index[500], toy_df.index[650]
    (X_train, _), (X_val, _), _ = split_by_target_time(X, y, 6, train_end, val_end)
    horizon = pd.Timedelta(hours=6)
    assert (X_train.index + horizon).max() <= train_end
    assert (X_val.index + horizon).min() > train_end
