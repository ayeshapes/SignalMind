import pandas as pd

from signalmind.config import load_config
from signalmind.data import PROCESSED, clean_hourly, download_raw
from signalmind.features import build_dataset


def largest_gaps(hourly, n=8):
    missing = hourly['observed'].eq(0)
    run_id = (hourly['observed'] != hourly['observed'].shift()).cumsum()
    times = hourly.index.to_series()[missing]
    gaps = times.groupby(run_id[missing]).agg(start='min', end='max', hours='size')
    return gaps.nlargest(n, 'hours').reset_index(drop=True)


def main():
    cfg = load_config()
    raw = download_raw()
    hourly = clean_hourly(raw)

    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(PROCESSED)

    print(f'raw rows: {len(raw)}')
    print(f'duplicate timestamps: {int(raw["date_time"].duplicated().sum())}')
    print(f'index range: {hourly.index.min()} -> {hourly.index.max()} ({len(hourly)} hours)')
    print('observed hours per year:')
    print(hourly['observed'].groupby(hourly.index.year).sum().to_string())
    print('8 largest gaps:')
    print(largest_gaps(hourly).to_string())

    dataset = build_dataset(hourly, 1)
    train_end = pd.Timestamp(cfg['split']['train_end'])
    val_end = pd.Timestamp(cfg['split']['val_end'])
    idx = dataset.index
    counts = {
        'train': int((idx <= train_end).sum()),
        'val': int(((idx > train_end) & (idx <= val_end)).sum()),
        'test': int((idx > val_end).sum()),
    }
    print('samples per split at horizon 1:')
    for name, count in counts.items():
        print(f'  {name}: {count}')
    print(f'wrote {PROCESSED}')


if __name__ == '__main__':
    main()
