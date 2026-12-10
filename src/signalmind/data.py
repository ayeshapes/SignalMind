from pathlib import Path

import pandas as pd

RAW_CSV = Path('data/raw/Metro_Interstate_Traffic_Volume.csv')
PROCESSED = Path('data/processed/hourly.parquet')

UCI_ID = 492
VOLUME_LIMIT = 3
WEATHER_LIMIT = 6


def download_raw():
    """Return the raw UCI table: existing CSV, then .csv.gz, then ucimlrepo."""
    if RAW_CSV.exists():
        return pd.read_csv(RAW_CSV)
    gz = RAW_CSV.with_name(RAW_CSV.name + '.gz')
    if gz.exists():
        return pd.read_csv(gz)
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=UCI_ID)
    raw = ds.data.original
    if raw is None:
        raw = pd.concat([ds.data.features, ds.data.targets], axis=1)
    return raw.copy()


def _fill_limited(s, limit):
    """Linear interpolation inside gaps no longer than limit; longer gaps stay NaN."""
    filled = s.interpolate(method='linear', limit_area='inside')
    gap_len = s.isna().groupby(s.notna().cumsum()).transform('sum')
    return filled.where(~(s.isna() & (gap_len > limit)), s)


def clean_hourly(raw):
    df = raw.copy()
    df['date_time'] = pd.to_datetime(df['date_time'])
    df.loc[df['temp'] < 200, 'temp'] = float('nan')
    df.loc[df['rain_1h'] > 500, 'rain_1h'] = float('nan')

    holiday = df['holiday'].notna() & (df['holiday'].astype(str) != 'None')
    holiday_days = pd.DatetimeIndex(df.loc[holiday, 'date_time'].dt.normalize().unique())

    cols = ['traffic_volume', 'temp', 'rain_1h', 'snow_1h', 'clouds_all']
    hourly = df.groupby('date_time')[cols].mean().sort_index()

    full = pd.date_range(hourly.index.min(), hourly.index.max(), freq='h', name='date_time')
    hourly = hourly.reindex(full)
    hourly['observed'] = full.isin(df['date_time']).astype('int8')

    hourly['traffic_volume'] = _fill_limited(hourly['traffic_volume'], VOLUME_LIMIT)
    for col in ('temp', 'clouds_all'):
        hourly[col] = _fill_limited(hourly[col], WEATHER_LIMIT).ffill().bfill()
    hourly[['rain_1h', 'snow_1h']] = hourly[['rain_1h', 'snow_1h']].fillna(0)

    hourly['temp_c'] = hourly['temp'] - 273.15
    hourly['is_holiday'] = full.normalize().isin(holiday_days).astype('int8')
    return hourly[
        [
            'traffic_volume',
            'temp',
            'rain_1h',
            'snow_1h',
            'clouds_all',
            'temp_c',
            'is_holiday',
            'observed',
        ]
    ]
