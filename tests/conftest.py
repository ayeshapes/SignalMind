import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy_df():
    rng = np.random.default_rng(0)
    index = pd.date_range('2017-01-01', periods=800, freq='h', name='date_time')
    return pd.DataFrame(
        {
            'traffic_volume': rng.uniform(100, 5000, len(index)),
            'temp_c': rng.normal(5, 10, len(index)),
            'rain_1h': rng.exponential(0.1, len(index)),
            'snow_1h': 0.0,
            'clouds_all': rng.uniform(0, 100, len(index)),
            'is_holiday': 0,
            'observed': 1,
        },
        index=index,
    )
