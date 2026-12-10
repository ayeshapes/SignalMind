import os
from datetime import date, datetime, time

import pandas as pd
import requests
import streamlit as st

API = os.getenv('SIGNALMIND_API', 'http://127.0.0.1:8000').rstrip('/')


def get(path, params=None):
    """Return (json, None) on success, or (None, message)."""
    try:
        response = requests.get(f'{API}{path}', params=params, timeout=30)
        body = response.json()
    except requests.RequestException as exc:
        return None, f'Could not reach the API at {API}: {exc}'
    if not response.ok:
        return None, f'API error {response.status_code}: {body.get("detail")}'
    return body, None


st.set_page_config(page_title='SignalMind', layout='wide')
st.title('SignalMind: hourly traffic forecasts')
st.info('This is historical data, not live traffic.')

day = st.sidebar.date_input(
    'Date', date(2018, 9, 1), min_value=date(2012, 10, 2), max_value=date(2018, 9, 30)
)
hour = st.sidebar.slider('Hour', 0, 23, 8)
as_of = datetime.combine(day, time(hour))

result, error = get('/forecast', {'as_of': as_of.isoformat()})
points = pd.DataFrame(result['forecasts']) if result else None
if points is not None:
    points['target_time'] = pd.to_datetime(points['target_time'])
    points['actual'] = pd.to_numeric(points['actual'])

forecast_tab, quality_tab, fails_tab, location_tab = st.tabs(
    ['Forecast', 'Model quality', 'Where it fails', 'Location']
)

with forecast_tab:
    if error:
        st.error(error)
    else:
        st.caption(f'Forecast made as of {result["as_of"]}. {result["provenance"]}')
        st.line_chart(points, x='target_time', y=['forecast', 'lower', 'upper', 'actual'])
        st.dataframe(points, hide_index=True)

with quality_tab:
    metrics, metrics_error = get('/metrics')
    if metrics_error:
        st.warning(metrics_error)
    else:
        st.write('Main metric: MAE (vehicles per hour, lower is better).')
        st.dataframe(pd.DataFrame(metrics), hide_index=True)

with fails_tab:
    if error:
        st.error(error)
    elif points['actual'].isna().all():
        st.write('No observed values to compare with at this time.')
    else:
        scored = points.dropna(subset=['actual']).copy()
        scored['absolute_error'] = (scored['forecast'] - scored['actual']).abs()
        scored['inside_interval'] = scored['actual'].between(scored['lower'], scored['upper'])
        st.write('Errors for the selected time only, not an overall assessment.')
        st.bar_chart(scored, x='horizon_h', y='absolute_error')
        st.dataframe(scored, hide_index=True)

with location_tab:
    st.write('Westbound I-94, MnDOT station 301, between Minneapolis and St Paul, Minnesota.')
    st.map(pd.DataFrame([{'lat': 44.955, 'lon': -93.19}]), zoom=11)
    st.caption('The marker position is approximate.')
