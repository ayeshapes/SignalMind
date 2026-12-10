import os
from datetime import date, datetime, time

import pandas as pd
import requests
import streamlit as st

from signalmind.signal import avg_delay, fixed_plan, webster_plan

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


def approach_flows(volume, hour_of_day, scale):
    """Split junction demand into two approaches, as in scripts/signal_demo.py."""
    share = 0.6 if 6 <= hour_of_day <= 10 else 0.4 if 15 <= hour_of_day <= 19 else 0.5
    total = volume * scale
    return [total * share, total * (1 - share)]


st.set_page_config(page_title='SignalMind', layout='wide')
st.title('SignalMind: hourly traffic forecasts')
st.info('This is historical data, not live traffic.')

day = st.sidebar.date_input(
    'Date', date(2018, 9, 1), min_value=date(2012, 10, 2), max_value=date(2018, 9, 30)
)
hour = st.sidebar.slider('Hour', 0, 23, 8)
scale = st.sidebar.slider('Share of freeway traffic at the junction', 0.10, 0.40, 0.25, 0.05)
as_of = datetime.combine(day, time(hour))

result, error = get('/forecast', {'as_of': as_of.isoformat()})
points = pd.DataFrame(result['forecasts']) if result else None
if points is not None:
    points['target_time'] = pd.to_datetime(points['target_time'])
    points['actual'] = pd.to_numeric(points['actual'])

forecast_tab, signal_tab, quality_tab, fails_tab, location_tab = st.tabs(
    ['Forecast', 'Signal timing', 'Model quality', 'Where it fails', 'Location']
)

with forecast_tab:
    if error:
        st.error(error)
    else:
        st.caption(f'Forecast made as of {result["as_of"]}. {result["provenance"]}')
        st.line_chart(points, x='target_time', y=['forecast', 'lower', 'upper', 'actual'])
        st.dataframe(points, hide_index=True)

with signal_tab:
    st.warning(
        'Simulation only: the sensor is on a freeway, not at a junction. Its volume is scaled '
        'and split into two invented approaches. This is not a real signal controller.'
    )
    if error:
        st.error(error)
    else:
        nxt = points.loc[points['horizon_h'] == 1].iloc[0]
        target = nxt['target_time']
        planned = approach_flows(nxt['forecast'], target.hour, scale)
        has_actual = pd.notna(nxt['actual'])
        demand = approach_flows(nxt['actual'], target.hour, scale) if has_actual else planned
        plans = {
            'Fixed time (constant)': fixed_plan(),
            'Adaptive (from forecast)': webster_plan(planned),
        }
        if has_actual:
            plans['Best possible (actual traffic)'] = webster_plan(demand)
        rows = []
        for name, (cycle, greens) in plans.items():
            delay, oversaturated = avg_delay(demand, cycle, greens)
            rows.append(
                {
                    'plan': name,
                    'cycle_s': round(cycle, 1),
                    'green_A_s': round(greens[0], 1),
                    'green_B_s': round(greens[1], 1),
                    'delay_s_per_vehicle': round(delay, 1),
                    'oversaturated': oversaturated,
                }
            )
        table = pd.DataFrame(rows)
        st.write(
            f'Plan for the hour starting {target:%Y-%m-%d %H:%M}, from the 1-hour forecast of '
            f'{nxt["forecast"]:,.0f} vehicles per hour on the freeway (junction demand: '
            f'approach A {planned[0]:,.0f}, approach B {planned[1]:,.0f} vehicles per hour).'
        )
        fixed_delay = table.loc[0, 'delay_s_per_vehicle']
        adaptive_delay = table.loc[1, 'delay_s_per_vehicle']
        saved = fixed_delay - adaptive_delay
        left, middle, right = st.columns(3)
        left.metric('Fixed-time delay', f'{fixed_delay:.1f} s/veh')
        middle.metric('Adaptive delay', f'{adaptive_delay:.1f} s/veh')
        share_saved = f'{saved / fixed_delay:.0%} of fixed-time delay' if fixed_delay else None
        right.metric('Delay saved', f'{saved:.1f} s/veh', share_saved)
        st.dataframe(table, hide_index=True)
        st.bar_chart(table, x='plan', y=['green_A_s', 'green_B_s'])
        st.caption(
            'Delay is scored against the actual traffic when it is known, otherwise against the '
            'forecast. Webster method: 1,800 vehicles per hour of green per approach, 4 s lost '
            'per phase, cycle 40 to 120 s, minimum green 7 s. Fixed plan: 60 s cycle, equal '
            'greens. When a plan is oversaturated its delay is understated.'
        )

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
