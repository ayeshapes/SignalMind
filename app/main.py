import json
import os
from contextlib import asynccontextmanager
from datetime import datetime
from itertools import pairwise
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from signalmind.data import PROCESSED, clean_hourly
from signalmind.serving import MIN_HISTORY, ForecastService

METRICS = Path('results/part2_horizons.csv')
HISTORY_ROWS = 400
MODEL_VERSION = os.getenv('MODEL_VERSION', '0.1.0')
PROVENANCE = (
    'SignalMind model trained on the UCI Metro Interstate Traffic Volume dataset (id 492). '
    'Forecasts apply to that single road sensor only.'
)


class Record(BaseModel):
    date_time: datetime
    traffic_volume: float = Field(ge=0, allow_inf_nan=False)
    temp: float = Field(description='Kelvin', allow_inf_nan=False)
    rain_1h: float = Field(0, ge=0, allow_inf_nan=False)
    snow_1h: float = Field(0, ge=0, allow_inf_nan=False)
    clouds_all: float = Field(0, ge=0, le=100)
    holiday: str = 'None'


class PredictRequest(BaseModel):
    records: list[Record] = Field(min_length=MIN_HISTORY)


class ForecastPoint(BaseModel):
    horizon_h: int
    target_time: datetime
    forecast: float
    lower: float
    upper: float
    actual: float | None = None


class ForecastResponse(BaseModel):
    as_of: datetime
    model_version: str
    provenance: str
    forecasts: list[ForecastPoint]


@asynccontextmanager
async def lifespan(app):
    app.state.service = ForecastService()
    app.state.data = pd.read_parquet(PROCESSED) if PROCESSED.exists() else None
    yield


app = FastAPI(title='SignalMind', version='0.1.0', lifespan=lifespan)


def run_forecast(history):
    service = app.state.service
    if not service.bundles:
        raise HTTPException(503, 'no models loaded')
    try:
        return service.forecast(history)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def respond(as_of, rows):
    return ForecastResponse(
        as_of=as_of, model_version=MODEL_VERSION, provenance=PROVENANCE, forecasts=rows
    )


@app.get('/health')
def health():
    return {
        'status': 'ok',
        'model_version': MODEL_VERSION,
        'horizons': sorted(app.state.service.bundles),
        'data_loaded': app.state.data is not None,
    }


@app.get('/metrics')
def metrics():
    if not METRICS.exists():
        raise HTTPException(404, 'no results yet')
    return json.loads(pd.read_csv(METRICS).to_json(orient='records'))


@app.get('/forecast', response_model=ForecastResponse)
def forecast(as_of: datetime | None = None):
    data = app.state.data
    if data is None:
        raise HTTPException(503, 'no data')
    when = data.index[-1] if as_of is None else pd.Timestamp(as_of)
    if when.tzinfo is not None:
        raise HTTPException(422, 'as_of must not include a timezone')
    if not data.index[0] <= when <= data.index[-1]:
        raise HTTPException(404, 'as_of is outside the data')
    history = data.loc[:when].tail(HISTORY_ROWS)
    rows = run_forecast(history)
    for row in rows:
        target = row['target_time']
        if target in data.index and data.at[target, 'observed'] == 1:
            row['actual'] = float(data.at[target, 'traffic_volume'])
    return respond(history.index[-1], rows)


@app.post('/predict', response_model=ForecastResponse)
def predict(request: PredictRequest):
    times = [r.date_time for r in request.records]
    if any(t.tzinfo is not None or t.minute or t.second or t.microsecond for t in times):
        raise HTTPException(422, 'date_time must be whole hours without a timezone')
    if any((b - a).total_seconds() != 3600 for a, b in pairwise(times)):
        raise HTTPException(422, 'records must be consecutive hours in ascending order')
    history = clean_hourly(pd.DataFrame([r.model_dump() for r in request.records]))
    return respond(history.index[-1], run_forecast(history))
