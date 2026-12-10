from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

pytestmark = pytest.mark.skipif(
    not Path('models/lgbm_h1.joblib').exists()
    or not Path('data/processed/hourly.parquet').exists(),
    reason='needs trained models and processed data',
)


@pytest.fixture(scope='module')
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_lists_models(client):
    response = client.get('/health')
    assert response.status_code == 200
    assert 1 in response.json()['horizons']


def test_empty_history_gives_422(client):
    assert client.post('/predict', json={'records': []}).status_code == 422


def test_unknown_time_gives_404(client):
    response = client.get('/forecast', params={'as_of': '1990-01-01T00:00:00'})
    assert response.status_code == 404
