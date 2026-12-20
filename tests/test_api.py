import importlib
import pickle

import pandas as pd
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api_client(tmp_path, monkeypatch, fitted_pipeline):
    api_module = importlib.import_module('api.app')
    model_path = tmp_path / 'model.pkl'
    with model_path.open('wb') as file:
        pickle.dump(fitted_pipeline, file)

    monkeypatch.setattr(api_module, 'MODEL_PATH', model_path)
    with TestClient(api_module.app) as client:
        yield client, fitted_pipeline


def test_predict_returns_price(api_client):
    client, fitted_pipeline = api_client
    payload = {
        'latitude': 51.51,
        'longitude': -0.12,
        'accommodates': 2,
        'bathrooms': 1.0,
        'bedrooms': 1.0,
        'beds': 1.0,
        'minimum_nights': 2,
        'neighbourhood_cleansed': 'Westminster',
        'property_type': 'Entire rental unit',
        'room_type': 'Entire home/apt',
    }

    response = client.post('/predict', json=payload)

    assert response.status_code == 200
    expected_price = round(float(fitted_pipeline.predict(pd.DataFrame([payload]))[0]), 2)
    assert response.json() == {'predicted_price_gbp': expected_price}


def test_predict_rejects_invalid_input(api_client):
    client, _ = api_client
    response = client.post('/predict', json={'latitude': 999})

    assert response.status_code == 422


def test_health(api_client):
    client, _ = api_client
    response = client.get('/health')

    assert response.status_code == 200
    assert response.json() == {'status': 'ok'}
