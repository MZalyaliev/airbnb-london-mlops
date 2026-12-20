import pytest
from fastapi.testclient import TestClient

from api.app import app
from train.train import save_artifacts


@pytest.fixture
def client(monkeypatch, tmp_path, pipeline):
    path = tmp_path / "model.pkl"
    save_artifacts(pipeline, {}, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as client:
        yield client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict(client, listings, pipeline):
    sample = listings.iloc[[0]]
    response = client.post("/predict", json=sample.iloc[0].to_dict())

    assert response.status_code == 200
    assert response.json()["price_gbp"] == pytest.approx(pipeline.predict(sample)[0])


def test_invalid_listing(client):
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_negative_accommodates(client, listings):
    payload = listings.iloc[0].to_dict()
    payload["accommodates"] = -1

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "accommodates"]
