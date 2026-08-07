import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data


def test_get_matches():
    response = client.get("/api/v1/matches")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_predict_nonexistent_match():
    response = client.post("/api/v1/predict", json={"match_id": 99999, "prediction_type": "over_2_5"})
    assert response.status_code == 404
