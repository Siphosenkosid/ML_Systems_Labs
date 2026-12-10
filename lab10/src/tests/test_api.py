
import numpy as np
import pytest

from fastapi.testclient import TestClient
from task2 import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_valid_prediction(client):
    image = np.zeros((28, 28)).tolist()

    response = client.post(
        "/predict",
        json={"image": image}
    )

    assert response.status_code == 200

    result = response.json()

    assert len(result["probabilities"]) == 10
    assert np.isclose(sum(result["probabilities"]), 1.0)
    assert all(0 <= p <= 1 for p in result["probabilities"])
    assert 0 <= result["prediction"] <= 9
    assert 0 <= result["confidence"] <= 1


def test_invalid_shape(client):
    response = client.post(
        "/predict",
        json={"image": [[0, 1], [1, 0]]}
    )

    assert response.status_code == 400


def test_invalid_range(client):
    image = np.full((28, 28), 2.0).tolist()

    response = client.post(
        "/predict",
        json={"image": image}
    )

    assert response.status_code == 400


def test_invalid_type(client):
    response = client.post(
        "/predict",
        json={"image": "invalid"}
    )

    assert response.status_code == 400


def test_missing_image(client):
    response = client.post("/predict", json={})

    assert response.status_code == 400
