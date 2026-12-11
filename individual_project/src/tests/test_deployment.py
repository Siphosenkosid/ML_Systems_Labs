
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient


SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from deployment import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def transaction():

    features = {
        f"V{i}": 0.0
        for i in range(1, 29)
    }

    features["Time"] = 1000.0
    features["Amount"] = 50.0

    return features


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
    assert response.json()["preprocessor_loaded"] is True


def test_schema(client):

    response = client.get("/schema")

    assert response.status_code == 200
    assert response.json()["number_of_features"] == 30


def test_valid_transaction(client, transaction):

    response = client.post(
        "/predict",
        json={"features": transaction}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert 0 <= result["fraud_probability"] <= 1
    assert 0 <= result["legitimate_probability"] <= 1
    assert result["latency_ms"] >= 0

    assert np.isclose(
        result["fraud_probability"]
        + result["legitimate_probability"],
        1.0
    )


def test_missing_feature(client, transaction):

    del transaction["V1"]

    response = client.post(
        "/predict",
        json={"features": transaction}
    )

    assert response.status_code == 400


def test_unexpected_feature(client, transaction):

    transaction["Unknown"] = 10.0

    response = client.post(
        "/predict",
        json={"features": transaction}
    )

    assert response.status_code == 400


def test_negative_amount(client, transaction):

    transaction["Amount"] = -50.0

    response = client.post(
        "/predict",
        json={"features": transaction}
    )

    assert response.status_code == 400


def test_negative_time(client, transaction):

    transaction["Time"] = -100.0

    response = client.post(
        "/predict",
        json={"features": transaction}
    )

    assert response.status_code == 400


def test_invalid_type(client, transaction):

    transaction["V1"] = "invalid"

    response = client.post(
        "/predict",
        json={"features": transaction}
    )

    assert response.status_code == 400


def test_empty_request(client):

    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 400


def test_feature_order(client, transaction):

    first = client.post(
        "/predict",
        json={"features": transaction}
    )

    reversed_transaction = dict(
        reversed(list(transaction.items()))
    )

    second = client.post(
        "/predict",
        json={"features": reversed_transaction}
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert (
        first.json()["prediction"]
        == second.json()["prediction"]
    )

    assert np.isclose(
        first.json()["fraud_probability"],
        second.json()["fraud_probability"]
    )
