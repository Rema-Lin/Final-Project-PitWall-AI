"""HTTP status codes reflect structured missing-artifact failures from real service dispatch."""
from fastapi.testclient import TestClient

from agents.service import PitWallService
from backend import app as backend

CTX = {"session_id": "2025_bahrain_R", "driver": "VER", "as_of_lap": 20}


def test_structured_artifact_failure_returns_503(monkeypatch):
    service = PitWallService()
    def missing(name, params):
        raise FileNotFoundError("synthetic missing data artifact")
    monkeypatch.setattr(service, "_dispatch", missing)
    monkeypatch.setattr(backend, "service", lambda: service)
    result = TestClient(backend.app).get("/api/state", params=CTX)
    assert result.status_code == 503
    assert result.json()["error"]["code"] == "data_or_model_unavailable"


def test_model_unavailable_value_error_returns_503(monkeypatch):
    service = PitWallService()
    def missing(name, params):
        raise ValueError("model_unavailable: run python -m ml.train first")
    monkeypatch.setattr(service, "_dispatch", missing)
    monkeypatch.setattr(backend, "service", lambda: service)
    result = TestClient(backend.app).post("/api/montecarlo", json=CTX)
    assert result.status_code == 503


def test_unknown_driver_state_returns_404():
    response = TestClient(backend.app).get("/api/state", params={**CTX, "driver": "ZZZ"})
    assert response.status_code == 404
