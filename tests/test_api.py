"""smoke tests for the FastAPI app.

We don't load real model weights here, just check that the route schema
is wired up and /health works without a checkpoint loaded.
"""
import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    # point the app at a non-existent checkpoint so /tts returns 503,
    # but /health should still respond
    monkeypatch.setenv("TACO_CKPT", str(tmp_path / "doesnt_exist.pt"))
    monkeypatch.setenv("TACO_CONFIG", "configs/default.yaml")
    # importing inside the fixture ensures env vars are picked up
    from src.api.main import app
    return TestClient(app)


def test_health_returns_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "device" in body
    assert body["checkpoint_loaded"] is False


def test_tts_validation_empty_text(client):
    r = client.post("/tts", json={"text": ""})
    assert r.status_code == 422


def test_tts_validation_long_text(client):
    r = client.post("/tts", json={"text": "x" * 1000})
    assert r.status_code == 422


def test_tts_no_checkpoint_returns_503(client):
    r = client.post("/tts", json={"text": "hello"})
    assert r.status_code == 503


def test_tts_invalid_denoiser(client):
    r = client.post("/tts", json={"text": "hi", "denoiser_strength": 5.0})
    assert r.status_code == 422
