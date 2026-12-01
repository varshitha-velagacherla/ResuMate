"""Tests for the backend health endpoint and config placeholder detection."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import is_placeholder_key
from app.main import app


def test_placeholder_detection() -> None:
    assert is_placeholder_key("") is True
    assert is_placeholder_key(None) is True
    assert is_placeholder_key("REPLACE_WITH_YOUR_GEMINI_API_KEY") is True
    assert is_placeholder_key("YOUR_KEY_HERE") is True
    assert is_placeholder_key("TEST_DUMMY_API_KEY_FOR_UNIT_TEST") is False


def test_health_endpoint_hides_secret(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "TEST_DUMMY_SECRET_SHOULD_NOT_LEAK")
    client = TestClient(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["api_key_configured"] is True
    assert body["text_model"] == "gemini-3.5-flash-lite"
    assert body["embedding_model"] == "gemini-embedding-2"
    assert "TEST_DUMMY_SECRET_SHOULD_NOT_LEAK" not in response.text
    assert "gemini_api_key" not in response.text.lower()


def test_health_endpoint_warns_on_placeholder(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "REPLACE_WITH_YOUR_GEMINI_API_KEY")
    client = TestClient(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["api_key_configured"] is False
    assert body["message"]
