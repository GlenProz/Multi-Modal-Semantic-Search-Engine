"""Tests for FastAPI endpoints, input parameter validations, error hygiene, and rate limits."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import multimodal_search.api.app as app_mod
from multimodal_search.api.app import app, reset_rate_limiter


@pytest.fixture(autouse=True)
def _clean_limiter() -> None:
    reset_rate_limiter()
    yield
    reset_rate_limiter()


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health_endpoint_and_security_headers(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert "text_count" in data
    assert "image_count" in data
    assert "dino_count" in data
    assert res.headers.get("x-content-type-options") == "nosniff"
    assert res.headers.get("x-frame-options") == "DENY"
    assert res.headers.get("referrer-policy") == "strict-origin-when-cross-origin"


def test_search_text_validation_and_char_cap(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Empty, whitespace-only, and control-char-only queries should fail
    assert client.get("/search/text?q=").status_code == 422
    assert client.get("/search/text?q=%20%20%09").status_code == 422
    assert client.get("/search/text?q=%00%0a%0d").status_code == 422

    # >300 chars should fail
    assert client.get(f"/search/text?q={'a' * 301}").status_code == 422

    # Exactly 300 chars should succeed and normalize control chars
    monkeypatch.setattr(app_mod, "text_search", lambda q, k=10: [{"objectid": "1", "score": 0.9}])
    ok_300 = client.get(f"/search/text?q={'a' * 300}")
    assert ok_300.status_code == 200
    assert len(ok_300.json()["query"]) == 300

    # k out of bounds (k < 1 or k > 100)
    assert client.get("/search/text?q=landscape&k=0").status_code == 422
    assert client.get("/search/text?q=landscape&k=101").status_code == 422


def test_search_images_and_hybrid_movement_allowlist(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert client.get("/search/images?q=").status_code == 422
    assert client.get("/search/images?q=portrait&k=-5").status_code == 422

    # Unknown movement filter must be rejected before hitting vector store
    bad_mv_img = client.get("/search/images?q=portrait&movements=baroque,sql_inject")
    assert bad_mv_img.status_code == 422
    bad_mv_hyb = client.get("/search/hybrid?q=portrait&movements=__proto__")
    assert bad_mv_hyb.status_code == 422

    # Valid movements are deduplicated, lowercased, and sorted
    captured: dict = {}

    def fake_hybrid_search(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(app_mod, "hybrid_search", fake_hybrid_search)
    ok = client.get("/search/hybrid?q=misty%09morning&movements=Realism,baroque,realism")
    assert ok.status_code == 200
    assert captured["query"] == "misty morning"
    assert captured["movements"] == ["baroque", "realism"]


def test_search_visual_uuid_and_non_leaky_errors(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Empty, non-UUID, path traversal, and k=0 must fail with 422
    assert client.get("/search/visual?id=").status_code == 422
    assert client.get("/search/visual?id=some-id&k=0").status_code == 422
    assert client.get("/search/visual?id=not-a-valid-uuid").status_code == 422
    assert client.get("/search/visual?id=../../../../etc/passwd").status_code == 422

    # Unknown valid UUID returns generic 404 without reflecting user input
    fake_coll = MagicMock()
    fake_coll.get.return_value = {"ids": [], "embeddings": [], "metadatas": []}
    monkeypatch.setattr(app_mod, "get_collection", lambda name="nga_artworks": fake_coll)

    missing_uuid = "11111111-2222-3333-4444-555555555555"
    r_404 = client.get(f"/search/visual?id={missing_uuid}")
    assert r_404.status_code == 404
    assert missing_uuid not in r_404.text

    # Internal exception logs server-side and never leaks raw exception strings
    def boom(**_kwargs):
        raise RuntimeError("SENSITIVE_INTERNAL_TRACE_PATH:/secret/chroma.sqlite3")

    fake_coll.get.side_effect = boom
    r_500 = client.get(f"/search/visual?id={missing_uuid}")
    assert r_500.status_code == 500
    assert "SENSITIVE_INTERNAL_TRACE_PATH" not in r_500.text
    assert r_500.json()["detail"] == "Failed to retrieve seed artwork."


def test_sliding_window_rate_limit_and_xff_anti_spoof(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_mod, "RATE_LIMIT_MAX_REQUESTS", 3)
    monkeypatch.setattr(app_mod, "text_search", lambda q, k=10: [])

    # Rotating fake leftmost X-Forwarded-For prefixes must NOT bypass per-peer limit
    for i in range(3):
        r = client.get(
            "/search/text?q=storm",
            headers={"X-Forwarded-For": f"198.51.100.{i}, 203.0.113.42"},
        )
        assert r.status_code == 200

    blocked = client.get(
        "/search/text?q=storm",
        headers={"X-Forwarded-For": "198.51.100.99, 203.0.113.42"},
    )
    assert blocked.status_code == 429
    assert blocked.headers.get("retry-after") == "60"

    # Health endpoint remains unthrottled for probes
    assert client.get("/health").status_code == 200
