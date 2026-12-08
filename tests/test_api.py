"""FastAPI contract tests for health, sample discovery, boundary validation, and security."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import app


client = TestClient(app)


def test_health_and_samples_endpoints():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"

    rs = client.get("/api/samples")
    assert rs.status_code == 200
    assert "samples" in rs.json()


def test_upload_rejects_invalid_manifest_cleanly():
    files = {
        "real": ("r.jpg", b"not_an_image", "image/jpeg"),
        "cad": ("c.png", b"not_an_image", "image/png"),
        "mask": ("m.png", b"not_an_image", "image/png"),
        "manifest": ("j.json", b"{}", "application/json"),
    }
    res = client.post("/api/inspect/upload", files=files)
    assert res.status_code == 422
    assert res.json()["detail"]["code"] == "VALIDATION_ERROR"


def test_output_path_traversal_blocked():
    res = client.get("/api/outputs/../../app.py")
    assert res.status_code == 404
