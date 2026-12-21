"""End-to-end tests for the CanineSense website, security controls, and inference."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image
from starlette.testclient import TestClient

import app as caninesense_app

client = TestClient(caninesense_app.app)
ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _reset_limits() -> None:
    caninesense_app.reset_rate_limits()


def test_homepage_renders_required_content_and_security_headers() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "Content-Security-Policy" in response.headers

    html = response.text
    expected = [
        "Understand the Expressions. Explore the Emotions.",
        "Emotion Detection",
        "How It Works",
        "Four Classification Categories",
        "Built on Experimentation. Evaluated Through Research.",
        "Prediction &amp; Attention Heatmap",
        "/static/images/examples/happy_dog.jpg",
        "/static/images/examples/angry_dog.jpg",
        "/static/images/examples/sad_dog.jpg",
        "/static/images/examples/relaxed_dog.jpg",
        "Upload a static dog photograph or choose an example below to run dog verification, top-two category estimates, a Grad-CAM++ attention heatmap, and a summary of where the model looked.",
        "/static/images/favicon.svg",
        'property="og:title"',
        "/privacy",
        "/terms",
        "mohitagarwal2021a@gmail.com",
        "Auto-analyze",
        "Do not use this to judge whether a dog is safe to approach or friendly.",
        "please don&rsquo;t upload photos of people",
        "18+",
        "btn-magnetic",
        "btn-progress",
        "squash-toggle",
        "search-expand",
        "liquid-heart-btn",
        "tilt-card",
        "origin-menu",
        "PolyForm Noncommercial 1.0.0",
    ]
    for snippet in expected:
        assert snippet in html, f"Missing expected content: {snippet}"

    # Verify hold-to-clear, Google Fonts, MIT license, and internal .pkl filenames were removed
    assert "Hold to Clear" not in html
    assert "btn-hold" not in html
    assert "fonts.googleapis.com" not in html
    assert "MIT License" not in html
    assert ".pkl" not in html


def test_legal_and_robots_routes() -> None:
    for path, title_text in [
        ("/privacy", "How CanineSense Handles Your Photos"),
        ("/terms", "Terms &amp; Experimental Scope"),
    ]:
        resp = client.get(path)
        assert resp.status_code == 200
        assert title_text in resp.text
        assert "MIT License" not in resp.text
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        if path == "/terms":
            assert "PolyForm Noncommercial License 1.0.0" in resp.text

    robots = client.get("/robots.txt")
    assert robots.status_code == 200
    assert "Allow: /" in robots.text


def test_health_reports_models_available() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["models_available"] is True


def test_predict_rejects_unsupported_and_corrupt_files() -> None:
    pdf_resp = client.post(
        "/api/predict",
        files={"file": ("notes.pdf", b"%PDF-1.4 sample", "application/pdf")},
    )
    assert pdf_resp.status_code == 415
    assert pdf_resp.json()["error"] == "unsupported_file"

    fake_png_resp = client.post(
        "/api/predict",
        files={"file": ("fake.png", b"not actually a png image", "image/png")},
    )
    assert fake_png_resp.status_code == 415
    assert fake_png_resp.json()["error"] == "unsupported_file"


def test_predict_rejects_oversized_upload_without_crashing(monkeypatch) -> None:
    monkeypatch.setattr(caninesense_app, "MAX_UPLOAD_BYTES", 100)
    resp = client.post(
        "/api/predict",
        files={"file": ("big.png", b"\x89PNG\r\n\x1a\n" + b"0" * 200, "image/png")},
    )
    assert resp.status_code == 413
    assert resp.json()["error"] == "file_too_large"


def test_predict_rejects_decompression_bomb(monkeypatch) -> None:
    def _raise_bomb(_raw_bytes: bytes):
        raise Image.DecompressionBombError("boom")

    monkeypatch.setattr(caninesense_app.Image, "open", _raise_bomb)
    resp = client.post(
        "/api/predict",
        files={"file": ("bomb.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 32, "image/png")},
    )
    assert resp.status_code == 413
    assert resp.json()["error"] == "file_too_large"


def test_predict_masks_internal_errors(monkeypatch) -> None:
    def _explode(_path: str):
        raise RuntimeError("/secret/local/path/model.pkl failure")

    monkeypatch.setattr(caninesense_app, "run_local_inference", _explode)
    sample_path = ROOT_DIR / "static" / "images" / "examples" / "happy_dog.jpg"
    with sample_path.open("rb") as f:
        resp = client.post(
            "/api/predict",
            files={"file": ("happy_dog.jpg", f.read(), "image/jpeg")},
        )
    assert resp.status_code == 500
    body = resp.json()
    assert body["error"] == "inference_failed"
    assert "/secret/local/path" not in body["message"]
    assert "RuntimeError" not in body["message"]


def test_predict_rate_limits_excessive_requests(monkeypatch) -> None:
    monkeypatch.setattr(caninesense_app, "RATE_LIMIT_MAX_REQUESTS", 2)
    for _ in range(2):
        r = client.post(
            "/api/predict",
            files={"file": ("bad.txt", b"hello", "text/plain")},
        )
        assert r.status_code == 415

    blocked = client.post(
        "/api/predict",
        files={"file": ("bad.txt", b"hello", "text/plain")},
    )
    assert blocked.status_code == 429
    assert blocked.json()["error"] == "rate_limited"
    assert "Retry-After" in blocked.headers


def test_predict_runs_real_inference_with_gradcam_and_attention_summary() -> None:
    sample_path = ROOT_DIR / "static" / "images" / "examples" / "happy_dog.jpg"
    assert sample_path.is_file()

    with sample_path.open("rb") as f:
        response = client.post(
            "/api/predict",
            files={"file": ("happy_dog.jpg", f.read(), "image/jpeg")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["is_dog"] is True
    assert len(data["top_predictions"]) == 2
    assert data["top_predictions"][0]["emotion"] == "Happy"
    assert data["top_predictions"][0]["confidence_pct"] > 50.0
    assert data["gradcam_image"].startswith("data:image/png;base64,")
    assert data["preprocessed_image"].startswith("data:image/png;base64,")
    assert isinstance(data["attention_summary"], str) and len(data["attention_summary"]) > 20
    assert len(data["attention_grid_pct"]) == 3
    assert all(len(row) == 3 for row in data["attention_grid_pct"])


def test_warmup_is_safe_without_modal() -> None:
    response = client.post("/api/warmup")
    assert response.status_code == 200
    assert response.json()["status"] == "warming"