"""CanineSense Python web application.

Serves the CanineSense pet-friendly frontend and runs real-time inference
using the local PyTorch / fastai two-stage pipeline (dog verification gate ->
ConvNeXt-Tiny emotion classifier -> Grad-CAM++ attention heatmap).
"""

from __future__ import annotations

import base64
import io
import logging
import os
import tempfile
import threading
import time
import warnings
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from PIL import Image, UnidentifiedImageError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates

warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("caninesense")

# Guard against decompression bombs while supporting standard camera photos.
Image.MAX_IMAGE_PIXELS = 25_000_000

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
MODELS_DIR = BASE_DIR / "models"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
READ_CHUNK_BYTES = 64 * 1024

RATE_LIMIT_MAX_REQUESTS = int(os.environ.get("CANINESENSE_RATE_LIMIT", "15"))
RATE_LIMIT_WINDOW_SECONDS = int(os.environ.get("CANINESENSE_RATE_WINDOW", "60"))

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "img-src 'self' data: blob: https://*.google-analytics.com https://*.googletagmanager.com; "
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self' https://www.googletagmanager.com; "
    "font-src 'self'; "
    "connect-src 'self' https://*.google-analytics.com https://*.analytics.google.com https://*.googletagmanager.com; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
_INFERENCE_LOCK = threading.Lock()
_RATE_LIMIT_LOCK = threading.Lock()
_RATE_LIMIT_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach baseline security headers to all HTTP responses."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers.setdefault("Cache-Control", "public, max-age=86400")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        return response


def _get_client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for", "").strip()
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def check_rate_limit(client_ip: str, now: float | None = None) -> int | None:
    """Sliding-window per-IP rate limit. Returns retry-after seconds if blocked."""
    current = time.monotonic() if now is None else now
    cutoff = current - RATE_LIMIT_WINDOW_SECONDS

    with _RATE_LIMIT_LOCK:
        bucket = _RATE_LIMIT_BUCKETS[client_ip]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_MAX_REQUESTS:
            retry_after = max(1, int(RATE_LIMIT_WINDOW_SECONDS - (current - bucket[0])) + 1)
            return retry_after
        bucket.append(current)
    return None


def reset_rate_limits() -> None:
    """Clear stored per-IP rate-limit buckets (used by tests)."""
    with _RATE_LIMIT_LOCK:
        _RATE_LIMIT_BUCKETS.clear()


def _encode_rgb_png_data_uri(rgb_array: np.ndarray) -> str:
    """Encode an HxWx3 uint8 RGB numpy array as a PNG data URI."""
    img = Image.fromarray(rgb_array.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _encode_padded_original_data_uri(image_path: str) -> str:
    """Encode the 400x400 reflect-padded input image so it aligns 1:1 with Grad-CAM++."""
    from src.preprocessing import pad_to_square_resize

    with Image.open(image_path) as im:
        padded = pad_to_square_resize(im.convert("RGB"))
        buf = io.BytesIO()
        padded.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"


def run_local_inference(image_path: str) -> dict[str, Any]:
    """Run the two-stage CanineSense pipeline thread-safely and format API JSON."""
    from src.pipeline import predict

    with _INFERENCE_LOCK:
        raw = predict(image_path, explain=True)

    if not raw.get("is_dog", False):
        dog_conf = round(float(raw.get("confidence", 0.0)), 1)
        return {
            "is_dog": False,
            "label": str(raw.get("label", "not_dog")),
            "dog_confidence": dog_conf,
            "top_predictions": [],
            "gradcam_image": None,
            "preprocessed_image": None,
            "attention_grid_pct": None,
            "attention_summary": None,
            "message": (
                f"No dog was detected in this image ({dog_conf:.1f}% confidence). "
                "Emotion classification was skipped."
            ),
        }

    probs: dict[str, float] = raw.get("probs", {})
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_two = [
        {
            "emotion": label.capitalize(),
            "slug": label.lower(),
            "confidence": round(float(pct) / 100.0, 4),
            "confidence_pct": round(float(pct), 1),
        }
        for label, pct in ranked[:2]
    ]

    all_scores = {label.lower(): round(float(pct), 1) for label, pct in ranked}

    gradcam_vis = raw.get("gradcam_visualization")
    gradcam_uri = _encode_rgb_png_data_uri(gradcam_vis) if gradcam_vis is not None else None
    preprocessed_uri = _encode_padded_original_data_uri(image_path)

    grid = raw.get("attention_grid_pct")
    grid_list = (
        [[round(float(val), 1) for val in row] for row in grid.tolist()]
        if grid is not None
        else None
    )

    top_emotion = top_two[0]["emotion"] if top_two else str(raw.get("emotion", "")).capitalize()
    return {
        "is_dog": True,
        "top_predictions": top_two,
        "all_scores": all_scores,
        "gradcam_image": gradcam_uri,
        "preprocessed_image": preprocessed_uri,
        "attention_grid_pct": grid_list,
        "attention_summary": raw.get("explanation"),
        "message": f"Dog verified. Top predicted class: {top_emotion}.",
    }

# Replaced by modal_app.py in the deployed UI container. In local runs and in
# tests they stay None, so everything runs in-process exactly as before.
INFERENCE_RUNNER = None   # callable(image_path) -> dict
WARMUP_HOOK = None        # callable() -> None


def _dispatch_inference(image_path: str) -> dict[str, Any]:
    """Send the image to the remote runner if one is installed, else run locally."""
    runner = INFERENCE_RUNNER if INFERENCE_RUNNER is not None else run_local_inference
    return runner(image_path)

PROJECT_CONTEXT: dict[str, Any] = {
    "brand": "CanineSense",
    "subtitle": "Explainable Dog Emotion Classification",
    "owner_name": "Mohit Agarwal",
    "contact_email": "mohitagarwal2021a@gmail.com",
    "central_message": (
        "Making canine emotion recognition more interpretable through deep "
        "learning and explainable AI."
    ),
    "disclaimer": (
        "CanineSense is not fully accurate. Predictions are estimates and "
        "should not replace advice from a veterinarian or behaviour specialist."
    ),
    "safety_warning": (
        "Do not use this to judge whether a dog is safe to approach or friendly. "
        "The model always picks from four categories only (Happy, Angry, Sad, Relaxed), "
        "even when a dog's real state is fear, anxiety, pain, or something else."
    ),
    "github_url": "https://github.com/MohitAgarwal17/CanineSense",
    "technologies": [
        "Python",
        "PyTorch",
        "fastai",
        "ConvNeXt-Tiny",
        "Grad-CAM++",
        "Starlette",
    ],
    "metrics": [
        {
            "label": "Emotion accuracy (no TTA)",
            "value": "92.75%",
            "detail": "550 of 593 test images",
        },
        {
            "label": "Emotion accuracy (with TTA)",
            "value": "94%",
            "detail": "Same test set, with TTA",
        },
        {
            "label": "Weighted F1 (with TTA)",
            "value": "0.94",
            "detail": "Across all 4 classes",
        },
        {
            "label": "Dog verification gate",
            "value": "99.86%",
            "detail": "5,018 of 5,025 test images",
        },
    ],
    "emotion_categories": [
        {
            "name": "Happy",
            "slug": "happy",
            "color": "#D48822",
            "tint": "#FDF3E1",
            "image": "/static/images/examples/happy_dog.jpg?v=2",
            "filename": "happy_dog.jpg",
            "alt": "Yellow Labrador Retriever example photograph for Happy expression.",
            "cue": "Open mouth, relaxed tongue, and soft bright eyes commonly grouped as happy in static portraits.",
            "count": 992,
        },
        {
            "name": "Angry",
            "slug": "angry",
            "color": "#B84A39",
            "tint": "#FAEBE8",
            "image": "/static/images/examples/angry_dog.jpg?v=2",
            "filename": "angry_dog.jpg",
            "alt": "Miniature Pinscher baring teeth example photograph for Angry expression.",
            "cue": "Bared teeth, tensed muzzle, and wide watchful eyes associated with defensive displays.",
            "count": 981,
        },
        {
            "name": "Sad",
            "slug": "sad",
            "color": "#526F8E",
            "tint": "#EBF1F6",
            "image": "/static/images/examples/sad_dog.jpg?v=2",
            "filename": "sad_dog.jpg",
            "alt": "Pug with furrowed brow and downturned expression example photograph for Sad expression.",
            "cue": "Lowered head posture, furrowed inner brow, and downcast eyes.",
            "count": 984,
        },
        {
            "name": "Relaxed",
            "slug": "relaxed",
            "color": "#4B7A63",
            "tint": "#E8F2EC",
            "image": "/static/images/examples/relaxed_dog.jpg?v=2",
            "filename": "relaxed_dog.jpg",
            "alt": "Collie resting calmly with closed eyes example photograph for Relaxed expression.",
            "cue": "Softly closed or half-lidded eyes and neutral facial posture with no sharp tension.",
            "count": 991,
        },
    ],
}


def validate_upload_metadata(
    filename: str | None,
    content_type: str | None,
    declared_size: int | None,
) -> tuple[str | None, int]:
    """Validate upload metadata and declared size before buffering bytes."""
    ext = Path(filename or "").suffix.lower()
    mime = (content_type or "").lower()

    if ext not in ALLOWED_EXTENSIONS and mime not in ALLOWED_CONTENT_TYPES:
        return (
            "Unsupported file format. Please upload a static JPG, PNG, or WEBP image.",
            415,
        )
    if ext and ext not in ALLOWED_EXTENSIONS:
        return (
            f"Unsupported file extension '{ext}'. Accepted formats are JPG, PNG, and WEBP.",
            415,
        )
    if declared_size is not None:
        if declared_size <= 0:
            return ("The uploaded file appears to be empty.", 400)
        if declared_size > MAX_UPLOAD_BYTES:
            return ("File exceeds the 10 MB upload limit.", 413)
    return (None, 200)


async def read_upload_bounded(upload: Any, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes | None:
    """Read uploaded file in chunks up to max_bytes; returns None if exceeded."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def decode_and_verify_image(raw_bytes: bytes) -> tuple[str | None, int, str | None]:
    """Verify image integrity and format with Pillow before inference.

    Returns (error_message, status_code, canonical_extension).
    """
    if not raw_bytes:
        return ("The uploaded file appears to be empty.", 400, None)

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            fmt = (im.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                return (
                    "Unsupported or unrecognized image content. Please upload a valid JPG, PNG, or WEBP photo.",
                    415,
                    None,
                )
            im.verify()

        # Re-open after verify() to force pixel decoding and catch truncated streams/bombs.
        with Image.open(io.BytesIO(raw_bytes)) as im_full:
            im_full.load()
            ext_map = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
            return (None, 200, ext_map[fmt])
    except Image.DecompressionBombError:
        return (
            "Image resolution is too large to process safely. Please resize it and try again.",
            413,
            None,
        )
    except (UnidentifiedImageError, OSError, ValueError):
        return (
            "This file could not be decoded as a valid JPG, PNG, or WEBP image.",
            415,
            None,
        )


def _models_available() -> bool:
    if INFERENCE_RUNNER is not None:
        return True  # the UI container has no .pkl files; inference lives elsewhere
    return (
        (MODELS_DIR / "dog_or_not_convnext_tiny.pkl").is_file()
        and (MODELS_DIR / "emotion_convnext_tiny_94f1_tta.pkl").is_file()
    )


async def homepage(request: Request) -> HTMLResponse:
    """Render the main CanineSense frontend page."""
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            **PROJECT_CONTEXT,
            "models_ready": _models_available(),
        },
    )


async def privacy_page(request: Request) -> HTMLResponse:
    """Render the one-screen Privacy Notice."""
    return templates.TemplateResponse(request, "privacy.html", PROJECT_CONTEXT)


async def terms_page(request: Request) -> HTMLResponse:
    """Render the one-screen Terms of Use."""
    return templates.TemplateResponse(request, "terms.html", PROJECT_CONTEXT)


async def health(request: Request) -> JSONResponse:
    """Return service health and local model availability."""
    return JSONResponse(
        {
            "status": "ok",
            "frontend": "python-starlette",
            "models_available": _models_available(),
        }
    )


async def robots(request: Request) -> PlainTextResponse:
    """Serve robots.txt rules."""
    return PlainTextResponse("User-agent: *\nAllow: /\n")


async def predict_endpoint(request: Request) -> JSONResponse:
    """Validate uploaded image, enforce rate limits, and run inference."""
    client_ip = _get_client_ip(request)
    retry_after = check_rate_limit(client_ip)
    if retry_after is not None:
        return JSONResponse(
            {
                "error": "rate_limited",
                "message": "Too many analysis requests from your network. Please wait a minute and try again.",
            },
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )

    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type.lower():
        return JSONResponse(
            {
                "error": "invalid_request",
                "message": "Expected multipart/form-data containing an image file.",
            },
            status_code=400,
        )

    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse(
            {
                "error": "missing_file",
                "message": "No image file was provided under the 'file' field.",
            },
            status_code=400,
        )

    filename = getattr(upload, "filename", None)
    upload_mime = getattr(upload, "content_type", None)
    declared_size = getattr(upload, "size", None)

    meta_err, meta_status = validate_upload_metadata(filename, upload_mime, declared_size)
    if meta_err:
        err_code = "file_too_large" if meta_status == 413 else "unsupported_file"
        return JSONResponse({"error": err_code, "message": meta_err}, status_code=meta_status)

    raw_bytes = await read_upload_bounded(upload, MAX_UPLOAD_BYTES)
    if raw_bytes is None:
        return JSONResponse(
            {"error": "file_too_large", "message": "File exceeds the 10 MB upload limit."},
            status_code=413,
        )

    img_err, img_status, canonical_ext = decode_and_verify_image(raw_bytes)
    if img_err:
        err_code = "file_too_large" if img_status == 413 else "unsupported_file"
        return JSONResponse({"error": err_code, "message": img_err}, status_code=img_status)

    if not _models_available():
        return JSONResponse(
            {
                "error": "models_missing",
                "message": "Inference models are temporarily unavailable.",
            },
            status_code=503,
        )

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=canonical_ext or ".png") as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        result = await run_in_threadpool(_dispatch_inference, tmp_path)
        return JSONResponse(result, status_code=200)
    except Exception:
        logger.exception("Inference failed for uploaded image")
        return JSONResponse(
            {
                "error": "inference_failed",
                "message": "Unable to process this image right now. Please try another photo or try again shortly.",
            },
            status_code=500,
        )
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)

async def warmup(request: Request) -> JSONResponse:
    """Wake the inference container in the background (no-op when running locally)."""
    client_ip = _get_client_ip(request)
    if check_rate_limit(f"warmup:{client_ip}") is not None:
        return JSONResponse({"status": "rate_limited"}, status_code=429)
    if WARMUP_HOOK is not None:
        try:
            await run_in_threadpool(WARMUP_HOOK)
        except Exception:
            logger.exception("Warm-up request failed")
    return JSONResponse({"status": "warming"})

routes = [
    Route("/", endpoint=homepage, methods=["GET"]),
    Route("/privacy", endpoint=privacy_page, methods=["GET"]),
    Route("/terms", endpoint=terms_page, methods=["GET"]),
    Route("/health", endpoint=health, methods=["GET"]),
    Route("/robots.txt", endpoint=robots, methods=["GET"]),
    Route("/api/predict", endpoint=predict_endpoint, methods=["POST"]),
    Route("/api/warmup", endpoint=warmup, methods=["POST"]),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(SecurityHeadersMiddleware)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)
