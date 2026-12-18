"""Modal deployment entrypoint for CanineSense.

Serves the full Starlette frontend and live PyTorch/fastai/Grad-CAM++
inference pipeline as a serverless ASGI app that scales to zero when idle.

Deploy steps:
    1. pip install modal
    2. modal setup
    3. modal deploy modal_app.py
"""

from __future__ import annotations

import modal

APP_NAME = "CanineSense"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "starlette==1.10.0",
        "uvicorn==0.58.0",
        "jinja2==3.1.6",
        "python-multipart==0.0.36",
        "pillow==13.0.0",
        "numpy==2.4.6",
        "fastai==2.8.12",
        "timm==1.0.32",
        "grad-cam==1.5.7",
    )
    .add_local_file("app.py", remote_path="/app/app.py")
    .add_local_dir("src", remote_path="/app/src", ignore=["__pycache__"])
    .add_local_dir("models", remote_path="/app/models")
    .add_local_dir("templates", remote_path="/app/templates")
    .add_local_dir("static", remote_path="/app/static")
)

app = modal.App(APP_NAME)


@app.function(
    image=image,
    cpu=2.0,
    memory=3072,          # 3 GB RAM for PyTorch + both ConvNeXt-Tiny models
    max_containers=4,     # Cost protection: cap concurrent containers during traffic spikes
    scaledown_window=120, # Keep warm 2 min after last request, then scale to $0
    min_containers=0,
    timeout=120,
)
@modal.asgi_app()
def emotion():
    import os
    import sys

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    os.chdir("/app")

    # Preload both fastai learners during container startup so requests are fast
    from src.dog_or_not import _get_learner as load_dog_gate
    from src.emotion import _get_learner as load_emotion_model

    load_dog_gate()
    load_emotion_model()

    from app import app as web_app

    return web_app
