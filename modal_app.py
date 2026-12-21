"""Modal deployment entrypoint for CanineSense.

Two serverless pieces:
  * emotion()          light ASGI app: pages, static files, upload validation
  * Inference (class)  heavy PyTorch/fastai/Grad-CAM++ pipeline, models loaded once per container

Deploy:  modal deploy modal_app.py
Test:    modal serve modal_app.py
"""

from __future__ import annotations

import modal

APP_NAME = "CanineSense"

# ---------------------------------------------------------------- images
# Light image: no torch. Everything app.py imports at module top level.
ui_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "starlette==1.10.0",
        "uvicorn==0.58.0",
        "jinja2==3.1.6",
        "python-multipart==0.0.36",
        "pillow==13.0.0",
        "numpy==2.4.6",
    )
    .add_local_file("app.py", remote_path="/app/app.py")
    .add_local_dir("templates", remote_path="/app/templates")
    .add_local_dir("static", remote_path="/app/static")
)

# Heavy image: your existing image, unchanged. It already contains app.py
# (needed for run_local_inference), src/, models/, templates/ and static/.
inference_image = (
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


# ------------------------------------------------------- heavy: inference
@app.cls(
    image=inference_image,
    cpu=1.5,
    memory=2560,          # 2.5 GiB; raise to 3072 if the peak-memory print says so
    max_containers=3,     # cost cap during spikes
    scaledown_window=120, # stay warm 2 min after the last call, then scale to $0
    timeout=120,
)
class Inference:
    @modal.enter()
    def load(self):
        """Runs once when a container boots, before it receives any call."""
        import os
        import sys

        if "/app" not in sys.path:
            sys.path.insert(0, "/app")
        os.chdir("/app")

        from src.dog_or_not import _get_learner as load_dog_gate
        from src.emotion import _get_learner as load_emotion_model

        load_dog_gate()
        load_emotion_model()

    @modal.method()
    def ping(self) -> str:
        """Does nothing; calling it just forces the container to boot."""
        return "warm"

    @modal.method()
    def predict(self, raw_bytes: bytes, suffix: str) -> dict:
        """Receive the verified image bytes, run the pipeline, return the API dict."""
        import tempfile
        from pathlib import Path
        from app import run_local_inference

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".png") as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        try:
            result = run_local_inference(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        return result


# ------------------------------------------------------------ light: web UI
@app.function(
    image=ui_image,
    cpu=0.25,
    memory=512,
    min_containers=1,
    max_containers=3,
    scaledown_window=120,
    timeout=180,          # must outlast a cold inference boot plus a prediction
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def emotion():
    import os
    import sys
    from pathlib import Path

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    os.chdir("/app")

    import app as web_module

    def remote_runner(image_path: str) -> dict:
        path = Path(image_path)
        return Inference().predict.remote(path.read_bytes(), path.suffix)

    def warmup_hook() -> None:
        Inference().ping.spawn()

    web_module.INFERENCE_RUNNER = remote_runner
    web_module.WARMUP_HOOK = warmup_hook
    return web_module.app