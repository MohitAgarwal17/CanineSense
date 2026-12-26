# CanineSense — Explainable Dog Emotion Classification

**Live demo:** [https://mohit17--caninesense-emotion.us-east.modal.run/](https://mohit17--caninesense-emotion.us-east.modal.run/)

*(The demo runs on serverless containers. The web page loads independently of the inference models. The inference container starts only when a prediction is requested. After a period of inactivity, it scales down, so the first analysis after a quiet period may take a few extra seconds while the container starts and loads the models.)*

CanineSense is a two-stage computer vision pipeline. It first checks whether an image contains a dog, then classifies the dog's facial expression (angry / happy / relaxed / sad), and finally shows where the model looked using Grad-CAM++ attention heatmaps.

**Pipeline:**
`image → reflect-pad to 400×400 → dog-or-not gate → emotion classifier (top 2) → Grad-CAM++ heatmap + 3×3 attention summary`

> **Important:** CanineSense is an experimental research project and is not fully accurate. Predictions are estimates from static photos. They do **not** prove a dog's internal emotional state, must not replace advice from a veterinarian or behaviour specialist, and must **never** be used to decide whether a dog is safe to approach.

## Results

| Model | Architecture | Metric | Score |
| ----- | ------------ | ------ | ----- |
| Dog-or-Not gate | ConvNeXt-Tiny (fastai + timm) | Test accuracy | 99.86% (5,018 of 5,025 images) |
| Emotion classifier | ConvNeXt-Tiny (fastai + timm), two-phase fine-tune | Test accuracy, no TTA | 92.75% (550 of 593 images) |
| Emotion classifier | Same, with test-time augmentation (TTA) | Test accuracy / weighted F1 (4 classes) | 94% / 0.94 |

All figures come from a single held-out test split of each dataset. Real-world photos (different lighting, breeds, crops, or mixed expressions) may perform noticeably worse. See the notebooks for the exact training and evaluation protocol.

Both models are trained with fastai's `vision_learner` on timm's `convnext_tiny` using `fp16`. The emotion model also uses label smoothing and a frozen-then-unfrozen two-phase fine-tuning schedule.

## Datasets

- **Dog vs Not-Dog** (25,124 images): [danielshanbalico/dog-vs-not-dog](https://www.kaggle.com/datasets/danielshanbalico/dog-vs-not-dog) on Kaggle. Trains the gate that rejects non-dog uploads. See the dataset page for its license.
- **Dog Emotion (cleaned)** (3,948 images: angry 981, happy 992, relaxed 991, sad 984): [mohitagarwal17/dog-emotion-datasetcleaned-version](https://www.kaggle.com/datasets/mohitagarwal17/dog-emotion-datasetcleaned-version) on Kaggle, curated and maintained by the author.

## Explainability

Emotion predictions are explained with **Grad-CAM++**, targeting the last block of the final ConvNeXt stage. The heatmap is also summarised by bucketing attention into a 3×3 spatial grid, for example "mostly the centre (nose/mouth) region". A heatmap shows where the model looked, not why it made its decision.

## Web app

The app is built with Starlette and Jinja2.

- Upload a JPG, PNG, or WEBP photo (up to 10 MB), or click one of the example images.
- See the dog-verification result, the top two predicted expressions with confidence scores, the Grad-CAM++ overlay, and the 3×3 attention summary.
- Upload checks, rate limiting, and security headers are implemented in `app.py`.
- The lightweight web function handles page requests and upload validation independently of the inference container.
- The inference container starts on demand when a valid prediction request reaches `/api/predict`. Visiting the homepage or browsing the website does not start the inference container.

### Privacy and limitations

- Uploads are written to a temporary file for inference and deleted immediately afterwards. The app does not store images.
- Please do not upload photos of people.
- The model chooses among four classes only, so any dog photo gets one of them even when the real state is something else (for example fear or anxiety).
- The live site has a [Privacy Notice](https://mohit17--caninesense-emotion.us-east.modal.run/privacy) and [Terms of Use](https://mohit17--caninesense-emotion.us-east.modal.run/terms).

## Repository structure

```text
app.py                Starlette web app (routes, upload validation, /api/predict)
modal_app.py          Modal entrypoint: light web function + heavy inference class
Dockerfile            Container build (port 7860)
requirements.txt      Pinned runtime dependencies
requirements-dev.txt  Test dependencies
pytest.ini            Pytest testpaths configuration
test_setup.py         Quick CLI pipeline check script
LICENSE.md            PolyForm Noncommercial License 1.0.0
notebooks/            Training and Grad-CAM++ notebooks (source of truth for how the models were trained)
src/                  Inference pipeline: dog gate, emotion classifier, Grad-CAM++, preprocessing, model loading
templates/            Jinja2 pages: index, privacy, terms
static/               CSS, JavaScript, and images (including example photos)
tests/                Automated pytest suite
models/               NOT committed: place the .pkl files here (see below)
```

## Setup

Use **Python 3.11** everywhere (local virtual environment, [Dockerfile](Dockerfile), and [modal_app.py](modal_app.py)). Dependencies are pinned to a tested Python 3.11 configuration.

```bash
git clone https://github.com/MohitAgarwal17/CanineSense.git
cd CanineSense
```

### Create and activate a virtual environment

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

**Windows / Linux (CPU-only PyTorch to avoid multi-GB CUDA downloads)**

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

**macOS**

Skip the CPU-only PyTorch installation command above and run:

```bash
python -m pip install -r requirements.txt
```

### Model weights

The weights are not stored in the git history. Download `dog_or_not_convnext_tiny.pkl` and `emotion_convnext_tiny_94f1_tta.pkl` from the [latest GitHub Release](https://github.com/MohitAgarwal17/CanineSense/releases) and put both in the `models/` folder.

> **Security note:** `.pkl` files can execute code when loaded. Only use weights from this repository's official Release.

## Run locally

```bash
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Set the `PORT` environment variable to use another port.

Quick CLI check of the pipeline: `python test_setup.py path/to/dog.jpg`

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

Some tests run live inference and need the model files in `models/`.

## Deployment

**Modal (serverless):** `modal_app.py` defines two separate components:

- **Web function:** A lightweight function (0.25 CPU, 512 MiB, no PyTorch) that serves pages, static files, and validates uploads. It has `min_containers=1` to keep at least one web container available for responsive page loading.
- **Inference class:** A separate function (1.5 CPU, 2.5 GiB) that loads both models once per container startup and runs predictions. It starts on demand when a valid prediction request is dispatched through `/api/predict`. It has no minimum containers configured, allowing it to scale down to zero when idle.

The inference class uses a 120-second scaledown window, meaning it can remain warm for two minutes after its last call before scaling down. Subsequent predictions during that period can reuse the existing container.

Invalid uploads are rejected by the lightweight web function without starting the inference container. Visiting the homepage, browsing the website, or uploading an image without requesting analysis does not start inference.

Check Modal's current pricing and set a spend limit in your workspace billing settings.

```bash
pip install modal
modal setup
modal deploy modal_app.py
```

**Docker:** Put the model files in `models/` first, because the build copies them into the image.

```bash
docker build -t caninesense .
docker run -p 7860:7860 caninesense
```

## License

This project is licensed under the **PolyForm Noncommercial License 1.0.0**. See [LICENSE.md](LICENSE.md) for the full text.

You are free to use, modify, and share this software for personal projects, research, education, and other noncommercial purposes. **Commercial use is not permitted** without a separate license.

For commercial licensing, contact: mohitagarwal2021a@gmail.com

### Third-party assets and licensing

The PolyForm Noncommercial License 1.0.0 applies only to the original source code in this repository. Third-party datasets, pretrained model components, dependencies, and example images remain subject to their respective licences and terms.

- **Dog vs Not-Dog dataset:** [Kaggle dataset](https://www.kaggle.com/datasets/danielshanbalico/dog-vs-not-dog). Refer to the original dataset page for licensing and attribution requirements.
- **Dog Emotion dataset:** [Kaggle dataset](https://www.kaggle.com/datasets/mohitagarwal17/dog-emotion-datasetcleaned-version). Refer to the dataset page for its applicable terms.
- **Pretrained model components:** ConvNeXt-Tiny and associated pretrained weights are subject to their respective upstream licences.
- **Dependencies:** Each third-party package retains its own licence.
- **Released model weights:** The trained model files distributed through GitHub Releases should not be assumed to have independent commercial-use permissions. Contact the repository owner for clarification or commercial licensing.

## Acknowledgements

- [fastai](https://github.com/fastai/fastai) and [timm](https://github.com/huggingface/pytorch-image-models) for the ConvNeXt-Tiny backbone and training loop.
- [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam) for the Grad-CAM++ implementation.
- [Starlette](https://www.starlette.io/) for the web framework and [Modal](https://modal.com/) for serverless hosting.