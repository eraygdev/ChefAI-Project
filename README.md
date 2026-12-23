# ChefAI

ChefAI is an end-to-end MLOps food recognition and allergen warning system.
Users upload a food image, and the system predicts the dish class, checks it
against user-defined allergens, and returns potential risk warnings.

The project covers the full MLOps lifecycle: environment setup, data
cleaning and versioning, model training and tuning, API deployment, and
service monitoring.

## Architecture Overview

| Layer | Technology |
| --- | --- |
| Deep Learning | PyTorch, torchvision, timm (`tf_efficientnetv2_b0.in1k` production champion; multi-backbone via `--model-name`) |
| Dataset | 30 curated Turkish food classes (6,000 images: 1,500 train / 1,500 val / 3,000 test) |
| Data Pipeline | OpenCV, Pillow, icrawler, DVC |
| Experiment Tracking | MLflow, PostgreSQL, MinIO (S3-compatible storage) |
| Hyperparameter Tuning | Optuna (`MedianPruner`) |
| Explainability | GradCAM attribution heatmaps |
| API Serving | FastAPI, Gunicorn, Uvicorn, Pydantic (CORS-enabled, 100% offline CPU inference) |
| Monitoring | Prometheus, Grafana (`prometheus-fastapi-instrumentator`) |
| Code Quality & CI | Poetry, Ruff, Mypy, Pytest, pre-commit, GitHub Actions |

## Production Model Benchmark

See [docs/model_comparison.md](docs/model_comparison.md) for the full apples-to-apples benchmark comparing EfficientNetV2-B0 against ResNet-50 on the 30-class test split:

- **Production Champion:** `tf_efficientnetv2_b0.in1k` — **88.57%** 4-view TTA test accuracy (`0.8858` Macro F1, `0.5644` test NLL), `5.90M` parameters (`22.87 MB` checkpoint), and **`23.02 ms`** single-image CPU inference latency (~4x faster and ~4x smaller than ResNet-50).

## Key Technical Features

- **Dynamic Class Discovery:** Classes are automatically discovered from
  subdirectories under `data/raw/`, allowing the dataset to scale or change
  without hardcoding class lists.
- **Configurable Training Engine:** Supports configurable batch size, gradient
  accumulation, AMP mixed precision, Label Smoothing, AdamW, Cosine / Warmup
  LR schedules, MixUp/CutMix, EMA, SWA, and early stopping.
- **Evaluation & Explainability:** Includes 4-view Test-Time Augmentation
  (TTA), per-class classification metrics, confusion matrix export, and
  GradCAM visualizations.
- **Standalone API Container:** Uses a lightweight CPU-only PyTorch Docker
  image for inference without external base-image dependencies.

## Prerequisites

- Python `3.12` (`>=3.12,<3.13`)
- Poetry `2.x`
- Docker and Docker Compose

## Installation

```bash
poetry install
poetry run pre-commit install
```

## Project Structure

```text
MLOps_Project/
├── .github/workflows/    CI pipeline (lint, typecheck, test, docker build)
├── data/                 Data directories (raw, processed, staging folders)
├── docker/               Standalone API Dockerfile and Docker Compose stack
├── docs/                 Pipeline documentation
├── models/               Saved checkpoints, plots, and hyperparameter reports
├── monitoring/           Prometheus scrape configuration
├── scripts/              Helper inspection and metadata scripts
├── src/
│   ├── utils.py          Shared paths, file discovery, size, and safe move/copy helpers
│   ├── data/             Numbered data pipeline scripts (01-11)
│   ├── models/           Core modules (config, dataset, model, engine) and scripts (20-23)
│   └── api/              FastAPI service (prediction, allergen check, metrics)
├── tests/                Pytest test suite
├── Makefile              Common setup, data, training, and lint commands
└── pyproject.toml        Dependencies and tool configuration
```

## Docker Services

All compose commands can be run from the `docker/` directory.

### Default Stack (MLflow + MinIO + PostgreSQL)

```bash
cd docker && docker compose up -d
```

### Full Stack (Default + API + Monitoring)

```bash
cd docker && docker compose --profile app --profile monitor up -d
```

### Monitoring Stack Only (Prometheus + Grafana)

```bash
cd docker && docker compose --profile monitor up -d
```

### Stop Services

```bash
cd docker && docker compose down
```

### Production Deployment (Cloudflare Tunnel)

For lightweight production servers (excluding MLflow, MinIO, and PostgreSQL to avoid
RAM overhead and port conflicts), use `docker/docker-compose.prod.yml` and `docker/.env.prod.example`:

```bash
# 1. Place the trained champion checkpoint at ./models/best_model.pt
# 2. Configure production environment variables (docker/.env.prod is gitignored)
cp docker/.env.prod.example docker/.env.prod

# 3. Start production API only (binds 127.0.0.1:8095 -> Cloudflare Tunnel target)
cd docker && docker compose --env-file .env.prod -f docker-compose.prod.yml up -d --build

# Or include zero-touch Prometheus (:9095) + Grafana (:3005) with auto-provisioned dashboard
cd docker && docker compose --env-file .env.prod -f docker-compose.prod.yml --profile monitor up -d --build
```

- `chefai-api` binds `127.0.0.1:8095` (for Cloudflare Tunnel routing `https://chefai.burakkirlak.dev` → `http://localhost:8095`) with Gunicorn `--forwarded-allow-ips="*"` and env-configurable `CORS_ORIGINS`.
- Grafana automatically provisions the `Prometheus` datasource and **ChefAI API Overview** dashboard from `monitoring/grafana/`.

| Service | URL | Default Credentials |
| --- | --- | --- |
| API Docs | `http://localhost:8000/docs` | - |
| MLflow UI | `http://localhost:5000` | - |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| PostgreSQL | `localhost:5432` | `mlflow` / `mlflow` |
| Prometheus | `http://localhost:9090` | - |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

## Data Pipeline

All commands are executed from the project root.

| Step | Script | Purpose |
| --- | --- | --- |
| `01` | `01_download.py` | Download missing class images using multi-engine web crawling |
| `02` | `02_filter_broken.py` | Delete corrupted or undersized images from `data/raw/` |
| `03` | `03_deduplicate.py` | Remove exact pixel-level duplicates using RGB MD5 hashes |
| `04` | `04_trim.py` | Move excess images per class to `data/extradata/` |
| `06` | `06_split.py` | Stratified `25% / 25% / 50%` split into `data/processed/{train,val,test}` |
| `07` | `07_renumber.py` | Rename images sequentially (`000001`, `000002`, ...) |
| `10` | `10_status.py` | Print image counts and disk usage across all data folders |
| `11` | `11_manage.py` | Restore `extradata/` images or clean staging directories |

### Common Data Commands

```bash
# Check current dataset status
poetry run python -m src.data.10_status

# Delete broken/small images and remove duplicates
poetry run python -m src.data.02_filter_broken
poetry run python -m src.data.03_deduplicate

# Trim class counts (configurable target) and renumber
poetry run python -m src.data.04_trim --target 200
poetry run python -m src.data.07_renumber --raw-only

# Create stratified train/val/test split
poetry run python -m src.data.06_split

# Restore trimmed data or clear processed splits
poetry run python -m src.data.11_manage restore extra
poetry run python -m src.data.11_manage clear processed
```

## Model Pipeline

| Step | Script | Purpose |
| --- | --- | --- |
| `20` | `20_train.py` | Train model with MLflow logging, AMP, MixUp/CutMix, EMA, and SWA |
| `21` | `21_evaluate.py` | Evaluate test split using 4-view TTA and save `confusion_matrix.png` |
| `22` | `22_explain.py` | Generate GradCAM attribution heatmaps (`gradcam_heatmap.png`) |
| `23` | `23_tune.py` | Run Optuna hyperparameter search and log results to MLflow |

### Training Examples

```bash
# Default EfficientNetV2-B0 training with MLflow
poetry run python -m src.models.20_train --run-name efficientnetv2_b0

# Multi-backbone training (e.g., ResNet-50)
poetry run python -m src.models.20_train --model-name resnet50 --run-name resnet50

# Quick verification run without MLflow
poetry run python -m src.models.20_train --epochs 2 --no-mlflow

# Custom training parameters
poetry run python -m src.models.20_train --epochs 35 --batch-size 16 --grad-accum-steps 2 --lr 1e-3

# Disable optional regularizers
poetry run python -m src.models.20_train --no-mixup --no-ema
```

### Evaluation, Explainability, and Tuning

```bash
# Test-set evaluation + confusion matrix
poetry run python -m src.models.21_evaluate

# GradCAM explainability (CPU mode supported)
CUDA_VISIBLE_DEVICES="" poetry run python -m src.models.22_explain --n-samples 8

# Optuna hyperparameter tuning
poetry run python -m src.models.23_tune --n-trials 5 --timeout 3600

# Inspect best local checkpoint and top MLflow runs
poetry run python scripts/best_acc.py
```

## API Endpoints

The FastAPI service (`src/api/main.py`) loads the checkpoint defined by
`MODEL_PATH` (default: `models/best_model.pt`) completely offline (`pretrained=False`)
and automatically detects `model_name` and the 30 class names from checkpoint metadata.
Cross-origin requests are enabled via `CORSMiddleware` and configurable with the
`CORS_ORIGINS` environment variable (comma-separated origins, default `*`).

> **Deployment Note (`models/best_model.pt`):** Trained `.pt` checkpoints are gitignored
> (`/models/**/*.pt`) to keep the repository lightweight. When deploying the API container
> on another server, copy the trained production checkpoint (`tf_efficientnetv2_b0.in1k`)
> to `./models/best_model.pt` before running `cd docker && docker compose --profile app --profile monitor up -d --build`.

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | `GET` | Service status, loaded model name, class count, device, and weight state |
| `/predict` | `POST` | Upload an image to get top-1 prediction and top-5 probabilities |
| `/check-allergy` | `POST` | Upload an image with comma-separated allergens to receive safety warnings |
| `/metrics` | `GET` | Prometheus metrics endpoint |
| `/docs` | `GET` | Interactive OpenAPI (Swagger) documentation |

Supported allergen keys (covering all 30 classes via `DISH_ALLERGENS` in `src/api/allergens.py`):
`gluten`, `sut`, `yumurta`, `et`, `tavuk`, `avokado`, `nohut`, `balik`, `findik`.

## Code Quality and Testing

```bash
# Lint and format checks
poetry run ruff check src/ tests/ scripts/
poetry run ruff format --check src/ tests/ scripts/

# Static type checking
poetry run mypy src/

# Run tests with coverage
poetry run pytest tests/ -v

# Run all pre-commit hooks
poetry run pre-commit run --all-files
```

## CI/CD

GitHub Actions (`.github/workflows/ci.yml`) runs two jobs on push and pull
requests targeting `main`:

1. **lint-and-test:** Executes `ruff check`, `ruff format --check`, `mypy`,
   and `pytest`.
2. **docker-build:** Verifies that `docker/Dockerfile` builds cleanly.

## Authors

Eray, Burak

## License

MIT License (see [LICENSE](LICENSE))
