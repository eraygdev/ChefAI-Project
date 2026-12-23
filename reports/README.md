
# ChefAI - MLOps Project

Copy this file (and this whole `reports/` folder) into your own project repository at
`<your-repo>/reports/README.md`, and fill it out as your project progresses. Replace each
`--- answer here ---` placeholder with your actual answer; don't rename headings or remove
questions, since this file may be scraped/validated automatically.

For any question asking for a screenshot, save the image under `reports/figures/` and reference it as:

```markdown
![description](figures/<image>.png)
```

## Overall project checklist

This checklist is *exhaustive*: nobody is expected to check every box. See the module-tagged
checklist on the [Projects page](../pages/projects.md) for the full list; this is a condensed version
for quick reference while filling out the report.

- [x] Repository set up with Git, branching strategy, CI, pre-commit, Docker, Hydra (M2-M3, M5, Sprint A)
- [x] Debugging, profiling, and logging used during development (M4)
- [x] Model trained on Google Cloud, deployed end-to-end (M6, M7)
- [x] Monitoring instrumented on the deployed application (M8)
- [x] Experiments tracked / hyperparameters searched (M4, M10)
- [x] Report filled out and submitted (Sprint B)

## Group information

### Question 1: Group members

> List the group number and the student/member ID for each team member.

Group number: none assigned.

| Member | Student ID |
| --- | --- |
| Eray | 240504017 |
| Burak | 250504003 |

### Question 2: Third-party frameworks

> Did you use any open-source frameworks or packages not covered in the course? Which ones, and how
> did they help?
>
> _Recommended length: 0-200 words._

We used several open-source packages beyond the core course tooling:

- **timm**: pretrained backbones (`tf_efficientnetv2_b0.in1k`, `resnet50`) via a single `--model-name` flag, which made the EfficientNetV2-B0 vs. ResNet-50 benchmark a one-line change.
- **Optuna** (`MedianPruner`): hyperparameter search over lr, weight decay, batch size and dropout, with weak trials pruned early.
- **icrawler**: multi-engine web crawling to download the missing food images per class.
- **prometheus-fastapi-instrumentator**: exposes request counts and latency histograms on `/metrics` with two lines of code.
- **Gunicorn + Uvicorn workers**: production process model for the API container.
- **Ruff, Mypy, Poetry**: linting/formatting, static typing and dependency locking.
- **MinIO** (S3-compatible store) and **PostgreSQL**: artifact and metadata backends for the MLflow server.

GradCAM is implemented by hand (`src/models/22_explain.py`) with forward hooks instead of an extra package.

## Version control and repository setup

### Question 3: Dependency management

> How did you manage dependencies? What would a new team member need to do to get an exact copy of
> your environment?
>
> _Recommended length: 100-200 words._

Dependencies are managed with **Poetry**. `pyproject.toml` declares the dependencies (Python `>=3.12,<3.13`) and `poetry.lock` pins the exact versions, including PyTorch from the explicit `pytorch` (CUDA 12.8) source. A new member needs Python 3.12, Poetry 2.x and Docker, then runs:

```bash
poetry install
poetry run pre-commit install
```

`make setup` does the same. Data (`data/raw`, `data/processed`) and trained checkpoints (`models/**/*.pt`) are gitignored. The processed splits can be rebuilt from `data/raw` with `make data-pipeline` (deterministic, seed 42), and the champion checkpoint must be placed at `models/best_model.pt` to run the API. The API Docker image is separate: it installs CPU-only `torch==2.5.1`/`torchvision==0.20.1` plus the inference dependencies directly with pip, so the image stays small.

### Question 4: Project structure

> What template (if any) did you scaffold your project from? What did you keep, remove, or add?
>
> _Recommended length: 100-200 words._

The project was scaffolded as a custom layout managed by the *reta* toolkit (the `Makefile` includes `~/.reta/lib/base.mk`, which supplies shared targets such as `clean`, `export` and `git-sync`), organised by pipeline stage instead of a generic template:

- `src/data/`: numbered data scripts (`01_download` ... `11_manage`).
- `src/models/`: config, dataset, model, engine, trainer, plus numbered scripts (`20_train`, `21_evaluate`, `22_explain`, `23_tune`).
- `src/api/`: FastAPI service, allergen/recipe/nutrition catalogs and a static web UI.
- `tests/`, `docker/`, `monitoring/`, `docs/`, `scripts/`, `.github/workflows/`.

We added things a generic template does not have: the Prometheus/Grafana provisioning under `monitoring/`, a production compose file, `docs/model_comparison.md`, and an `AGENTS.md` with coding conventions. Empty `.gitkeep` placeholders remain in a few folders.

### Question 5: Branching and collaboration

> Did your workflow use branches and pull requests? How did you divide work across the group?
>
> _Recommended length: 100-200 words._

We worked with a fork-based workflow. Eray created the original repository (https://github.com/eraygdev/ChefAI-Project) and developed the data pipeline and model code there. Burak then forked it (https://github.com/BurakKIRLAK/ChefAI-Project) and continued with the API, the web frontend and the deployment server. The work was split by layer: Eray owned model development (training, evaluation, tuning), Burak owned the backend, frontend and serving. CI (`.github/workflows/ci.yml`) is configured to run on every push and pull request to `main`.

### Question 6: Continuous integration

> Describe your CI setup: what runs (tests, linting, formatting), on what triggers, and on how many
> OS/language versions? Link one of your workflow runs.
>
> _Recommended length: 200-300 words._

We use **GitHub Actions** (`.github/workflows/ci.yml`). It runs on every push to `main` and on every pull request targeting `main`, in two jobs:

1. **lint-and-test** (`ubuntu-latest`, Python 3.12): checkout, install Poetry 2.1.4, restore a cached `.venv` keyed on `poetry.lock`, `poetry install`, then `ruff check`, `ruff format --check`, `mypy src/` and `pytest tests/`.
2. **docker-build** (runs only if the first job passes): builds `docker/Dockerfile` with Buildx to verify the API image still builds.

The same checks run locally through `pre-commit` (trailing whitespace, YAML check, large-file check, merge-conflict check, Ruff with auto-fix, Ruff format, Mypy) and through `make lint` / `make test`. The test job uses a matrix, but it contains a single entry: **one OS (Ubuntu) and one Python version (3.12)**, matching the `>=3.12,<3.13` constraint in `pyproject.toml`. We did not test on Windows/macOS in CI. Pytest is configured with `--cov=src`, so coverage is printed in each run.

Repositories and workflow runs: https://github.com/eraygdev/ChefAI-Project/actions and https://github.com/BurakKIRLAK/ChefAI-Project/actions. The last run passed all 13 tests (see Q16).

## Docker and reproducibility

### Question 7: Docker usage

> How did you use Docker in your project? Include how to run your image(s) and a link to one of your
> Dockerfiles.
>
> _Recommended length: 100-200 words._

We use Docker for the API and for the MLOps/monitoring stack.

- **`docker/Dockerfile`** builds a standalone CPU inference image from `python:3.12-slim`: CPU-only PyTorch, the API dependencies, a non-root `appuser`, a `/health` healthcheck, and Gunicorn with Uvicorn workers. The checkpoint is not baked in; it is mounted read-only.
- **`docker/docker-compose.yml`** starts MLflow, MinIO (+ bucket init) and PostgreSQL by default. The API runs with `--profile app`, Prometheus and Grafana with `--profile monitor`.
- **`docker/docker-compose.prod.yml`** is a lightweight production variant (API only, optional monitoring) bound to `127.0.0.1:8095` behind a Cloudflare Tunnel.

```bash
# full stack
cd docker && docker compose --profile app --profile monitor up -d --build
# production API only (checkpoint at ./models/best_model.pt)
cd docker && docker compose --env-file .env.prod -f docker-compose.prod.yml up -d --build
# single image
docker build -f docker/Dockerfile -t chefai-api .
docker run -p 8000:8000 -v $(pwd)/models/best_model.pt:/app/models/best_model.pt:ro chefai-api
```

Dockerfile: https://github.com/BurakKIRLAK/ChefAI-Project/blob/main/docker/Dockerfile

### Question 8: Reproducibility

> How did you ensure your experiments were reproducible (config management, seeds, logged
> hyperparameters)?
>
> _Recommended length: 100-200 words._

Reproducibility relies on five things:

- **Seeds:** `set_seed(42)` (`src/models/engine.py`) seeds Python, NumPy and PyTorch (CPU and all CUDA devices) at the start of training and of every Optuna trial. The train/val/test split uses `random.Random(42)`, so `data/processed` is rebuilt identically from `data/raw`.
- **Configuration:** all defaults live in the `TrainConfig`/`ModelConfig` dataclasses (`src/models/config.py`); any override is an explicit CLI flag (`--epochs`, `--lr`, `--model-name`, ...) and `make train` records the values used.
- **Logged hyperparameters:** every run logs its parameters and per-epoch metrics to MLflow, and the champion model is registered in the MLflow model registry. Checkpoints also store the class list and `model_name`, so the API reloads exactly what was trained.
- **Pinned environment:** `poetry.lock` for development and pinned PyTorch versions in the Docker image.
- **Documented results:** `docs/model_comparison.md` lists the exact metrics for each run.

Limitation: we do not set `cudnn.deterministic`, so GPU runs can differ slightly in the last decimals.

## The Cloud (Module 6)

### Question 9: Cloud setup

> Did you set up a Google Cloud project for your work? If yes, describe what you used it for. If not,
> explain what you would have used it for.
>
> _Recommended length: 100-200 words._

We did not set up a Google Cloud project. The model is small (EfficientNetV2-B0, 6,000 images), so a local RTX 5070 was enough for training, and we already had a home PC that could serve the API, so we avoided cloud costs. What we would have used Google Cloud for:

- **Cloud Storage** for the dataset and model checkpoints (instead of local folders and MinIO).
- **Compute Engine** (GPU VM) or Vertex AI for training runs.
- **Artifact Registry + Cloud Build** to build and store the API Docker image on every push to `main`.
- **Cloud Run** to host the API with autoscaling, instead of the home server.

Instead we used a **Cloudflare Tunnel** to expose the API running on our own PC (see Q15).

### Question 10: Cloud services used

> Which Google Cloud services did you use (e.g. Compute Engine, Cloud Storage, Cloud Build, Artifact
> Registry)? What was each one responsible for?
>
> _Recommended length: 100-200 words._

We did not use any Google Cloud services. The only external cloud service in the project is **Cloudflare** (Tunnel): it exposes the API container running on our home server at `https://chefai.burakkirlak.dev` without opening ports on the router. GitHub Actions (GitHub-hosted runners) is the other hosted service, used for CI. Everything else (MLflow, MinIO, PostgreSQL, Prometheus, Grafana) runs in Docker Compose on our own machines. The Google Cloud equivalents we would have used are listed in Q9.

### Question 11: Training in the cloud

> Did you manage to train your model in the cloud? If yes, how; if not, why not?
>
> _Recommended length: 100-200 words._

No, we did not train in the cloud. Training ran locally on an NVIDIA RTX 5070 (12 GB): EfficientNetV2-B0 took about 12 minutes for 50 epochs and ResNet-50 about 11 minutes, so renting a cloud GPU was not necessary for a dataset of this size. The cost, quota and setup time of a GCP project were not justified for the project scope. See Q9 for how a cloud setup would have looked.

### Question 12: Cloud screenshots

> Include 1-2 screenshots showing your cloud resources (storage bucket, artifact registry, build
> history, or equivalent).

We have no Google Cloud resources, so there are no GCP screenshots. As the equivalent, this is the project folder on our self-hosted server (`/home/han/docker-apps/chef-ai/`), seen through Termius over SSH. The API runs from here in Docker and is published at `https://chefai.burakkirlak.dev`.

![Project folder on the home server (Termius)](figures/server_files.jpeg)

## Debugging, profiling, and logging (Module 4)

### Question 13: Debugging, profiling, and logging

> Describe a bug you tracked down with a debugger, a bottleneck you found with a profiler, or what
> you logged during training and why it mattered.
>
> _Recommended length: 100-200 words._

**Logging.** Training prints one line per epoch (train/val loss and accuracy, learning rate, seconds per epoch) and logs the same values to MLflow every epoch (`train_loss`, `train_acc`, `val_loss`, `val_acc`, `lr`). This mattered for three decisions: (1) choosing the backbone-freezing schedule (head-only for the first 3 epochs, then unfreeze with a 10x lower backbone LR and frozen BatchNorm), where the curves showed when val accuracy took off; (2) early stopping with patience 12, which stopped ResNet-50 at epoch 45 with its best epoch at 33, while EfficientNetV2-B0 kept improving until epoch 46 of 50; (3) spotting train/val gaps, which is why the checkpoint rule uses val accuracy with train accuracy only as a tie-break. Evaluation also logs per-class metrics and confusion matrices to compare backbones.

**Debugging and profiling.** We did not run into bugs that needed a debugger session, and we did not use a profiler. The only notable problem was a missed feature, not a bug: we forgot the calorie/nutrition information at first and added it afterwards (see `/nutrition/{class}` and the Calorie Tracker in the UI). Instead of profiling, we measured end-to-end single-image latency for each backbone (`docs/model_comparison.md`).

## Deployment and testing (Module 7)

### Question 14: API

> Did you write an API for your model? How, and with what framework?
>
> _Recommended length: 100-200 words._

Yes. The API is written with **FastAPI** (`src/api/main.py`) and served by Gunicorn with Uvicorn workers. The model is loaded once in the lifespan handler, fully offline (`pretrained=False`), from the checkpoint at `MODEL_PATH`; the model name and the 30 class names are read from the checkpoint metadata. Endpoints:

- `POST /predict`: image upload in, top-1 class, top-5 probabilities, recipe and nutrition breakdown out.
- `POST /check-allergy`: image plus comma-separated allergens in, allergen warnings and a `safe` flag out (Turkish and English aliases are normalised).
- `GET /health`, `/dishes`, `/recipes/{class}`, `/nutrition/{class}`, `/metrics`, `/docs` and `/` (web UI).

Pydantic models define the responses. Uploads are validated (image content type, 10 MB limit, pixel limit), inference runs in a worker thread (`asyncio.to_thread`) so the event loop is not blocked, and predictions below `UNKNOWN_THRESHOLD` (default 0.50) return `recognized=false` instead of a wrong dish.

### Question 15: Deployment

> Did you deploy your API (locally or in the cloud)? How do you invoke it?
>
> _Recommended length: 100-200 words._

Yes, both locally and on our own server. Locally: `cd docker && docker compose --profile app --profile monitor up -d` serves the API on `http://localhost:8000` (Swagger at `/docs`). In production the API runs on a PC at home (we reach it over SSH with Termius to manage it; see the screenshot in Q12) using `docker/docker-compose.prod.yml`, which binds the API to `127.0.0.1:8095` and exposes it through a **Cloudflare Tunnel** at **https://chefai.burakkirlak.dev** (it will be online during the evaluation), with CORS origins and thread counts set by environment variables.

```bash
curl http://localhost:8000/health
curl -X POST -F "file=@pizza.jpg" http://localhost:8000/predict
curl -X POST -F "file=@pizza.jpg" "http://localhost:8000/check-allergy?allergens=gluten,sut"
```

The web UI at `/` calls the same endpoints from the browser.

### Question 16: Testing

> Did you write functional and/or load tests for your API? What were the results?
>
> _Recommended length: 100-200 words._

**Functional tests: yes. Load tests: no.** `tests/` contains pytest tests that run in CI:

- `test_api.py`: upload validation (wrong type, empty, >10 MB), `/predict` and `/check-allergy` with a stub model (unsafe, safe and unknown-allergen cases), `/health`, the static UI and its cache headers via `TestClient`, `/dishes`, `/recipes`, `/nutrition` (including 404s), allergen key normalisation, and consistency checks that all 30 classes have allergens, recipes and nutrition values that add up.
- `test_models.py`: checkpoint save/load round trip (including legacy checkpoints), MixUp/CutMix shapes, the checkpoint tie-break rule, a 2-epoch training run on random tensors, and ResNet-50/EfficientNetV2 instantiation with a GradCAM target layer.
- `test_split.py`: 25/25/50 split ratios and no leakage between splits.

We did not write load tests (e.g. Locust). Instead we measured single-image CPU latency: **23.02 ms** for EfficientNetV2-B0 (about 43 requests/s per worker) vs. 91.58 ms for ResNet-50 (`docs/model_comparison.md`).

**Results:** all **13 tests passed** in 10.58 s (run in GitHub Actions). Total line coverage is **33%** (1,774 statements, 1,184 missed). The API and the training core are covered well (`allergens.py` 96%, `main.py` 85%, `service.py` 82%, `trainer.py` 79%, `model.py` 73%, `engine.py` 71%, `config.py` 100%). The numbered CLI scripts (data pipeline `01`–`11` and `20`–`23`) are not covered (0%), which is what pulls the total down.

![pytest coverage output](figures/pytest_coverage.jpeg)

## Monitoring (Module 8)

### Question 17: Monitoring

> Did you implement monitoring for your deployed model? What does it track, and how would it help the
> longevity of the application if not implemented?
>
> _Recommended length: 100-200 words._

Yes. The API is instrumented with `prometheus-fastapi-instrumentator`, which exposes `/metrics`. Prometheus scrapes the API every 15 s (`monitoring/prometheus.yml`), and Grafana automatically provisions the Prometheus datasource and a **ChefAI API Overview** dashboard (`monitoring/grafana/`). It tracks service up/down status, request rate, latency and HTTP status codes per endpoint. The `/health` endpoint also reports whether real weights were loaded, which catches a missing checkpoint (the API would otherwise silently fall back to random weights).

Without monitoring we would notice outages, latency regressions after a model swap, or error spikes only when users complain. Not implemented: data/prediction drift monitoring. `evidently` is listed in `pyproject.toml`, but no drift report is wired into the API yet. Drift matters for a food classifier, since real user photos differ from the curated training images, and the confidence-threshold rejections would be a useful signal to track.

## Experiment tracking (Module 4 / Module 10)

### Question 18: Experiment tracking

> Did you use an experiment tracker (e.g. W&B) or a hyperparameter search tool (e.g. Optuna)? Include
> 1-3 screenshots of your tracked experiments.
>
> _Recommended length: 100-200 words + screenshots._

Yes. **MLflow** (server + PostgreSQL metadata + MinIO artifact store, all in Docker Compose) tracks every training run: hyperparameters, per-epoch train/val loss, accuracy and learning rate, the best checkpoint as an artifact, and the model in the registry as `chefai-<model_name>`. Tracking sits behind an injectable `ExperimentTracker` interface (`MlflowTracker`, or `NullTracker` for tests and `--no-mlflow` runs). **Optuna** (`src/models/23_tune.py`) searches learning rate (1e-4 to 3e-3, log scale), weight decay (1e-6 to 1e-3), batch size (4, 6, 8) and dropout (0.1 to 0.4), maximising validation accuracy over 5-epoch trials with a `MedianPruner`. Its best parameters are logged to MLflow and written to `models/best_hyperparams.txt`. We used the MLflow runs to compare EfficientNetV2-B0 (88.57% test accuracy) with ResNet-50 (88.07%).

**Screenshots:** we cannot include MLflow/Optuna screenshots. The MLflow server runs on the home PC that hosts the project, and at submission time we were away from it. The tracked results are summarised in `docs/model_comparison.md` (metrics per run, generated from the saved `metrics.json` files).

## Overall discussion

### Question 19: Architecture diagram

> Include a diagram of your overall system architecture and explain the steps in it.
>
> _Recommended length: 200-400 words + diagram._

![System architecture](figures/architecture.png)

The system has four stages:

1. **Data pipeline** (`src/data`): images for 30 Turkish dishes are crawled with icrawler into `data/raw`, then broken/small images are deleted, exact duplicates removed (MD5 of RGB pixels), classes trimmed to a target size and renumbered. `06_split` creates a deterministic stratified 25/25/50 train/val/test split in `data/processed`.
2. **Training and tracking** (`src/models`): `20_train` fine-tunes a timm EfficientNetV2-B0 with AMP, MixUp/CutMix, EMA and SWA, a frozen-backbone warm-up and early stopping. Params, metrics and the model go to the MLflow server (PostgreSQL for metadata, MinIO for artifacts). `23_tune` runs Optuna searches, `21_evaluate` runs 4-view TTA evaluation with a confusion matrix, and `22_explain` produces GradCAM heatmaps. The best checkpoint is `models/best_model.pt`.
3. **Serving** (`src/api`): the CPU-only Docker image loads the checkpoint (mounted read-only) and serves FastAPI via Gunicorn/Uvicorn: prediction, allergen check, recipes and nutrition, plus the web UI. In production the container listens on localhost and is exposed through a Cloudflare Tunnel.
4. **Monitoring**: Prometheus scrapes `/metrics` and Grafana shows the provisioned dashboard.

Around this, pre-commit hooks run locally and GitHub Actions runs Ruff, Mypy, pytest and a Docker build on pushes and pull requests to `main`.

### Question 20: Struggles

> What were the biggest struggles in the project, and how did you address them?
>
> _Recommended length: 200-400 words._

- **Data quality.** The images are web-crawled, so they contain broken files, tiny images, exact duplicates and off-topic photos. We built a staged pipeline (filter, dedupe, trim, renumber, deterministic split) with a `--dry-run` mode and staging folders (`brokendata`, `extradata`, `suspicious`) so that nothing was lost without a way back.
- **Visually similar dishes.** `etli_nohut`, `kuru_fasulye` and `mercimek_corbasi` are confused with each other (F1 0.70 to 0.77). We kept per-class metrics, confusion matrices and GradCAM to see what the model looks at, and compared two backbones rather than only tuning one.
- **Limited GPU memory.** Tuning was designed for small GPUs (batch sizes 4 to 8, cache clearing between trials, GradCAM on CPU), which is why gradient accumulation and AMP are configurable.
- **CPU-only serving.** The production server has no GPU, so latency decided the model choice: EfficientNetV2-B0 is about 4x faster and smaller than ResNet-50 on CPU, with slightly higher accuracy.
- **Photos of dishes outside the 30 classes.** A softmax always picks a class, so we added a confidence threshold (`UNKNOWN_THRESHOLD`, 0.50) that returns "dish not found".
- **Deployment details.** Production runs behind a Cloudflare Tunnel, which required forwarded-IP handling, configurable CORS, and cache-busted static assets with explicit `Cache-Control` headers.

### Question 21: Contributions and AI tool usage

> State each team member's individual contributions. Additionally, state if/how you used generative
> AI tools (ChatGPT, Copilot, etc.) in the project.
>
> _Recommended length: 50-300 words._

**Eray** wrote the model development code (data preparation, training, evaluation, explainability and hyperparameter tuning) and created the original repository. **Burak** wrote the backend (FastAPI service, allergen/recipe/nutrition logic) and the web frontend, set up the production deployment on the home server with the Cloudflare Tunnel, and maintained the fork of the repository.

**Generative AI usage:** Eray wrote the model development code with Google AI Studio (Gemini). Burak wrote the backend and frontend with Antigravity (Google's AI coding IDE). The repository contains an `AGENTS.md` file with the coding conventions given to the AI assistant (edit format, code-quality rules, commit-message footer). All code was reviewed and run by us, and the tests and CI checks were used to verify it.

### Question 22: Extras

> Did you implement anything not covered by the questions above (a frontend, extra monitoring, a
> Kubernetes cluster, etc.)? What, and why?
>
> _Recommended length: 0-200 words._

Beyond the questions above we implemented:

- **A web frontend** served by the API at `/` (Analyze Dish, Calorie Tracker, Dish Library), so the model is usable without calling the API by hand.
- **Recipes and nutrition data** for all 30 dishes, with ingredient-level calories and macros whose sums are checked by a unit test.
- **An unknown-dish threshold** so out-of-distribution photos are rejected instead of mislabelled.
- **Explainability** with GradCAM, plus 4-view test-time augmentation, EMA and SWA to squeeze more accuracy from a small model.
- **A multi-backbone benchmark** (`docs/model_comparison.md`) covering accuracy, F1, NLL, checkpoint size and GPU/CPU latency.
- **Production deployment** with a Cloudflare Tunnel and an auto-provisioned Grafana dashboard.
- **A model registry** through MLflow with a MinIO artifact store.
