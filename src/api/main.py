"""ChefAI - FastAPI serving (predict + allergy check + Prometheus)."""

from __future__ import annotations

import asyncio
import hashlib
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from src.api.allergens import (
    ALLERGENS,
    DISH_ALLERGENS,
    evaluate_allergens,
    find_unknown_allergens,
    parse_allergens,
)
from src.api.nutrition import DishNutrition, get_nutrition
from src.api.recipes import DishSummary, Recipe, get_recipe, list_supported_dishes
from src.api.service import (
    MAX_UPLOAD_BYTES,
    InferenceContext,
    ModelLoadSpec,
    decode_upload_image,
    initialize_model,
    predict_image,
)
from src.models.config import CLASSES, IDX_TO_CLASS, ModelConfig
from src.models.dataset import get_eval_transforms
from src.models.model import get_device
from src.utils import DEFAULT_CHECKPOINT_PATH

MODEL: torch.nn.Module | None = None
WEIGHTS_LOADED: bool = False
MODEL_PATH = os.getenv("MODEL_PATH", str(DEFAULT_CHECKPOINT_PATH))
MODEL_NAME_ACTIVE: str = ModelConfig().model_name
IMAGE_SIZE = ModelConfig().image_size
DEVICE = get_device()
TRANSFORM = get_eval_transforms(IMAGE_SIZE)
IDX_TO_CLASS_ACTIVE: dict[int, str] = dict(IDX_TO_CLASS)
STATIC_DIR: Path = Path(__file__).resolve().parent / "static"


def _compute_asset_version(static_dir: Path) -> str:
    """Compute a deterministic 8-char SHA-256 hash of frontend CSS/JS for cache busting."""
    hasher = hashlib.sha256()
    for name in ("styles.css", "app.js"):
        asset_path = static_dir / name
        if asset_path.is_file():
            hasher.update(asset_path.read_bytes())
    return hasher.hexdigest()[:8]


ASSET_VERSION: str = _compute_asset_version(STATIC_DIR)
UNKNOWN_THRESHOLD: float = max(0.0, min(1.0, float(os.getenv("UNKNOWN_THRESHOLD", "0.50"))))
UNKNOWN_DISH_MESSAGE: str = (
    "Dish not found in our 30-dish library. "
    "Please upload a clear photo of one of the supported dishes."
)


def _parse_cors_origins(raw: str) -> list[str]:
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins if origins else ["*"]


CORS_ORIGINS: list[str] = _parse_cors_origins(os.getenv("CORS_ORIGINS", "*"))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage model lifecycle across FastAPI startup and shutdown."""
    global MODEL, WEIGHTS_LOADED, IDX_TO_CLASS_ACTIVE, MODEL_NAME_ACTIVE
    spec = ModelLoadSpec(
        model_path=Path(MODEL_PATH),
        cfg=ModelConfig(),
        fallback_classes=CLASSES,
        device=DEVICE,
    )
    model, idx_to_class, val_acc, model_name = initialize_model(spec)
    MODEL = model
    WEIGHTS_LOADED = val_acc is not None
    IDX_TO_CLASS_ACTIVE = idx_to_class
    MODEL_NAME_ACTIVE = model_name
    if WEIGHTS_LOADED:
        print(
            f"[chefai-api] Model loaded: {spec.model_path} "
            f"(model={MODEL_NAME_ACTIVE}, classes={len(IDX_TO_CLASS_ACTIVE)}, val_acc={val_acc})"
        )
    else:
        print(f"[chefai-api] WARNING: {spec.model_path} missing, using random weights")
    yield
    MODEL = None
    WEIGHTS_LOADED = False


app = FastAPI(title="ChefAI", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials="*" not in CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def _static_cache_headers(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Apply Cloudflare-safe Cache-Control headers for static assets."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        if request.query_params.get("v"):
            response.headers["Cache-Control"] = "public, max-age=86400"
        else:
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


Instrumentator().instrument(app).expose(app)


@app.get("/", include_in_schema=False)
async def root_ui() -> HTMLResponse:
    """Serve the ChefAI web frontend with cache-busted asset URLs."""
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    html = html.replace("/static/styles.css", f"/static/styles.css?v={ASSET_VERSION}")
    html = html.replace("/static/app.js", f"/static/app.js?v={ASSET_VERSION}")
    return HTMLResponse(
        content=html,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


class Prediction(BaseModel):
    """Prediction response schema."""

    class_name: str
    confidence: float
    top5: list[dict[str, Any]]
    recognized: bool = True
    confidence_threshold: float = UNKNOWN_THRESHOLD
    display_name: str | None = None
    message: str | None = None
    recipe: dict[str, Any] | None = None
    nutrition: dict[str, Any] | None = None
    dish_allergens: list[str] = Field(default_factory=list)


class AllergyCheck(BaseModel):
    """Allergy check response schema."""

    class_name: str
    confidence: float
    allergens: list[str]
    warnings: list[str]
    unknown_allergens: list[str] = Field(default_factory=list)
    safe: bool
    recognized: bool = True
    confidence_threshold: float = UNKNOWN_THRESHOLD
    display_name: str | None = None
    message: str | None = None
    recipe: dict[str, Any] | None = None
    nutrition: dict[str, Any] | None = None
    dish_allergens: list[str] = Field(default_factory=list)


async def _load_image(file: UploadFile) -> Image.Image:
    return await decode_upload_image(file, max_bytes=MAX_UPLOAD_BYTES)


def _predict(img: Image.Image) -> Prediction:
    ctx = InferenceContext(
        idx_to_class=IDX_TO_CLASS_ACTIVE,
        transform=TRANSFORM,
        device=DEVICE,
    )
    result = predict_image(img, MODEL, ctx)
    threshold = UNKNOWN_THRESHOLD
    recognized = result.confidence >= threshold
    recipe_data = get_recipe(result.class_name) if recognized else None
    nutrition_data = get_nutrition(result.class_name) if recognized else None
    display_name = recipe_data["display_name"] if recipe_data is not None else None
    dish_allergens = list(DISH_ALLERGENS.get(result.class_name, ())) if recognized else []
    return Prediction(
        class_name=result.class_name,
        confidence=result.confidence,
        top5=result.top5,
        recognized=recognized,
        confidence_threshold=threshold,
        display_name=display_name,
        message=None if recognized else UNKNOWN_DISH_MESSAGE,
        recipe=dict(recipe_data) if recipe_data is not None else None,
        nutrition=dict(nutrition_data) if nutrition_data is not None else None,
        dish_allergens=dish_allergens,
    )


@app.get("/health")
async def health() -> dict[str, Any]:
    """Return service and model readiness status."""
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "weights_loaded": WEIGHTS_LOADED,
        "model_name": MODEL_NAME_ACTIVE,
        "num_classes": len(IDX_TO_CLASS_ACTIVE),
        "unknown_threshold": UNKNOWN_THRESHOLD,
        "device": str(DEVICE),
        "model_path": MODEL_PATH,
    }


@app.get("/dishes")
async def dishes() -> list[DishSummary]:
    """Return all 30 supported dishes with English names, allergens, and calories."""
    return list_supported_dishes()


@app.get("/recipes/{class_name}")
async def recipe_by_class(class_name: str) -> Recipe:
    """Return the English recipe for a supported dish class."""
    recipe = get_recipe(class_name)
    if recipe is None:
        raise HTTPException(status_code=404, detail=f"Recipe not found for class: {class_name}")
    return recipe


@app.get("/nutrition/{class_name}")
async def nutrition_by_class(class_name: str) -> DishNutrition:
    """Return ingredient-level calorie and macro breakdown for a supported dish class."""
    nutrition = get_nutrition(class_name)
    if nutrition is None:
        raise HTTPException(status_code=404, detail=f"Nutrition not found for class: {class_name}")
    return nutrition


@app.post("/predict", response_model=Prediction)
async def predict(file: UploadFile = File(...)) -> Prediction:
    """Predict food class, top-5 probabilities, recipe, and nutrition from image."""
    img = await _load_image(file)
    return await asyncio.to_thread(_predict, img)


@app.post("/check-allergy", response_model=AllergyCheck)
async def check_allergy(file: UploadFile = File(...), allergens: str = "") -> AllergyCheck:
    """Predict dish, check against comma-separated allergens, and return recipe & nutrition."""
    img = await _load_image(file)
    pred = await asyncio.to_thread(_predict, img)
    user_allergens = parse_allergens(allergens)
    unknown_allergens = find_unknown_allergens(user_allergens, allergen_map=ALLERGENS)

    if not pred.recognized:
        return AllergyCheck(
            class_name=pred.class_name,
            confidence=pred.confidence,
            allergens=user_allergens,
            warnings=[UNKNOWN_DISH_MESSAGE],
            unknown_allergens=unknown_allergens,
            safe=False,
            recognized=False,
            confidence_threshold=pred.confidence_threshold,
            display_name=None,
            message=pred.message,
            recipe=None,
            nutrition=None,
            dish_allergens=[],
        )

    warnings = evaluate_allergens(pred.class_name, user_allergens, allergen_map=ALLERGENS)
    return AllergyCheck(
        class_name=pred.class_name,
        confidence=pred.confidence,
        allergens=user_allergens,
        warnings=warnings,
        unknown_allergens=unknown_allergens,
        safe=len(warnings) == 0 and len(unknown_allergens) == 0,
        recognized=True,
        confidence_threshold=pred.confidence_threshold,
        display_name=pred.display_name,
        message=None,
        recipe=pred.recipe,
        nutrition=pred.nutrition,
        dish_allergens=pred.dish_allergens,
    )
