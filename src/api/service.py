"""Image validation, model loading, and inference services."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
from fastapi import HTTPException, UploadFile
from PIL import Image

from src.models.config import ModelConfig
from src.models.model import build_model, load_model_from_checkpoint

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference output."""

    class_name: str
    confidence: float
    top5: list[dict[str, Any]]


@dataclass(frozen=True)
class InferenceContext:
    """Injected inference dependencies."""

    idx_to_class: Mapping[int, str]
    transform: Callable[[Image.Image], Any]
    device: torch.device


@dataclass(frozen=True)
class ModelLoadSpec:
    """Parameters for loading or initializing model."""

    model_path: Path
    cfg: ModelConfig
    fallback_classes: list[str]
    device: torch.device


def _decode_rgb_bytes(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as img:
        w, h = img.size
        if w <= 0 or h <= 0 or (w * h) > MAX_IMAGE_PIXELS:
            raise ValueError(f"Image dimensions exceed allowed pixel limit: {w}x{h}")
        if img.mode != "RGB":
            return cast(Image.Image, img.convert("RGB"))
        # Force full pixel decode before closing stream
        img.load()
        return cast(Image.Image, img.copy())


async def decode_upload_image(
    file: UploadFile,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Image.Image:
    """Validate uploaded file and decode RGB image."""
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(400, "Invalid file type (expected image/*)")

    data = await file.read(max_bytes + 1)
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > max_bytes:
        raise HTTPException(413, "File too large (max 10 MB)")

    try:
        return await asyncio.to_thread(_decode_rgb_bytes, data)
    except Exception as e:
        raise HTTPException(400, f"Failed to decode image: {e}") from e


@torch.inference_mode()
def predict_image(
    img: Image.Image,
    model: Callable[[torch.Tensor], torch.Tensor] | None,
    ctx: InferenceContext,
) -> PredictionResult:
    """Run forward pass and return top-5 probabilities."""
    if model is None:
        raise HTTPException(503, "Model not loaded")
    if not isinstance(img, Image.Image):
        raise HTTPException(400, f"Expected PIL Image, got: {type(img).__name__}")

    transformed = ctx.transform(img)
    if not isinstance(transformed, torch.Tensor):
        raise HTTPException(500, f"Transform did not return tensor: {type(transformed).__name__}")
    if transformed.dim() != 3:
        raise HTTPException(500, f"Expected (C,H,W), got: {tuple(transformed.shape)}")

    tensor = transformed.unsqueeze(0).to(ctx.device)
    probs = model(tensor).softmax(dim=1)[0]
    top_k = min(5, int(probs.numel()))
    top5_probs, top5_idx = probs.topk(top_k)

    missing_idx = [int(i) for i in top5_idx if int(i) not in ctx.idx_to_class]
    if missing_idx:
        raise HTTPException(500, f"Class mapping missing indices: {missing_idx}")

    top5: list[dict[str, Any]] = [
        {"class_name": ctx.idx_to_class[int(i)], "confidence": float(p)}
        for p, i in zip(top5_probs, top5_idx, strict=False)
    ]
    return PredictionResult(
        class_name=ctx.idx_to_class[int(top5_idx[0])],
        confidence=float(top5_probs[0]),
        top5=top5,
    )


def initialize_model(spec: ModelLoadSpec) -> tuple[nn.Module, dict[int, str], str | None, str]:
    """Load checkpoint if present, otherwise initialize random weights (offline)."""
    if spec.model_path.exists():
        model, classes, ckpt = load_model_from_checkpoint(
            spec.model_path,
            spec.cfg,
            spec.fallback_classes,
            spec.device,
        )
        resolved_name = str(ckpt.get("model_name") or spec.cfg.model_name)
        return model, dict(enumerate(classes)), str(ckpt.get("val_acc", "?")), resolved_name

    model = build_model(
        model_name=spec.cfg.model_name,
        num_classes=spec.cfg.num_classes,
        pretrained=False,
        dropout=spec.cfg.dropout,
    )
    return (
        model.to(spec.device).eval(),
        dict(enumerate(spec.fallback_classes)),
        None,
        spec.cfg.model_name,
    )
