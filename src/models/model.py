"""EfficientNetV2-B0 model definition and checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import timm
import torch
import torch.nn as nn

from src.models.config import ModelConfig

HEAD_PREFIXES: tuple[str, ...] = ("classifier", "head", "fc")


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(
    model_name: str = "tf_efficientnetv2_b0.in1k",
    num_classes: int = 30,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Build a timm classification backbone with custom class count and dropout."""
    return timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout,
    )


def get_target_layer(model: nn.Module) -> nn.Module:
    """Return the last convolutional layer/stage for GradCAM across timm backbones."""
    conv_head = getattr(model, "conv_head", None)
    if isinstance(conv_head, nn.Module):
        return conv_head

    layer4 = getattr(model, "layer4", None)
    if isinstance(layer4, nn.Sequential | nn.ModuleList) and len(layer4) > 0:
        return cast(nn.Module, layer4[-1])
    if isinstance(layer4, nn.Module):
        return layer4

    for attr in ("stages", "features"):
        container = getattr(model, attr, None)
        if isinstance(container, nn.Sequential | nn.ModuleList) and len(container) > 0:
            return cast(nn.Module, container[-1])

    last_conv: nn.Module | None = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is not None:
        return last_conv

    raise ValueError("Target convolutional layer not found")


def get_classifier_params(model: nn.Module) -> list[nn.Parameter]:
    """Return classifier head parameters across timm backbones."""
    try:
        head: nn.Module = model.get_classifier()  # type: ignore[operator]
        return list(head.parameters())
    except AttributeError:
        return [p for n, p in model.named_parameters() if n.startswith(HEAD_PREFIXES)]


def get_classifier_module_ids(model: nn.Module) -> set[int]:
    """Return object IDs of modules inside classifier head."""
    try:
        head: nn.Module = model.get_classifier()  # type: ignore[operator]
        return {id(m) for m in head.modules()}
    except AttributeError:
        return {id(m) for n, m in model.named_modules() if n.startswith(HEAD_PREFIXES)}


def freeze_batchnorm(model: nn.Module, freeze_momentum: bool = False) -> int:
    """Set BatchNorm layers to eval mode and optionally zero momentum."""
    count = 0
    for module in model.modules():
        if isinstance(module, nn.BatchNorm1d | nn.BatchNorm2d):
            module.eval()
            if freeze_momentum:
                module.momentum = 0.0
            count += 1
    return count


def save_checkpoint(
    path: Path,
    model: nn.Module,
    epoch: int,
    val_acc: float,
    train_acc: float,
    classes: list[str],
    model_name: str | None = None,
) -> None:
    """Save model weights and metadata checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved_model_name = model_name or ModelConfig().model_name
    torch.save(
        {
            "epoch": epoch,
            "model_name": resolved_model_name,
            "model_state": model.state_dict(),
            "val_acc": val_acc,
            "train_acc": train_acc,
            "num_classes": len(classes),
            "classes": classes,
        },
        path,
    )


def load_checkpoint_dict(
    path: Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load and validate checkpoint dictionary safely from path."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid checkpoint format in {path}: expected dict")
    return ckpt


def load_model_from_checkpoint(
    path: Path,
    model_cfg: ModelConfig,
    fallback_classes: list[str],
    device: torch.device,
) -> tuple[nn.Module, list[str], dict[str, Any]]:
    """Load eval-ready model and class list from checkpoint."""
    ckpt = load_checkpoint_dict(path, map_location=device)
    if "model_state" not in ckpt:
        raise ValueError(f"Checkpoint missing 'model_state': {path}")

    ckpt_classes = ckpt.get("classes") or ckpt.get("class_names")
    if isinstance(ckpt_classes, list) and ckpt_classes:
        classes = [str(c) for c in ckpt_classes]
        num_classes = len(classes)
    else:
        classes = list(fallback_classes)
        num_classes = int(ckpt.get("num_classes", len(classes)))
        if num_classes != len(classes):
            raise ValueError(
                f"Class count mismatch in {path}: checkpoint={num_classes}, fallback={len(classes)}"
            )

    ckpt_model_name = ckpt.get("model_name")
    resolved_model_name = (
        ckpt_model_name.strip()
        if isinstance(ckpt_model_name, str) and ckpt_model_name.strip()
        else model_cfg.model_name
    )

    model = build_model(
        model_name=resolved_model_name,
        num_classes=num_classes,
        pretrained=False,
        dropout=model_cfg.dropout,
    )
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), classes, ckpt
