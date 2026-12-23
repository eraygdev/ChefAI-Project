"""GradCAM explainability heatmap generator (CPU-friendly for low-VRAM GPUs).

Usage:
    CUDA_VISIBLE_DEVICES="" poetry run python -m src.models.22_explain --n-samples 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.config import CLASSES, MODELS_DIR, PROCESSED_DIR, ModelConfig
from src.models.dataset import create_split_loader
from src.models.model import get_device, get_target_layer, load_model_from_checkpoint
from src.utils import DEFAULT_CHECKPOINT_PATH


class GradCAM:
    """Minimal GradCAM attribution wrapper for convolutional layers."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._hook_handle = target_layer.register_forward_hook(self._save_activation)

    def close(self) -> None:
        """Detach forward hook to prevent memory leaks."""
        self._hook_handle.remove()

    def __enter__(self) -> GradCAM:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _save_activation(
        self,
        module: nn.Module,
        inp: tuple[torch.Tensor, ...],
        out: torch.Tensor,
    ) -> None:
        self.activations = out.detach()
        if out.requires_grad:
            out.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self.gradients = grad.detach()

    def generate(self, x: torch.Tensor, class_idx: torch.Tensor | None = None) -> torch.Tensor:
        """Compute normalized GradCAM heatmaps for input batch x."""
        self.model.zero_grad()
        out: torch.Tensor = self.model(x)
        target_idx: torch.Tensor = out.argmax(dim=1) if class_idx is None else class_idx

        scores = out.gather(1, torch.reshape(target_idx, (-1, 1))).squeeze(1)
        scores.sum().backward(retain_graph=False)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("GradCAM hooks failed to capture activations or gradients")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1))

        cam_flat = torch.flatten(cam, start_dim=1)
        cmin = cam_flat.min(dim=1, keepdim=True)[0].unsqueeze(-1)
        cmax = cam_flat.max(dim=1, keepdim=True)[0].unsqueeze(-1)
        return (cam - cmin) / (cmax - cmin + 1e-8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate GradCAM heatmaps on test samples.")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--n-samples", type=int, default=8)
    args = parser.parse_args()

    if args.n_samples < 1:
        raise ValueError(f"--n-samples must be >= 1, got {args.n_samples}")

    device = get_device()
    print(f"Device: {device}")

    model_cfg = ModelConfig()
    model, classes, ckpt = load_model_from_checkpoint(
        Path(args.checkpoint),
        model_cfg,
        CLASSES,
        device,
    )
    resolved_model = ckpt.get("model_name", model_cfg.model_name)
    print(
        f"Checkpoint: {args.checkpoint} (model={resolved_model}, val_acc={ckpt.get('val_acc', '?')})"
    )

    class_to_idx: dict[str, int] = {name: i for i, name in enumerate(classes)}
    idx_to_class: dict[int, str] = dict(enumerate(classes))

    _, loader = create_split_loader(
        PROCESSED_DIR,
        "test",
        class_to_idx,
        args.n_samples,
        is_train=False,
        num_workers=0,
        image_size=model_cfg.image_size,
        shuffle=True,
    )
    images, labels = next(iter(loader))

    mask = labels >= 0
    images = images[mask]
    labels = labels[mask]
    if len(images) == 0:
        raise RuntimeError("No valid test samples found for GradCAM")
    print(f"Generating GradCAM for {len(images)} samples")

    target_layer = get_target_layer(model)
    with GradCAM(model, target_layer) as gradcam:
        cam = gradcam.generate(images.to(device))

    target_size = (model_cfg.image_size, model_cfg.image_size)
    cam_resized = (
        F.interpolate(cam.unsqueeze(1), size=target_size, mode="bilinear", align_corners=False)
        .squeeze(1)
        .cpu()
        .numpy()
    )

    n_plot = len(images)
    n_rows = (n_plot + 3) // 4
    fig, axes = plt.subplots(n_rows * 2, 4, figsize=(16, 4 * n_rows * 2))

    for idx in range(n_rows * 4):
        row = (idx // 4) * 2
        col = idx % 4
        if idx >= n_plot:
            axes[row, col].axis("off")
            axes[row + 1, col].axis("off")
            continue

        img = images[idx].cpu().permute(1, 2, 0).numpy()
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        true_name = idx_to_class[int(labels[idx].item())]

        axes[row, col].imshow(img)
        axes[row, col].set_title(f"True: {true_name}", fontsize=8)
        axes[row, col].axis("off")

        axes[row + 1, col].imshow(img)
        axes[row + 1, col].imshow(cam_resized[idx], cmap="jet", alpha=0.5)
        axes[row + 1, col].set_title("GradCAM attribution", fontsize=8)
        axes[row + 1, col].axis("off")

    plt.tight_layout()
    out = MODELS_DIR / "gradcam_heatmap.png"
    plt.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"\nGradCAM heatmap saved: {out}")


if __name__ == "__main__":
    main()
