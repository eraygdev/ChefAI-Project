"""Test-set evaluation with 4-view TTA, classification report, and confusion matrix.

Usage:
    poetry run python -m src.models.21_evaluate
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix

from src.models.config import CLASSES, MODELS_DIR, PROCESSED_DIR, ModelConfig
from src.models.dataset import create_split_loader
from src.models.model import get_device, load_model_from_checkpoint
from src.utils import DEFAULT_CHECKPOINT_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model on test split with TTA.")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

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

    test_ds, loader = create_split_loader(
        PROCESSED_DIR,
        "test",
        class_to_idx,
        args.batch_size,
        is_train=False,
        num_workers=2,
        image_size=model_cfg.image_size,
    )
    print(f"Test samples: {len(test_ds)}")

    preds_list: list[int] = []
    labels_list: list[int] = []
    with torch.inference_mode():
        for images, labels in loader:
            if (labels < 0).any():
                mask = labels >= 0
                if not mask.any():
                    continue
                images = images[mask]
                labels = labels[mask]
            images = images.to(device)

            h, w = images.shape[-2:]
            crop = int(h * 0.88)
            top = (h - crop) // 2
            left = (w - crop) // 2
            center_crop = images[..., top : top + crop, left : left + crop]
            center_crop = F.interpolate(
                center_crop, size=(h, w), mode="bilinear", align_corners=False
            )
            views = [
                images,
                torch.flip(images, dims=[3]),
                center_crop,
                torch.flip(center_crop, dims=[3]),
            ]
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                probs_list = [model(v).float().softmax(dim=1) for v in views]
            avg_probs = torch.stack(probs_list, dim=0).mean(dim=0)

            preds = avg_probs.argmax(dim=1)
            preds_list.extend(preds.cpu().tolist())
            labels_list.extend(labels.tolist())

    if not preds_list:
        raise RuntimeError("No valid test samples found for evaluation")

    all_preds = np.array(preds_list)
    all_labels = np.array(labels_list)

    acc = float(np.mean(all_preds == all_labels))
    print(f"\nTest accuracy: {acc:.4f}\n")

    class_indices = list(range(len(classes)))
    class_names = [idx_to_class[i] for i in class_indices]
    print(
        classification_report(
            all_labels,
            all_preds,
            labels=class_indices,
            target_names=class_names,
            zero_division=0,
        )
    )

    cm = confusion_matrix(all_labels, all_preds, labels=class_indices)
    fig, ax = plt.subplots(figsize=(20, 20))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(class_indices)
    ax.set_yticks(class_indices)
    ax.set_xticklabels(class_names, rotation=90, fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix (acc={acc:.4f})")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()

    out = MODELS_DIR / "confusion_matrix.png"
    plt.savefig(out, dpi=100)
    plt.close(fig)
    print(f"\nConfusion matrix saved: {out}")


if __name__ == "__main__":
    main()
