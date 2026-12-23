"""ChefAI model training CLI entrypoint.

Usage:
    poetry run python -m src.models.20_train --epochs 50 --batch-size 8
"""

from __future__ import annotations

import argparse
import warnings
from collections.abc import Sequence

import torch

from src.models.config import CLASS_TO_IDX, CLASSES, ModelConfig, TrainConfig
from src.models.dataset import create_split_loader
from src.models.engine import set_seed
from src.models.model import get_device
from src.models.trainer import (
    ExperimentTracker,
    MlflowTracker,
    NullTracker,
    TrainingContext,
    TrainOptions,
    run_training,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse training CLI arguments."""
    parser = argparse.ArgumentParser(description="Train ChefAI classification model.")
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="timm backbone name (default: tf_efficientnetv2_b0.in1k)",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--run-name", type=str, default=None, help="MLflow run name")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--no-mixup", action="store_true", help="Disable MixUp and CutMix")
    parser.add_argument("--no-ema", action="store_true", help="Disable EMA model tracking")
    parser.add_argument(
        "--freeze-epochs",
        type=int,
        default=3,
        help="Freeze backbone for initial N epochs (0 disables)",
    )
    return parser.parse_args(argv)


def apply_cli_overrides(cfg: TrainConfig, args: argparse.Namespace) -> TrainOptions:
    """Apply CLI overrides onto TrainConfig and return TrainOptions."""
    if args.epochs is not None:
        if args.epochs < 1:
            raise ValueError(f"--epochs must be >= 1, got {args.epochs}")
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
        cfg.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        if args.grad_accum_steps < 1:
            raise ValueError(f"--grad-accum-steps must be >= 1, got {args.grad_accum_steps}")
        cfg.grad_accum_steps = args.grad_accum_steps
    if args.num_workers is not None:
        if args.num_workers < 0:
            raise ValueError(f"--num-workers must be >= 0, got {args.num_workers}")
        cfg.num_workers = args.num_workers
    if args.lr is not None:
        if args.lr <= 0:
            raise ValueError(f"--lr must be > 0, got {args.lr}")
        cfg.learning_rate = args.lr
    if args.run_name is not None:
        cfg.mlflow_run_name = args.run_name
    if args.freeze_epochs < 0:
        raise ValueError(f"--freeze-epochs must be >= 0, got {args.freeze_epochs}")
    return TrainOptions(
        use_mixup=not args.no_mixup,
        use_ema=not args.no_ema,
        freeze_epochs=int(args.freeze_epochs),
    )


def main() -> None:
    """Configure environment, loaders, tracker, and run training."""
    warnings.filterwarnings(
        "ignore",
        message=r".*epoch parameter.*scheduler\.step.*",
        category=UserWarning,
    )

    args = parse_args()
    cfg = TrainConfig()
    model_cfg = ModelConfig()
    if args.model_name is not None:
        cleaned = args.model_name.strip()
        if not cleaned:
            raise ValueError("--model-name must be a non-empty string")
        model_cfg.model_name = cleaned
    options = apply_cli_overrides(cfg, args)

    set_seed(cfg.seed)
    device = get_device()
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU   : {torch.cuda.get_device_name(0)}")
        print(f"VRAM  : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"Model : {model_cfg.model_name}")
    print(
        f"MixUp : {'ON' if options.use_mixup else 'OFF'} | "
        f"EMA: {'ON' if options.use_ema else 'OFF'}"
    )

    train_ds, train_loader = create_split_loader(
        cfg.data_dir,
        "train",
        CLASS_TO_IDX,
        cfg.batch_size,
        is_train=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        image_size=model_cfg.image_size,
    )
    val_ds, val_loader = create_split_loader(
        cfg.data_dir,
        "val",
        CLASS_TO_IDX,
        cfg.batch_size,
        is_train=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        image_size=model_cfg.image_size,
    )
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | workers={cfg.num_workers}")

    tracker: ExperimentTracker = (
        NullTracker()
        if args.no_mlflow
        else MlflowTracker(
            tracking_uri=cfg.mlflow_tracking_uri,
            experiment=cfg.mlflow_experiment,
            run_name=cfg.mlflow_run_name,
        )
    )
    ctx = TrainingContext(
        cfg=cfg,
        model_cfg=model_cfg,
        options=options,
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        classes=CLASSES,
        tracker=tracker,
    )
    run_training(ctx)


if __name__ == "__main__":
    main()
