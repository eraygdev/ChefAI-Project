"""Modular training orchestration and injectable tracking abstractions."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR
from torch.optim.swa_utils import AveragedModel, update_bn
from torch.utils.data import DataLoader

from src.models.config import ModelConfig, TrainConfig
from src.models.engine import evaluate, train_one_epoch
from src.models.model import (
    build_model,
    freeze_batchnorm,
    get_classifier_params,
    load_model_from_checkpoint,
    save_checkpoint,
)


@dataclass(frozen=True)
class TrainOptions:
    """Optional training regularizers and freezing schedule."""

    use_mixup: bool = True
    use_ema: bool = True
    freeze_epochs: int = 3


@dataclass(frozen=True)
class AccMetrics:
    """Epoch accuracy pair for checkpoint comparison."""

    val_acc: float
    train_acc: float


@dataclass(frozen=True)
class FinalRunArtifact:
    """Final metrics and artifacts exported after training."""

    best_val_acc: float
    best_path: Path
    model: nn.Module
    model_name: str


class ExperimentTracker(Protocol):
    """Experiment tracking interface for training runs."""

    def start(self, params: dict[str, Any]) -> None:
        """Start experiment run and log hyperparameters."""

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Record per-epoch metrics."""

    def log_final(self, artifact: FinalRunArtifact) -> None:
        """Record best metric and model artifacts."""

    def finish(self) -> None:
        """Close active tracking run."""


class NullTracker:
    """No-op experiment tracker for local runs and tests."""

    def start(self, params: dict[str, Any]) -> None:
        pass

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        pass

    def log_final(self, artifact: FinalRunArtifact) -> None:
        pass

    def finish(self) -> None:
        pass


class MlflowTracker:
    """MLflow experiment tracker implementation."""

    def __init__(self, tracking_uri: str, experiment: str, run_name: str = "") -> None:
        self._tracking_uri = tracking_uri
        self._experiment = experiment
        self._run_name = run_name

    def start(self, params: dict[str, Any]) -> None:
        """Initialize MLflow run and log hyperparameters."""
        mlflow.set_tracking_uri(self._tracking_uri)
        mlflow.set_experiment(self._experiment)
        mlflow.start_run(run_name=self._run_name or None)
        mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Log epoch metrics to MLflow."""
        mlflow.log_metrics(metrics, step=step)

    def log_final(self, artifact: FinalRunArtifact) -> None:
        """Log best accuracy, checkpoint artifact, and model."""
        mlflow.log_metric("best_val_acc", artifact.best_val_acc)
        try:
            mlflow.log_artifact(str(artifact.best_path), artifact_path="checkpoint")
            mlflow.pytorch.log_model(
                artifact.model,
                "model",
                registered_model_name=f"chefai-{artifact.model_name}",
            )
            print("MLflow artifact and champion model logged.")
        except Exception as e:
            print(f"WARN: MLflow artifact upload failed (local checkpoint safe): {e}")

    def finish(self) -> None:
        """End active MLflow run."""
        mlflow.end_run()


@dataclass
class TrainingContext:
    """Injected configuration, loaders, and dependencies for training."""

    cfg: TrainConfig
    model_cfg: ModelConfig
    options: TrainOptions
    device: torch.device
    train_loader: DataLoader[Any]
    val_loader: DataLoader[Any]
    classes: list[str]
    tracker: ExperimentTracker


@dataclass
class _LoopState:
    model: nn.Module
    ema_model: nn.Module | None
    criterion: nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: LRScheduler
    scaler: GradScaler | None
    swa_model: AveragedModel | None = None
    best_val_acc: float = -1.0
    best_train_acc: float = -1.0
    patience_counter: int = 0
    global_step: int = 0


def build_ema_model(model: nn.Module, model_cfg: ModelConfig, device: torch.device) -> nn.Module:
    """Create frozen EMA copy matching base model weights."""
    ema_model = build_model(
        model_name=model_cfg.model_name,
        num_classes=model_cfg.num_classes,
        pretrained=False,
        dropout=model_cfg.dropout,
    ).to(device)
    ema_model.load_state_dict(model.state_dict())
    for p in ema_model.parameters():
        p.requires_grad = False
    return ema_model


def freeze_backbone(model: nn.Module) -> tuple[int, int]:
    """Freeze all non-classifier parameters and return counts."""
    head_param_ids = {id(p) for p in get_classifier_params(model)}
    frozen = trainable = 0
    for p in model.parameters():
        if id(p) in head_param_ids:
            p.requires_grad = True
            trainable += 1
        else:
            p.requires_grad = False
            frozen += 1
    return frozen, trainable


def unfreeze_backbone(
    model: nn.Module,
    cfg: TrainConfig,
    remaining_epochs: int,
) -> tuple[AdamW, CosineAnnealingLR, int]:
    """Unfreeze backbone with 10x lower LR and frozen BatchNorm."""
    for p in model.parameters():
        p.requires_grad = True
    head_params = get_classifier_params(model)
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": cfg.learning_rate * 0.1},
            {"params": head_params, "lr": cfg.learning_rate},
        ],
        weight_decay=cfg.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(remaining_epochs, 1))
    bn_frozen = freeze_batchnorm(model, freeze_momentum=True)
    return optimizer, scheduler, bn_frozen


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    freeze_epochs: int,
) -> LRScheduler:
    """Build Cosine or Warmup+Cosine LR scheduler."""
    if freeze_epochs > 0:
        print(f"LR schedule: Cosine (T_max={total_epochs})")
        return CosineAnnealingLR(optimizer, T_max=max(total_epochs, 1))

    warmup_epochs = max(1, min(2, total_epochs // 10))
    warmup_sched = LinearLR(optimizer, start_factor=0.5, total_iters=warmup_epochs)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=max(total_epochs - warmup_epochs, 1))
    print(f"LR schedule: Warmup({warmup_epochs}) + Cosine")
    return SequentialLR(
        optimizer,
        schedulers=[warmup_sched, cosine_sched],
        milestones=[warmup_epochs],
    )


def evaluate_improvement(candidate: AccMetrics, best: AccMetrics) -> tuple[bool, bool]:
    """Return (is_improvement, is_tie_break) comparing candidate to best."""
    is_improvement = candidate.val_acc > best.val_acc
    is_tie_break = (candidate.val_acc == best.val_acc) and (candidate.train_acc > best.train_acc)
    return is_improvement, is_tie_break


def resolve_export_model(
    best_path: Path,
    model_cfg: ModelConfig,
    classes: list[str],
) -> nn.Module:
    """Load best local checkpoint on CPU or build fallback model."""
    if best_path.exists():
        model, _, _ = load_model_from_checkpoint(
            best_path,
            model_cfg,
            classes,
            torch.device("cpu"),
        )
        return model

    fallback = build_model(
        model_name=model_cfg.model_name,
        num_classes=model_cfg.num_classes,
        pretrained=False,
        dropout=model_cfg.dropout,
    )
    return fallback.eval()


def _init_loop_state(ctx: TrainingContext) -> _LoopState:
    model = build_model(
        model_name=ctx.model_cfg.model_name,
        num_classes=ctx.model_cfg.num_classes,
        pretrained=ctx.model_cfg.pretrained,
        dropout=ctx.model_cfg.dropout,
    ).to(ctx.device)

    ema_model = build_ema_model(model, ctx.model_cfg, ctx.device) if ctx.options.use_ema else None
    criterion = nn.CrossEntropyLoss(label_smoothing=ctx.cfg.label_smoothing)
    optimizer = AdamW(
        model.parameters(),
        lr=ctx.cfg.learning_rate,
        weight_decay=ctx.cfg.weight_decay,
    )
    scaler = (
        GradScaler(ctx.device.type)
        if ctx.cfg.mixed_precision and ctx.device.type == "cuda"
        else None
    )

    if ctx.options.freeze_epochs > 0:
        frozen, trainable = freeze_backbone(model)
        print(
            f"Backbone frozen: {frozen} params, {trainable} head params "
            f"({ctx.options.freeze_epochs} epochs)"
        )

    scheduler = build_scheduler(optimizer, ctx.cfg.epochs, ctx.options.freeze_epochs)
    return _LoopState(
        model=model,
        ema_model=ema_model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
    )


def _build_run_params(ctx: TrainingContext) -> dict[str, Any]:
    return {
        "epochs": ctx.cfg.epochs,
        "batch_size": ctx.cfg.batch_size,
        "grad_accum_steps": ctx.cfg.grad_accum_steps,
        "learning_rate": ctx.cfg.learning_rate,
        "weight_decay": ctx.cfg.weight_decay,
        "model": ctx.model_cfg.model_name,
        "mixed_precision": ctx.cfg.mixed_precision,
        "num_classes": ctx.model_cfg.num_classes,
        "label_smoothing": ctx.cfg.label_smoothing,
        "mixup": ctx.options.use_mixup,
        "ema": ctx.options.use_ema,
        "freeze_epochs": ctx.options.freeze_epochs,
    }


def _run_epoch_step(ctx: TrainingContext, state: _LoopState, epoch: int) -> bool:
    freeze_epochs = ctx.options.freeze_epochs
    if freeze_epochs > 0 and epoch == freeze_epochs:
        optimizer, scheduler, bn_frozen = unfreeze_backbone(
            state.model,
            ctx.cfg,
            ctx.cfg.epochs - epoch,
        )
        state.optimizer = optimizer
        state.scheduler = scheduler
        print(
            f"Backbone unfrozen (epoch {epoch + 1}): "
            f"backbone_lr={ctx.cfg.learning_rate * 0.1:.1e}, "
            f"head_lr={ctx.cfg.learning_rate:.1e}, bn_frozen={bn_frozen}"
        )

    t0 = time.time()
    train_loss, train_acc, state.global_step = train_one_epoch(
        state.model,
        ctx.train_loader,
        state.criterion,
        state.optimizer,
        state.scaler,
        ctx.device,
        ctx.cfg.grad_accum_steps,
        use_mixup=ctx.options.use_mixup,
        ema_model=state.ema_model,
        global_step=state.global_step,
        backbone_frozen=(freeze_epochs > 0 and epoch < freeze_epochs),
    )

    val_model = state.ema_model if state.ema_model is not None else state.model
    val_loss, val_acc = evaluate(val_model, ctx.val_loader, state.criterion, ctx.device)
    state.scheduler.step()
    elapsed = time.time() - t0
    lr = float(state.optimizer.param_groups[0]["lr"])

    print(
        f"Epoch {epoch + 1:02d}/{ctx.cfg.epochs} | "
        f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
        f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
        f"lr={lr:.2e} | {elapsed:.1f}s"
    )

    ctx.tracker.log_metrics(
        {
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": lr,
        },
        step=epoch,
    )

    if ctx.cfg.epochs > 10:
        swa_start = max(ctx.options.freeze_epochs + 1, ctx.cfg.epochs - 10)
        if epoch == swa_start:
            state.swa_model = AveragedModel(val_model)
            print(f"SWA started (epoch {epoch + 1})")
        elif epoch > swa_start and state.swa_model is not None:
            state.swa_model.update_parameters(val_model)

    is_improvement, is_tie_break = evaluate_improvement(
        AccMetrics(val_acc=val_acc, train_acc=train_acc),
        AccMetrics(val_acc=state.best_val_acc, train_acc=state.best_train_acc),
    )
    if is_improvement or is_tie_break:
        if is_improvement:
            state.best_val_acc = val_acc
            print(f"  New best model: {ctx.cfg.checkpoint_path}")
        else:
            print(f"  Tie-break best model (train_acc={train_acc:.4f})")
        state.best_train_acc = train_acc
        state.patience_counter = 0
        save_checkpoint(
            ctx.cfg.checkpoint_path,
            val_model,
            epoch=epoch,
            val_acc=val_acc,
            train_acc=train_acc,
            classes=ctx.classes,
            model_name=ctx.model_cfg.model_name,
        )
        return False

    state.patience_counter += 1
    if state.patience_counter >= ctx.cfg.early_stopping_patience:
        print(f"Early stopping ({state.patience_counter} epochs without improvement)")
        return True
    return False


def _finalize_swa(ctx: TrainingContext, state: _LoopState) -> float:
    if state.swa_model is None or len(ctx.train_loader) == 0:
        return state.best_val_acc

    print("Updating SWA BatchNorm statistics...")
    update_bn(ctx.train_loader, state.swa_model, device=ctx.device)
    _, raw_swa_acc = evaluate(state.swa_model, ctx.val_loader, state.criterion, ctx.device)
    swa_val_acc = float(raw_swa_acc)
    print(f"SWA val_acc: {swa_val_acc:.4f}")
    if swa_val_acc > state.best_val_acc:
        save_checkpoint(
            ctx.cfg.checkpoint_path,
            state.swa_model.module,
            epoch=ctx.cfg.epochs - 1,
            val_acc=swa_val_acc,
            train_acc=0.0,
            classes=ctx.classes,
            model_name=ctx.model_cfg.model_name,
        )
        print(f"SWA checkpoint saved: {ctx.cfg.checkpoint_path}")
        return swa_val_acc
    return state.best_val_acc


def run_training(ctx: TrainingContext) -> float:
    """Execute full training, SWA, checkpointing, and tracking lifecycle."""
    ctx.cfg.output_dir.mkdir(parents=True, exist_ok=True)
    state = _init_loop_state(ctx)
    ctx.tracker.start(_build_run_params(ctx))

    try:
        for epoch in range(ctx.cfg.epochs):
            if _run_epoch_step(ctx, state, epoch):
                break

        print(f"\nBest val_acc: {state.best_val_acc:.4f}")
        best_val_acc = _finalize_swa(ctx, state)
        export_model = resolve_export_model(ctx.cfg.checkpoint_path, ctx.model_cfg, ctx.classes)
        ctx.tracker.log_final(
            FinalRunArtifact(
                best_val_acc=best_val_acc,
                best_path=ctx.cfg.checkpoint_path,
                model=export_model,
                model_name=ctx.model_cfg.model_name,
            )
        )
        return best_val_acc
    finally:
        ctx.tracker.finish()
