from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.config import ModelConfig, TrainConfig
from src.models.engine import evaluate, mix_batch, train_one_epoch
from src.models.model import (
    build_model,
    get_target_layer,
    load_model_from_checkpoint,
    save_checkpoint,
)
from src.models.trainer import (
    AccMetrics,
    NullTracker,
    TrainingContext,
    TrainOptions,
    evaluate_improvement,
    run_training,
)


def test_save_and_load_checkpoint(tmp_path: Path) -> None:
    classes = ["baklava", "borek", "kofte", "pizza"]
    cfg = ModelConfig(num_classes=len(classes), pretrained=False, image_size=64)
    model = build_model(
        model_name=cfg.model_name,
        num_classes=cfg.num_classes,
        pretrained=False,
    )
    ckpt_path = tmp_path / "model.pt"
    save_checkpoint(ckpt_path, model, epoch=2, val_acc=0.85, train_acc=0.90, classes=classes)

    loaded, loaded_classes, ckpt = load_model_from_checkpoint(
        ckpt_path, cfg, classes, torch.device("cpu")
    )
    assert loaded_classes == classes
    assert ckpt["val_acc"] == pytest.approx(0.85)
    out = loaded(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, len(classes))


def test_mix_batch_preserves_shape() -> None:
    images = torch.randn(4, 3, 32, 32)
    labels = torch.tensor([0, 1, 2, 3])

    plain_x, plain_y, info = mix_batch(images, labels, use_mixup=False, use_cutmix=False)
    assert info is None
    assert torch.equal(plain_x, images)
    assert torch.equal(plain_y, labels)

    mixed_x, _, mix_info = mix_batch(images, labels, use_mixup=True, use_cutmix=True)
    assert mix_info is not None
    assert mixed_x.shape == images.shape


def test_evaluate_improvement_tie_break() -> None:
    best = AccMetrics(val_acc=0.80, train_acc=0.70)
    assert evaluate_improvement(AccMetrics(val_acc=0.85, train_acc=0.60), best) == (True, False)
    assert evaluate_improvement(AccMetrics(val_acc=0.80, train_acc=0.75), best) == (False, True)
    assert evaluate_improvement(AccMetrics(val_acc=0.75, train_acc=0.90), best) == (False, False)


def test_train_one_epoch_and_run_training(tmp_path: Path) -> None:
    classes = ["baklava", "borek", "kofte", "pizza"]
    images = torch.randn(8, 3, 64, 64)
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        TensorDataset(images, labels),
        batch_size=4,
    )

    model_cfg = ModelConfig(num_classes=len(classes), pretrained=False, image_size=64)
    train_cfg = TrainConfig(
        epochs=2,
        batch_size=4,
        grad_accum_steps=1,
        mixed_precision=False,
        output_dir=tmp_path,
        checkpoint_name="best_test.pt",
    )
    ctx = TrainingContext(
        cfg=train_cfg,
        model_cfg=model_cfg,
        options=TrainOptions(use_mixup=False, use_ema=True, freeze_epochs=1),
        device=torch.device("cpu"),
        train_loader=loader,
        val_loader=loader,
        classes=classes,
        tracker=NullTracker(),
    )
    best_acc = run_training(ctx)
    assert 0.0 <= best_acc <= 1.0
    assert (tmp_path / "best_test.pt").exists()

    model = build_model(model_cfg.model_name, num_classes=len(classes), pretrained=False)
    criterion = torch.nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss, acc, step = train_one_epoch(
        model,
        loader,
        criterion,
        opt,
        scaler=None,
        device=torch.device("cpu"),
        accum_steps=1,
        use_mixup=False,
    )
    val_loss, val_acc = evaluate(model, loader, criterion, torch.device("cpu"))
    assert loss >= 0.0 and val_loss >= 0.0
    assert 0.0 <= acc <= 1.0 and 0.0 <= val_acc <= 1.0
    assert step == 0


@pytest.mark.parametrize("model_name", ["tf_efficientnetv2_b0.in1k", "resnet50"])
def test_multi_backbone_instantiation_and_gradcam_target(model_name: str) -> None:
    model = build_model(model_name=model_name, num_classes=4, pretrained=False)
    model.eval()
    target_layer = get_target_layer(model)
    assert isinstance(target_layer, torch.nn.Module)
    out = model(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 4)


def test_checkpoint_metadata_roundtrip_and_legacy_fallback(tmp_path: Path) -> None:
    classes = ["baklava", "borek", "kofte", "pizza"]
    resnet = build_model(model_name="resnet50", num_classes=len(classes), pretrained=False)
    resnet_ckpt = tmp_path / "resnet50.pt"
    save_checkpoint(
        resnet_ckpt,
        resnet,
        epoch=5,
        val_acc=0.88,
        train_acc=0.91,
        classes=classes,
        model_name="resnet50",
    )

    # Default ModelConfig points to tf_efficientnetv2_b0.in1k, but loader must read resnet50 from checkpoint
    default_cfg = ModelConfig(num_classes=len(classes), pretrained=False, image_size=64)
    loaded_resnet, loaded_classes, ckpt = load_model_from_checkpoint(
        resnet_ckpt, default_cfg, classes, torch.device("cpu")
    )
    assert ckpt["model_name"] == "resnet50"
    assert loaded_classes == classes
    assert loaded_resnet(torch.randn(1, 3, 64, 64)).shape == (1, len(classes))

    # Legacy checkpoint without model_name falls back gracefully to default ModelConfig.model_name
    effnet = build_model(
        model_name=default_cfg.model_name, num_classes=len(classes), pretrained=False
    )
    legacy_ckpt = tmp_path / "legacy.pt"
    torch.save(
        {
            "epoch": 1,
            "model_state": effnet.state_dict(),
            "val_acc": 0.80,
            "train_acc": 0.82,
            "num_classes": len(classes),
            "classes": classes,
        },
        legacy_ckpt,
    )
    loaded_legacy, legacy_classes, _ = load_model_from_checkpoint(
        legacy_ckpt, default_cfg, classes, torch.device("cpu")
    )
    assert legacy_classes == classes
    assert loaded_legacy(torch.randn(1, 3, 64, 64)).shape == (1, len(classes))
