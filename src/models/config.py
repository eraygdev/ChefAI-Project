"""ChefAI model and training configurations."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from src.utils import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_SEED,
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    list_class_dirs,
)

STAGING_DIR_NAMES: set[str] = {"removed", "removed_v1", "suspicious", "reports"}

FALLBACK_CLASSES: list[str] = [
    "avokado_tost",
    "baklava",
    "borek",
    "bulgur_pilavi",
    "domates_corbasi",
    "etli_nohut",
    "firin_sebze",
    "gozleme",
    "hamsi_tava",
    "izgara_tavuk",
    "karniyarik",
    "kek",
    "kisir",
    "kofte",
    "kurabiye",
    "kuru_fasulye",
    "lahmacun",
    "manti",
    "mercimek_corbasi",
    "midye",
    "omlet",
    "pankek",
    "patates_kizartmasi",
    "pirinc_pilavi",
    "pizza",
    "simit",
    "sutlac",
    "tavuk_suyu_corba",
    "yaprak_sarma",
    "zeytinyagli_fasulye",
]


def _discover_classes() -> list[str]:
    """Return sorted class names from data/raw/, fallback to default 30 classes."""
    classes = [p.name for p in list_class_dirs(RAW_DIR, exclude=STAGING_DIR_NAMES)]
    return classes if classes else sorted(FALLBACK_CLASSES)


CLASSES: list[str] = _discover_classes()
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = dict(enumerate(CLASSES))


@dataclass
class ModelConfig:
    model_name: str = "tf_efficientnetv2_b0.in1k"
    num_classes: int = NUM_CLASSES
    pretrained: bool = True
    dropout: float = 0.2
    image_size: int = 224


@dataclass
class TrainConfig:
    # Data
    data_dir: Path = PROCESSED_DIR
    num_workers: int = 2  # Windows-safe worker count for 16GB RAM
    pin_memory: bool = True

    # Training
    epochs: int = 50
    batch_size: int = 32
    grad_accum_steps: int = 1  # Effective batch size = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    label_smoothing: float = 0.1
    early_stopping_patience: int = 12

    # Optimizations
    mixed_precision: bool = True

    # Paths
    output_dir: Path = MODELS_DIR
    checkpoint_name: str = DEFAULT_CHECKPOINT_PATH.name

    # MLflow
    mlflow_tracking_uri: str = field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )
    mlflow_experiment: str = "chefai-food-classification"
    mlflow_run_name: str = ""

    # Seed
    seed: int = DEFAULT_SEED

    @property
    def checkpoint_path(self) -> Path:
        return self.output_dir / self.checkpoint_name
