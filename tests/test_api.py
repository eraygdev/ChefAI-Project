from __future__ import annotations

import asyncio
import io

import pytest
import torch
import torch.nn as nn
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient
from PIL import Image
from starlette.datastructures import Headers

from src.api import main as api_main
from src.api.allergens import (
    ALLERGENS,
    DISH_ALLERGENS,
    SUPPORTED_ALLERGENS,
    evaluate_allergens,
    normalize_allergen_key,
)
from src.api.nutrition import NUTRITION_CATALOG
from src.api.recipes import RECIPES
from src.models.config import FALLBACK_CLASSES


class _StubModel(nn.Module):
    def __init__(self, target_idx: int, num_classes: int) -> None:
        super().__init__()
        self.target_idx = target_idx
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.full((x.size(0), self.num_classes), -5.0, device=x.device)
        logits[:, self.target_idx] = 5.0
        return logits


def _make_upload(data: bytes, content_type: str = "image/jpeg") -> UploadFile:
    headers = Headers({"content-type": content_type})
    return UploadFile(file=io.BytesIO(data), filename="test.jpg", headers=headers)


def _sample_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 80, 40)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.parametrize(
    ("raw_key", "expected"),
    [
        ("Süt", "sut"),
        ("Fındık", "findik"),
        (" GLUTEN ", "gluten"),
        ("ÇĞIÖŞÜ", "cgiosu"),
    ],
)
def test_normalize_allergen_key(raw_key: str, expected: str) -> None:
    assert normalize_allergen_key(raw_key) == expected


def test_load_image_rejects_invalid_and_oversized() -> None:
    bad_type = _make_upload(b"abc", content_type="text/plain")
    with pytest.raises(HTTPException) as exc_type:
        asyncio.run(api_main._load_image(bad_type))
    assert exc_type.value.status_code == 400

    empty_file = _make_upload(b"")
    with pytest.raises(HTTPException) as exc_empty:
        asyncio.run(api_main._load_image(empty_file))
    assert exc_empty.value.status_code == 400

    oversized = _make_upload(b"x" * (api_main.MAX_UPLOAD_BYTES + 1))
    with pytest.raises(HTTPException) as exc_big:
        asyncio.run(api_main._load_image(oversized))
    assert exc_big.value.status_code == 413


def test_predict_and_check_allergy(monkeypatch: pytest.MonkeyPatch) -> None:
    classes = ["baklava", "firin_sebze", "omlet"]
    monkeypatch.setattr(api_main, "IDX_TO_CLASS_ACTIVE", dict(enumerate(classes)))
    monkeypatch.setattr(api_main, "MODEL", _StubModel(target_idx=0, num_classes=len(classes)))

    pred = asyncio.run(api_main.predict(_make_upload(_sample_jpeg_bytes())))
    assert pred.class_name == "baklava"
    assert len(pred.top5) == 3

    unsafe_res = asyncio.run(
        api_main.check_allergy(_make_upload(_sample_jpeg_bytes()), allergens="Süt,fındık")
    )
    assert unsafe_res.safe is False
    assert len(unsafe_res.warnings) == 2

    safe_res = asyncio.run(
        api_main.check_allergy(_make_upload(_sample_jpeg_bytes()), allergens="balik")
    )
    assert safe_res.safe is True
    assert safe_res.warnings == []
    assert safe_res.unknown_allergens == []

    unknown_res = asyncio.run(
        api_main.check_allergy(_make_upload(_sample_jpeg_bytes()), allergens="kivi")
    )
    assert unknown_res.safe is False
    assert unknown_res.warnings == []
    assert unknown_res.unknown_allergens == ["kivi"]


def test_health_reports_weights_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_main, "MODEL", _StubModel(target_idx=0, num_classes=3))
    monkeypatch.setattr(api_main, "WEIGHTS_LOADED", False)
    status_fallback = asyncio.run(api_main.health())
    assert status_fallback["status"] == "ok"
    assert status_fallback["model_loaded"] is True
    assert status_fallback["weights_loaded"] is False

    monkeypatch.setattr(api_main, "WEIGHTS_LOADED", True)
    status_ready = asyncio.run(api_main.health())
    assert status_ready["weights_loaded"] is True
    assert "model_name" in status_ready
    assert "num_classes" in status_ready


def test_all_30_classes_covered_in_allergen_mapping() -> None:
    assert len(FALLBACK_CLASSES) == 30
    assert set(DISH_ALLERGENS.keys()) == set(FALLBACK_CLASSES)

    supported = set(SUPPORTED_ALLERGENS)
    for dish, keys in DISH_ALLERGENS.items():
        assert set(keys).issubset(supported), f"Unsupported allergen key in {dish}: {keys}"

    for key in SUPPORTED_ALLERGENS:
        expected = sorted(d for d, tags in DISH_ALLERGENS.items() if key in tags)
        assert ALLERGENS[key] == expected

    # Spot-check warning & safe responses across diverse dishes
    assert len(evaluate_allergens("baklava", ["gluten", "findik"])) == 2
    assert evaluate_allergens("hamsi_tava", ["sut", "avokado"]) == []
    assert len(evaluate_allergens("hamsi_tava", ["balik"])) == 1
    assert len(evaluate_allergens("midye", ["gluten", "balik"])) == 2
    assert evaluate_allergens("firin_sebze", list(SUPPORTED_ALLERGENS)) == []
    assert evaluate_allergens("zeytinyagli_fasulye", list(SUPPORTED_ALLERGENS)) == []


def test_root_ui_and_static_assets_served() -> None:
    client = TestClient(api_main.app)

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "text/html" in root_res.headers["content-type"]
    cache_ctrl = root_res.headers.get("cache-control", "")
    assert "no-store" in cache_ctrl and "no-cache" in cache_ctrl
    assert "ChefAI" in root_res.text
    assert "Analyze Dish" in root_res.text
    assert "Calorie Tracker" in root_res.text
    assert "Dish Library" in root_res.text

    expected_css = f"/static/styles.css?v={api_main.ASSET_VERSION}"
    expected_js = f"/static/app.js?v={api_main.ASSET_VERSION}"
    assert expected_css in root_res.text
    assert expected_js in root_res.text

    css_res = client.get(expected_css)
    assert css_res.status_code == 200
    assert "text/css" in css_res.headers["content-type"]
    assert "max-age=86400" in css_res.headers.get("cache-control", "")

    js_res = client.get(expected_js)
    assert js_res.status_code == 200
    assert "javascript" in js_res.headers["content-type"]
    assert "max-age=86400" in js_res.headers.get("cache-control", "")

    unversioned_css = client.get("/static/styles.css")
    assert unversioned_css.status_code == 200
    assert "no-cache" in unversioned_css.headers.get("cache-control", "")


def test_all_30_classes_have_complete_english_recipes_and_math_consistent_nutrition() -> None:
    assert set(RECIPES.keys()) == set(FALLBACK_CLASSES)
    assert set(NUTRITION_CATALOG.keys()) == set(FALLBACK_CLASSES)

    for cls in FALLBACK_CLASSES:
        recipe = RECIPES[cls]
        assert recipe["display_name"].strip(), f"Empty display_name for {cls}"
        assert recipe["description"].strip(), f"Empty description for {cls}"
        assert recipe["prep_time_min"] > 0
        assert recipe["cook_time_min"] > 0
        assert len(recipe["ingredients"]) >= 3
        assert len(recipe["steps"]) >= 4

        nutr = NUTRITION_CATALOG[cls]
        breakdown = nutr["ingredients_breakdown"]
        assert len(breakdown) >= 2, f"Too few ingredients in nutrition for {cls}"
        assert nutr["serving_size_g"] > 0
        assert nutr["calories_kcal"] > 0
        sum_g = sum(item["amount_g"] for item in breakdown)
        sum_kcal = sum(item["calories_kcal"] for item in breakdown)
        assert int(round(sum_g)) == nutr["serving_size_g"], f"Weight mismatch for {cls}"
        assert abs(sum_kcal - nutr["calories_kcal"]) <= 1.5, f"Kcal mismatch for {cls}"


def test_dishes_recipes_and_nutrition_endpoints() -> None:
    client = TestClient(api_main.app)

    dishes_res = client.get("/dishes")
    assert dishes_res.status_code == 200
    dishes_data = dishes_res.json()
    assert len(dishes_data) == 30
    avokado = next(d for d in dishes_data if d["class_name"] == "avokado_tost")
    assert avokado["display_name"] == "Avocado Toast"
    assert avokado["calories_kcal"] > 0
    assert avokado["serving_label"]

    baklava_res = client.get("/recipes/baklava")
    assert baklava_res.status_code == 200
    assert baklava_res.json()["display_name"] == "Baklava"
    assert client.get("/recipes/unknown_xyz").status_code == 404

    nutr_res = client.get("/nutrition/avokado_tost")
    assert nutr_res.status_code == 200
    nutr_data = nutr_res.json()
    assert nutr_data["calories_kcal"] > 0
    assert len(nutr_data["ingredients_breakdown"]) >= 3
    assert client.get("/nutrition/unknown_xyz").status_code == 404


def test_english_allergen_aliases_work_alongside_canonical_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert normalize_allergen_key("dairy") == "sut"
    assert normalize_allergen_key("seafood") == "balik"
    assert normalize_allergen_key("nuts") == "findik"
    assert normalize_allergen_key("avocado") == "avokado"

    classes = ["avokado_tost", "baklava", "midye"]
    monkeypatch.setattr(api_main, "IDX_TO_CLASS_ACTIVE", dict(enumerate(classes)))
    monkeypatch.setattr(api_main, "MODEL", _StubModel(target_idx=1, num_classes=len(classes)))

    en_res = asyncio.run(
        api_main.check_allergy(_make_upload(_sample_jpeg_bytes()), allergens="dairy,nuts")
    )
    assert en_res.recognized is True
    assert en_res.safe is False
    assert len(en_res.warnings) == 2

    tr_res = asyncio.run(
        api_main.check_allergy(_make_upload(_sample_jpeg_bytes()), allergens="sut,findik")
    )
    assert tr_res.safe is False
    assert len(tr_res.warnings) == 2


class _UniformStubModel(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.size(0), self.num_classes), device=x.device)


def test_recognized_and_unrecognized_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    classes = ["baklava", "firin_sebze", "omlet"]
    monkeypatch.setattr(api_main, "IDX_TO_CLASS_ACTIVE", dict(enumerate(classes)))

    # High-confidence recognized prediction
    monkeypatch.setattr(api_main, "MODEL", _StubModel(target_idx=0, num_classes=len(classes)))
    pred_ok = asyncio.run(api_main.predict(_make_upload(_sample_jpeg_bytes())))
    assert pred_ok.recognized is True
    assert pred_ok.display_name == "Baklava"
    assert pred_ok.recipe is not None
    assert pred_ok.recipe["display_name"] == "Baklava"
    assert pred_ok.nutrition is not None
    assert len(pred_ok.nutrition["ingredients_breakdown"]) >= 3
    assert pred_ok.message is None

    # Low-confidence unrecognized prediction (confidence = 1/3 < 0.50)
    monkeypatch.setattr(api_main, "MODEL", _UniformStubModel(num_classes=len(classes)))
    pred_unk = asyncio.run(api_main.predict(_make_upload(_sample_jpeg_bytes())))
    assert pred_unk.recognized is False
    assert pred_unk.recipe is None
    assert pred_unk.nutrition is None
    assert pred_unk.display_name is None
    assert pred_unk.message is not None and "Dish not found" in pred_unk.message

    allergy_unk = asyncio.run(
        api_main.check_allergy(_make_upload(_sample_jpeg_bytes()), allergens="seafood")
    )
    assert allergy_unk.recognized is False
    assert allergy_unk.safe is False
    assert allergy_unk.recipe is None
    assert allergy_unk.nutrition is None
    assert allergy_unk.message is not None and "Dish not found" in allergy_unk.message
