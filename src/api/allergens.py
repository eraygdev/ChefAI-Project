"""Allergen lookup and dish safety evaluation logic."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

SUPPORTED_ALLERGENS: tuple[str, ...] = (
    "gluten",
    "sut",
    "yumurta",
    "et",
    "tavuk",
    "avokado",
    "nohut",
    "balik",
    "findik",
)

# Explicit mapping for all 30 curated ChefAI dish classes using SUPPORTED_ALLERGENS.
# Notes on dishes outside the 9 tracked keys:
# - firin_sebze, patates_kizartmasi, zeytinyagli_fasulye: naturally free of the 9 tracked allergens.
# - midye (midye tava): contains gluten (batter) and balik (used for seafood/shellfish warnings within the 9-key schema).
# - simit: contains gluten; sesame is outside the current 9-key schema.
DISH_ALLERGENS: dict[str, tuple[str, ...]] = {
    "avokado_tost": ("gluten", "avokado"),
    "baklava": ("gluten", "sut", "yumurta", "findik"),
    "borek": ("gluten", "sut", "yumurta", "et"),
    "bulgur_pilavi": ("gluten",),
    "domates_corbasi": ("gluten", "sut"),
    "etli_nohut": ("et", "nohut"),
    "firin_sebze": (),
    "gozleme": ("gluten", "sut", "et"),
    "hamsi_tava": ("balik",),
    "izgara_tavuk": ("tavuk",),
    "karniyarik": ("et",),
    "kek": ("gluten", "sut", "yumurta", "findik"),
    "kisir": ("gluten",),
    "kofte": ("gluten", "sut", "yumurta", "et"),
    "kurabiye": ("gluten", "sut", "yumurta", "findik"),
    "kuru_fasulye": ("et",),
    "lahmacun": ("gluten", "et"),
    "manti": ("gluten", "sut", "yumurta", "et"),
    "mercimek_corbasi": ("gluten",),
    "midye": ("gluten", "balik"),
    "omlet": ("sut", "yumurta"),
    "pankek": ("gluten", "sut", "yumurta"),
    "patates_kizartmasi": (),
    "pirinc_pilavi": ("gluten", "sut"),
    "pizza": ("gluten", "sut", "et"),
    "simit": ("gluten",),
    "sutlac": ("sut",),
    "tavuk_suyu_corba": ("gluten", "yumurta", "tavuk"),
    "yaprak_sarma": ("et",),
    "zeytinyagli_fasulye": (),
}

ALLERGENS: dict[str, list[str]] = {
    allergen: sorted(dish for dish, tags in DISH_ALLERGENS.items() if allergen in tags)
    for allergen in SUPPORTED_ALLERGENS
}

ALLERGEN_LABELS_EN: dict[str, str] = {
    "gluten": "Gluten",
    "sut": "Dairy",
    "yumurta": "Egg",
    "et": "Red Meat",
    "tavuk": "Chicken",
    "avokado": "Avocado",
    "nohut": "Chickpea",
    "balik": "Fish & Seafood",
    "findik": "Tree Nuts",
}

ALLERGEN_ALIASES: dict[str, str] = {
    "dairy": "sut",
    "milk": "sut",
    "egg": "yumurta",
    "eggs": "yumurta",
    "meat": "et",
    "beef": "et",
    "red_meat": "et",
    "red meat": "et",
    "chicken": "tavuk",
    "poultry": "tavuk",
    "avocado": "avokado",
    "chickpea": "nohut",
    "chickpeas": "nohut",
    "fish": "balik",
    "seafood": "balik",
    "shellfish": "balik",
    "fish & seafood": "balik",
    "hazelnut": "findik",
    "hazelnuts": "findik",
    "nuts": "findik",
    "tree_nuts": "findik",
    "tree nuts": "findik",
}

_TR_ASCII_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def normalize_allergen_key(key: str) -> str:
    """Normalize Turkish or English allergen input to canonical ASCII lowercase key."""
    ascii_key = key.translate(_TR_ASCII_MAP).strip().lower()
    return ALLERGEN_ALIASES.get(ascii_key, ascii_key)


def parse_allergens(raw_allergens: str) -> list[str]:
    """Split comma-separated allergen query string."""
    return [item.strip() for item in raw_allergens.split(",") if item.strip()]


def _iter_unique_allergens(user_allergens: Sequence[str]) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    seen_keys: set[str] = set()
    for raw_item in user_allergens:
        norm_key = normalize_allergen_key(raw_item)
        if not norm_key or norm_key in seen_keys:
            continue
        seen_keys.add(norm_key)
        items.append((raw_item, norm_key))
    return items


def evaluate_allergens(
    dish_class: str,
    user_allergens: Sequence[str],
    allergen_map: Mapping[str, Sequence[str]] = ALLERGENS,
) -> list[str]:
    """Return deduplicated allergen warnings for predicted dish class."""
    warnings: list[str] = []
    for raw_item, norm_key in _iter_unique_allergens(user_allergens):
        if norm_key in allergen_map and dish_class in allergen_map[norm_key]:
            warnings.append(f"'{dish_class}' may contain {raw_item}")
    return warnings


def find_unknown_allergens(
    user_allergens: Sequence[str],
    allergen_map: Mapping[str, Sequence[str]] = ALLERGENS,
) -> list[str]:
    """Return user-supplied allergens missing from the tracked allergen map."""
    return [
        raw_item
        for raw_item, norm_key in _iter_unique_allergens(user_allergens)
        if norm_key not in allergen_map
    ]
