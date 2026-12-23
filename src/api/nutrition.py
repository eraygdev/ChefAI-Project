"""Programmatic ingredient-level calorie and macronutrient calculator for all 30 ChefAI dishes.

All dish totals (serving_size_g, calories_kcal, calories_per_100g, protein_g, carbs_g,
fat_g, fiber_g) are computed programmatically as the exact weighted sum of their ingredients
using per-100g reference values attributed to TürKomp (Turkish National Food Composition
Database), Republic of Türkiye Ministry of Health (TÜBER), and USDA FoodData Central.
"""

from __future__ import annotations

from typing import TypedDict


class IngredientRef(TypedDict):
    """Per-100g nutritional reference for a base culinary ingredient."""

    kcal_per_100g: float
    protein_per_100g: float
    carbs_per_100g: float
    fat_per_100g: float
    fiber_per_100g: float
    reference_source: str


class DishIngredientSpec(TypedDict):
    """Per-serving ingredient specification for a dish."""

    ingredient_key: str
    display_name: str
    amount_g: float
    household_measure: str


class DishNutritionSpec(TypedDict):
    """Raw per-serving specification used to compute dish nutrition."""

    serving_label: str
    ingredients: list[DishIngredientSpec]


class IngredientBreakdownItem(TypedDict):
    """Computed per-ingredient calorie and macro contribution."""

    name: str
    household_measure: str
    amount_g: float
    kcal_per_100g: float
    calories_kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float
    calorie_share_pct: float
    reference_source: str


class DishNutrition(TypedDict):
    """Full dish nutrition payload with transparent ingredient breakdown."""

    serving_label: str
    serving_size_g: int
    calories_kcal: int
    calories_per_100g: int
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float
    calculation_method: str
    source: str
    source_url: str
    ingredients_breakdown: list[IngredientBreakdownItem]


TURKOMP = "TürKomp (Turkish National Food Composition Database)"
MOH_TUBER = "MoH TÜBER Reference"
USDA = "USDA FoodData Central"

NUTRITION_SOURCE = "TürKomp & Republic of Türkiye Ministry of Health (TÜBER)"
NUTRITION_SOURCE_URL = "https://www.turkomp.gov.tr"
CALCULATION_METHOD = "Ingredient-level weighted sum: Σ (grams × kcal/100g ÷ 100)"

# Republic of Türkiye Ministry of Health (TÜBER) adult daily reference values
DAILY_REFERENCE_INTAKE: dict[str, int] = {
    "calories_kcal": 2000,
    "protein_g": 50,
    "carbs_g": 260,
    "fat_g": 65,
    "fiber_g": 25,
}

INGREDIENT_NUTRITION_PER_100G: dict[str, IngredientRef] = {
    "whole_wheat_bread": {
        "kcal_per_100g": 247.0,
        "protein_per_100g": 10.7,
        "carbs_per_100g": 43.1,
        "fat_per_100g": 3.4,
        "fiber_per_100g": 6.8,
        "reference_source": TURKOMP,
    },
    "avocado": {
        "kcal_per_100g": 160.0,
        "protein_per_100g": 2.0,
        "carbs_per_100g": 8.5,
        "fat_per_100g": 14.7,
        "fiber_per_100g": 6.7,
        "reference_source": USDA,
    },
    "olive_oil": {
        "kcal_per_100g": 884.0,
        "protein_per_100g": 0.0,
        "carbs_per_100g": 0.0,
        "fat_per_100g": 100.0,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "sunflower_oil": {
        "kcal_per_100g": 884.0,
        "protein_per_100g": 0.0,
        "carbs_per_100g": 0.0,
        "fat_per_100g": 100.0,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "butter": {
        "kcal_per_100g": 717.0,
        "protein_per_100g": 0.9,
        "carbs_per_100g": 0.1,
        "fat_per_100g": 81.1,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "lemon_juice": {
        "kcal_per_100g": 22.0,
        "protein_per_100g": 0.4,
        "carbs_per_100g": 6.9,
        "fat_per_100g": 0.2,
        "fiber_per_100g": 0.3,
        "reference_source": TURKOMP,
    },
    "wheat_flour": {
        "kcal_per_100g": 364.0,
        "protein_per_100g": 10.3,
        "carbs_per_100g": 76.3,
        "fat_per_100g": 1.0,
        "fiber_per_100g": 2.7,
        "reference_source": TURKOMP,
    },
    "phyllo_dough": {
        "kcal_per_100g": 299.0,
        "protein_per_100g": 7.1,
        "carbs_per_100g": 52.6,
        "fat_per_100g": 6.0,
        "fiber_per_100g": 1.9,
        "reference_source": TURKOMP,
    },
    "hazelnuts": {
        "kcal_per_100g": 628.0,
        "protein_per_100g": 15.0,
        "carbs_per_100g": 16.7,
        "fat_per_100g": 60.8,
        "fiber_per_100g": 9.7,
        "reference_source": TURKOMP,
    },
    "sugar": {
        "kcal_per_100g": 387.0,
        "protein_per_100g": 0.0,
        "carbs_per_100g": 100.0,
        "fat_per_100g": 0.0,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "white_cheese": {
        "kcal_per_100g": 264.0,
        "protein_per_100g": 14.2,
        "carbs_per_100g": 4.1,
        "fat_per_100g": 21.3,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "kashar_cheese": {
        "kcal_per_100g": 353.0,
        "protein_per_100g": 27.0,
        "carbs_per_100g": 1.4,
        "fat_per_100g": 26.6,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "mozzarella": {
        "kcal_per_100g": 280.0,
        "protein_per_100g": 27.5,
        "carbs_per_100g": 3.1,
        "fat_per_100g": 17.1,
        "fiber_per_100g": 0.0,
        "reference_source": USDA,
    },
    "whole_milk": {
        "kcal_per_100g": 61.0,
        "protein_per_100g": 3.2,
        "carbs_per_100g": 4.8,
        "fat_per_100g": 3.3,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "yogurt": {
        "kcal_per_100g": 61.0,
        "protein_per_100g": 3.5,
        "carbs_per_100g": 4.7,
        "fat_per_100g": 3.3,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "egg": {
        "kcal_per_100g": 143.0,
        "protein_per_100g": 12.6,
        "carbs_per_100g": 0.7,
        "fat_per_100g": 9.5,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "ground_beef": {
        "kcal_per_100g": 232.0,
        "protein_per_100g": 19.4,
        "carbs_per_100g": 0.0,
        "fat_per_100g": 17.0,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "beef_chuck": {
        "kcal_per_100g": 215.0,
        "protein_per_100g": 21.0,
        "carbs_per_100g": 0.0,
        "fat_per_100g": 14.3,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "beef_sucuk": {
        "kcal_per_100g": 332.0,
        "protein_per_100g": 19.5,
        "carbs_per_100g": 2.0,
        "fat_per_100g": 27.5,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "chicken_breast": {
        "kcal_per_100g": 165.0,
        "protein_per_100g": 31.0,
        "carbs_per_100g": 0.0,
        "fat_per_100g": 3.6,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "chicken_thigh": {
        "kcal_per_100g": 177.0,
        "protein_per_100g": 24.8,
        "carbs_per_100g": 0.0,
        "fat_per_100g": 8.2,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "anchovies": {
        "kcal_per_100g": 131.0,
        "protein_per_100g": 20.4,
        "carbs_per_100g": 0.0,
        "fat_per_100g": 4.8,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "mussels": {
        "kcal_per_100g": 86.0,
        "protein_per_100g": 11.9,
        "carbs_per_100g": 3.7,
        "fat_per_100g": 2.2,
        "fiber_per_100g": 0.0,
        "reference_source": TURKOMP,
    },
    "bulgur_cooked": {
        "kcal_per_100g": 118.0,
        "protein_per_100g": 3.8,
        "carbs_per_100g": 24.6,
        "fat_per_100g": 0.4,
        "fiber_per_100g": 4.5,
        "reference_source": TURKOMP,
    },
    "rice_cooked": {
        "kcal_per_100g": 130.0,
        "protein_per_100g": 2.7,
        "carbs_per_100g": 28.2,
        "fat_per_100g": 0.3,
        "fiber_per_100g": 0.4,
        "reference_source": TURKOMP,
    },
    "orzo_dry": {
        "kcal_per_100g": 356.0,
        "protein_per_100g": 12.5,
        "carbs_per_100g": 71.0,
        "fat_per_100g": 1.5,
        "fiber_per_100g": 3.2,
        "reference_source": TURKOMP,
    },
    "cornmeal": {
        "kcal_per_100g": 362.0,
        "protein_per_100g": 8.1,
        "carbs_per_100g": 76.9,
        "fat_per_100g": 3.6,
        "fiber_per_100g": 7.3,
        "reference_source": TURKOMP,
    },
    "cornstarch": {
        "kcal_per_100g": 381.0,
        "protein_per_100g": 0.3,
        "carbs_per_100g": 91.3,
        "fat_per_100g": 0.1,
        "fiber_per_100g": 0.9,
        "reference_source": USDA,
    },
    "breadcrumbs": {
        "kcal_per_100g": 395.0,
        "protein_per_100g": 13.4,
        "carbs_per_100g": 72.0,
        "fat_per_100g": 5.3,
        "fiber_per_100g": 4.5,
        "reference_source": TURKOMP,
    },
    "chickpeas_cooked": {
        "kcal_per_100g": 164.0,
        "protein_per_100g": 8.9,
        "carbs_per_100g": 27.4,
        "fat_per_100g": 2.6,
        "fiber_per_100g": 7.6,
        "reference_source": TURKOMP,
    },
    "white_beans_cooked": {
        "kcal_per_100g": 139.0,
        "protein_per_100g": 9.7,
        "carbs_per_100g": 25.1,
        "fat_per_100g": 0.4,
        "fiber_per_100g": 6.3,
        "reference_source": TURKOMP,
    },
    "red_lentils_dry": {
        "kcal_per_100g": 352.0,
        "protein_per_100g": 24.6,
        "carbs_per_100g": 63.4,
        "fat_per_100g": 1.1,
        "fiber_per_100g": 10.7,
        "reference_source": TURKOMP,
    },
    "tomato": {
        "kcal_per_100g": 18.0,
        "protein_per_100g": 0.9,
        "carbs_per_100g": 3.9,
        "fat_per_100g": 0.2,
        "fiber_per_100g": 1.2,
        "reference_source": TURKOMP,
    },
    "tomato_paste": {
        "kcal_per_100g": 82.0,
        "protein_per_100g": 4.3,
        "carbs_per_100g": 18.9,
        "fat_per_100g": 0.5,
        "fiber_per_100g": 4.1,
        "reference_source": TURKOMP,
    },
    "onion": {
        "kcal_per_100g": 40.0,
        "protein_per_100g": 1.1,
        "carbs_per_100g": 9.3,
        "fat_per_100g": 0.1,
        "fiber_per_100g": 1.7,
        "reference_source": TURKOMP,
    },
    "green_pepper": {
        "kcal_per_100g": 20.0,
        "protein_per_100g": 0.9,
        "carbs_per_100g": 4.6,
        "fat_per_100g": 0.2,
        "fiber_per_100g": 1.7,
        "reference_source": TURKOMP,
    },
    "potato": {
        "kcal_per_100g": 77.0,
        "protein_per_100g": 2.0,
        "carbs_per_100g": 17.5,
        "fat_per_100g": 0.1,
        "fiber_per_100g": 2.2,
        "reference_source": TURKOMP,
    },
    "eggplant": {
        "kcal_per_100g": 25.0,
        "protein_per_100g": 1.0,
        "carbs_per_100g": 5.9,
        "fat_per_100g": 0.2,
        "fiber_per_100g": 3.0,
        "reference_source": TURKOMP,
    },
    "zucchini": {
        "kcal_per_100g": 17.0,
        "protein_per_100g": 1.2,
        "carbs_per_100g": 3.1,
        "fat_per_100g": 0.3,
        "fiber_per_100g": 1.0,
        "reference_source": TURKOMP,
    },
    "carrot": {
        "kcal_per_100g": 41.0,
        "protein_per_100g": 0.9,
        "carbs_per_100g": 9.6,
        "fat_per_100g": 0.2,
        "fiber_per_100g": 2.8,
        "reference_source": TURKOMP,
    },
    "green_beans": {
        "kcal_per_100g": 31.0,
        "protein_per_100g": 1.8,
        "carbs_per_100g": 7.0,
        "fat_per_100g": 0.2,
        "fiber_per_100g": 2.7,
        "reference_source": TURKOMP,
    },
    "spinach": {
        "kcal_per_100g": 23.0,
        "protein_per_100g": 2.9,
        "carbs_per_100g": 3.6,
        "fat_per_100g": 0.4,
        "fiber_per_100g": 2.2,
        "reference_source": TURKOMP,
    },
    "vine_leaves": {
        "kcal_per_100g": 69.0,
        "protein_per_100g": 4.3,
        "carbs_per_100g": 11.7,
        "fat_per_100g": 2.0,
        "fiber_per_100g": 6.4,
        "reference_source": TURKOMP,
    },
    "cucumber": {
        "kcal_per_100g": 15.0,
        "protein_per_100g": 0.7,
        "carbs_per_100g": 3.6,
        "fat_per_100g": 0.1,
        "fiber_per_100g": 0.5,
        "reference_source": TURKOMP,
    },
    "parsley": {
        "kcal_per_100g": 36.0,
        "protein_per_100g": 3.0,
        "carbs_per_100g": 6.3,
        "fat_per_100g": 0.8,
        "fiber_per_100g": 3.3,
        "reference_source": TURKOMP,
    },
    "sesame_seeds": {
        "kcal_per_100g": 573.0,
        "protein_per_100g": 17.7,
        "carbs_per_100g": 23.4,
        "fat_per_100g": 49.7,
        "fiber_per_100g": 11.8,
        "reference_source": TURKOMP,
    },
    "grape_molasses": {
        "kcal_per_100g": 293.0,
        "protein_per_100g": 0.4,
        "carbs_per_100g": 73.0,
        "fat_per_100g": 0.1,
        "fiber_per_100g": 0.0,
        "reference_source": MOH_TUBER,
    },
    "pomegranate_molasses": {
        "kcal_per_100g": 270.0,
        "protein_per_100g": 0.5,
        "carbs_per_100g": 67.0,
        "fat_per_100g": 0.0,
        "fiber_per_100g": 0.0,
        "reference_source": MOH_TUBER,
    },
    "water_broth": {
        "kcal_per_100g": 0.0,
        "protein_per_100g": 0.0,
        "carbs_per_100g": 0.0,
        "fat_per_100g": 0.0,
        "fiber_per_100g": 0.0,
        "reference_source": MOH_TUBER,
    },
}


DISH_NUTRITION_SPECS: dict[str, DishNutritionSpec] = {
    "avokado_tost": {
        "serving_label": "1 serving (150 g)",
        "ingredients": [
            {
                "ingredient_key": "whole_wheat_bread",
                "display_name": "Whole-wheat sourdough bread",
                "amount_g": 65,
                "household_measure": "2 slices",
            },
            {
                "ingredient_key": "avocado",
                "display_name": "Fresh ripe avocado",
                "amount_g": 70,
                "household_measure": "1/2 medium",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Extra-virgin olive oil",
                "amount_g": 7,
                "household_measure": "1.5 tsp",
            },
            {
                "ingredient_key": "lemon_juice",
                "display_name": "Fresh lemon juice",
                "amount_g": 8,
                "household_measure": "1.5 tsp",
            },
        ],
    },
    "baklava": {
        "serving_label": "2 pieces (85 g)",
        "ingredients": [
            {
                "ingredient_key": "phyllo_dough",
                "display_name": "Phyllo pastry sheets",
                "amount_g": 30,
                "household_measure": "10 thin layers",
            },
            {
                "ingredient_key": "hazelnuts",
                "display_name": "Crushed hazelnuts",
                "amount_g": 18,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "butter",
                "display_name": "Clarified butter",
                "amount_g": 14,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "sugar",
                "display_name": "Simple sugar syrup solids",
                "amount_g": 20,
                "household_measure": "1.5 tbsp",
            },
            {
                "ingredient_key": "egg",
                "display_name": "Egg (in phyllo dough)",
                "amount_g": 3,
                "household_measure": "trace in dough",
            },
        ],
    },
    "borek": {
        "serving_label": "1 large slice (140 g)",
        "ingredients": [
            {
                "ingredient_key": "phyllo_dough",
                "display_name": "Yufka pastry sheets",
                "amount_g": 55,
                "household_measure": "1/2 sheet",
            },
            {
                "ingredient_key": "white_cheese",
                "display_name": "Turkish white cheese",
                "amount_g": 25,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "ground_beef",
                "display_name": "Sautéed ground beef",
                "amount_g": 25,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "whole_milk",
                "display_name": "Whole milk (wash)",
                "amount_g": 15,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "egg",
                "display_name": "Egg (wash)",
                "amount_g": 12,
                "household_measure": "1/4 egg",
            },
            {
                "ingredient_key": "sunflower_oil",
                "display_name": "Sunflower oil",
                "amount_g": 8,
                "household_measure": "1.5 tsp",
            },
        ],
    },
    "bulgur_pilavi": {
        "serving_label": "1 serving (200 g)",
        "ingredients": [
            {
                "ingredient_key": "bulgur_cooked",
                "display_name": "Cooked coarse bulgur",
                "amount_g": 145,
                "household_measure": "1 cup cooked",
            },
            {
                "ingredient_key": "tomato",
                "display_name": "Grated ripe tomato",
                "amount_g": 25,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "onion",
                "display_name": "Diced yellow onion",
                "amount_g": 12,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "green_pepper",
                "display_name": "Green pepper",
                "amount_g": 10,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Extra-virgin olive oil",
                "amount_g": 8,
                "household_measure": "1.5 tsp",
            },
        ],
    },
    "domates_corbasi": {
        "serving_label": "1 bowl (250 g)",
        "ingredients": [
            {
                "ingredient_key": "tomato",
                "display_name": "Grated ripe tomatoes",
                "amount_g": 110,
                "household_measure": "1 medium",
            },
            {
                "ingredient_key": "water_broth",
                "display_name": "Water / vegetable broth",
                "amount_g": 85,
                "household_measure": "1/3 cup",
            },
            {
                "ingredient_key": "whole_milk",
                "display_name": "Whole milk",
                "amount_g": 25,
                "household_measure": "1.5 tbsp",
            },
            {
                "ingredient_key": "wheat_flour",
                "display_name": "Wheat flour (roux)",
                "amount_g": 10,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "butter",
                "display_name": "Butter",
                "amount_g": 8,
                "household_measure": "1.5 tsp",
            },
            {
                "ingredient_key": "kashar_cheese",
                "display_name": "Grated kashar cheese topping",
                "amount_g": 12,
                "household_measure": "1.5 tbsp",
            },
        ],
    },
    "etli_nohut": {
        "serving_label": "1 bowl (250 g)",
        "ingredients": [
            {
                "ingredient_key": "chickpeas_cooked",
                "display_name": "Simmered chickpeas",
                "amount_g": 125,
                "household_measure": "3/4 cup cooked",
            },
            {
                "ingredient_key": "beef_chuck",
                "display_name": "Braised beef cubes",
                "amount_g": 55,
                "household_measure": "1/3 cup",
            },
            {
                "ingredient_key": "water_broth",
                "display_name": "Cooking broth",
                "amount_g": 35,
                "household_measure": "2.5 tbsp",
            },
            {
                "ingredient_key": "onion",
                "display_name": "Sautéed onion",
                "amount_g": 18,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "tomato_paste",
                "display_name": "Tomato paste",
                "amount_g": 10,
                "household_measure": "2 tsp",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Olive oil",
                "amount_g": 7,
                "household_measure": "1.5 tsp",
            },
        ],
    },
    "firin_sebze": {
        "serving_label": "1 serving (220 g)",
        "ingredients": [
            {
                "ingredient_key": "potato",
                "display_name": "Roasted potato cubes",
                "amount_g": 70,
                "household_measure": "1/2 medium",
            },
            {
                "ingredient_key": "zucchini",
                "display_name": "Roasted zucchini",
                "amount_g": 45,
                "household_measure": "1/3 medium",
            },
            {
                "ingredient_key": "eggplant",
                "display_name": "Roasted eggplant",
                "amount_g": 40,
                "household_measure": "1/3 medium",
            },
            {
                "ingredient_key": "carrot",
                "display_name": "Roasted carrot",
                "amount_g": 30,
                "household_measure": "1/2 small",
            },
            {
                "ingredient_key": "green_pepper",
                "display_name": "Roasted sweet pepper",
                "amount_g": 25,
                "household_measure": "1/2 pepper",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Extra-virgin olive oil",
                "amount_g": 10,
                "household_measure": "2 tsp",
            },
        ],
    },
    "gozleme": {
        "serving_label": "1 flatbread (180 g)",
        "ingredients": [
            {
                "ingredient_key": "wheat_flour",
                "display_name": "Wheat flour dough",
                "amount_g": 75,
                "household_measure": "2/3 cup",
            },
            {
                "ingredient_key": "water_broth",
                "display_name": "Water (in dough)",
                "amount_g": 30,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "white_cheese",
                "display_name": "Turkish white cheese",
                "amount_g": 25,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "ground_beef",
                "display_name": "Seasoned ground beef",
                "amount_g": 25,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "spinach",
                "display_name": "Chopped fresh spinach",
                "amount_g": 17,
                "household_measure": "1/2 cup",
            },
            {
                "ingredient_key": "butter",
                "display_name": "Brushed butter",
                "amount_g": 8,
                "household_measure": "1.5 tsp",
            },
        ],
    },
    "hamsi_tava": {
        "serving_label": "1 serving (175 g)",
        "ingredients": [
            {
                "ingredient_key": "anchovies",
                "display_name": "Fresh Black Sea anchovies",
                "amount_g": 140,
                "household_measure": "12-15 fish",
            },
            {
                "ingredient_key": "cornmeal",
                "display_name": "Yellow cornmeal coating",
                "amount_g": 20,
                "household_measure": "2.5 tbsp",
            },
            {
                "ingredient_key": "sunflower_oil",
                "display_name": "Pan-frying sunflower oil",
                "amount_g": 10,
                "household_measure": "2 tsp",
            },
            {
                "ingredient_key": "lemon_juice",
                "display_name": "Fresh lemon juice",
                "amount_g": 5,
                "household_measure": "1 tsp",
            },
        ],
    },
    "izgara_tavuk": {
        "serving_label": "1 serving (170 g)",
        "ingredients": [
            {
                "ingredient_key": "chicken_breast",
                "display_name": "Grilled chicken breast",
                "amount_g": 160,
                "household_measure": "1 medium fillet",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Marinade olive oil",
                "amount_g": 10,
                "household_measure": "2 tsp",
            },
        ],
    },
    "karniyarik": {
        "serving_label": "1 stuffed eggplant (220 g)",
        "ingredients": [
            {
                "ingredient_key": "eggplant",
                "display_name": "Whole roasted eggplant",
                "amount_g": 100,
                "household_measure": "1 medium",
            },
            {
                "ingredient_key": "ground_beef",
                "display_name": "Seasoned ground beef",
                "amount_g": 65,
                "household_measure": "1/3 cup",
            },
            {
                "ingredient_key": "tomato",
                "display_name": "Diced ripe tomato",
                "amount_g": 22,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "onion",
                "display_name": "Diced onion",
                "amount_g": 14,
                "household_measure": "1.5 tbsp",
            },
            {
                "ingredient_key": "green_pepper",
                "display_name": "Green pepper",
                "amount_g": 10,
                "household_measure": "1/2 pepper",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Olive oil",
                "amount_g": 9,
                "household_measure": "2 tsp",
            },
        ],
    },
    "kek": {
        "serving_label": "1 slice (85 g)",
        "ingredients": [
            {
                "ingredient_key": "wheat_flour",
                "display_name": "All-purpose wheat flour",
                "amount_g": 28,
                "household_measure": "3.5 tbsp",
            },
            {
                "ingredient_key": "sugar",
                "display_name": "Granulated sugar",
                "amount_g": 18,
                "household_measure": "1.5 tbsp",
            },
            {
                "ingredient_key": "whole_milk",
                "display_name": "Whole milk",
                "amount_g": 15,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "egg",
                "display_name": "Whole egg",
                "amount_g": 12,
                "household_measure": "1/4 egg",
            },
            {
                "ingredient_key": "sunflower_oil",
                "display_name": "Sunflower oil",
                "amount_g": 7,
                "household_measure": "1.5 tsp",
            },
            {
                "ingredient_key": "hazelnuts",
                "display_name": "Chopped hazelnuts",
                "amount_g": 5,
                "household_measure": "1 tsp",
            },
        ],
    },
    "kisir": {
        "serving_label": "1 serving (190 g)",
        "ingredients": [
            {
                "ingredient_key": "bulgur_cooked",
                "display_name": "Hydrated fine bulgur",
                "amount_g": 115,
                "household_measure": "3/4 cup",
            },
            {
                "ingredient_key": "tomato",
                "display_name": "Diced tomato",
                "amount_g": 25,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "cucumber",
                "display_name": "Diced cucumber",
                "amount_g": 18,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "parsley",
                "display_name": "Fresh parsley & scallions",
                "amount_g": 10,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "tomato_paste",
                "display_name": "Tomato & pepper paste",
                "amount_g": 8,
                "household_measure": "1.5 tsp",
            },
            {
                "ingredient_key": "pomegranate_molasses",
                "display_name": "Pomegranate molasses",
                "amount_g": 6,
                "household_measure": "1 tsp",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Extra-virgin olive oil",
                "amount_g": 8,
                "household_measure": "1.5 tsp",
            },
        ],
    },
    "kofte": {
        "serving_label": "4 meatballs (150 g)",
        "ingredients": [
            {
                "ingredient_key": "ground_beef",
                "display_name": "Medium-fat ground beef",
                "amount_g": 105,
                "household_measure": "4 patties base",
            },
            {
                "ingredient_key": "breadcrumbs",
                "display_name": "Fine breadcrumbs",
                "amount_g": 12,
                "household_measure": "1.5 tbsp",
            },
            {
                "ingredient_key": "onion",
                "display_name": "Grated onion",
                "amount_g": 12,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "egg",
                "display_name": "Egg binder",
                "amount_g": 10,
                "household_measure": "1/5 egg",
            },
            {
                "ingredient_key": "whole_milk",
                "display_name": "Whole milk (for soaking)",
                "amount_g": 6,
                "household_measure": "1 tsp",
            },
            {
                "ingredient_key": "sunflower_oil",
                "display_name": "Pan-searing oil",
                "amount_g": 5,
                "household_measure": "1 tsp",
            },
        ],
    },
    "kurabiye": {
        "serving_label": "2 cookies (60 g)",
        "ingredients": [
            {
                "ingredient_key": "wheat_flour",
                "display_name": "All-purpose wheat flour",
                "amount_g": 26,
                "household_measure": "3 tbsp",
            },
            {
                "ingredient_key": "butter",
                "display_name": "Butter",
                "amount_g": 13,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "sugar",
                "display_name": "Powdered sugar",
                "amount_g": 10,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "hazelnuts",
                "display_name": "Crushed hazelnuts",
                "amount_g": 6,
                "household_measure": "1.5 tsp",
            },
            {
                "ingredient_key": "egg",
                "display_name": "Egg",
                "amount_g": 5,
                "household_measure": "1/10 egg",
            },
        ],
    },
    "kuru_fasulye": {
        "serving_label": "1 bowl (250 g)",
        "ingredients": [
            {
                "ingredient_key": "white_beans_cooked",
                "display_name": "Simmered white beans",
                "amount_g": 135,
                "household_measure": "3/4 cup cooked",
            },
            {
                "ingredient_key": "beef_chuck",
                "display_name": "Braised beef cubes",
                "amount_g": 45,
                "household_measure": "1/4 cup",
            },
            {
                "ingredient_key": "water_broth",
                "display_name": "Tomato stew broth",
                "amount_g": 35,
                "household_measure": "2.5 tbsp",
            },
            {
                "ingredient_key": "onion",
                "display_name": "Sautéed onion",
                "amount_g": 18,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "tomato_paste",
                "display_name": "Tomato paste",
                "amount_g": 10,
                "household_measure": "2 tsp",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Olive oil",
                "amount_g": 7,
                "household_measure": "1.5 tsp",
            },
        ],
    },
    "lahmacun": {
        "serving_label": "1 flatbread (160 g)",
        "ingredients": [
            {
                "ingredient_key": "wheat_flour",
                "display_name": "Thin wheat dough",
                "amount_g": 65,
                "household_measure": "1/2 cup flour",
            },
            {
                "ingredient_key": "ground_beef",
                "display_name": "Spiced minced beef",
                "amount_g": 45,
                "household_measure": "3 tbsp",
            },
            {
                "ingredient_key": "tomato",
                "display_name": "Finely chopped tomato",
                "amount_g": 20,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "onion",
                "display_name": "Finely chopped onion",
                "amount_g": 12,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "green_pepper",
                "display_name": "Green pepper & parsley",
                "amount_g": 8,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "tomato_paste",
                "display_name": "Tomato paste",
                "amount_g": 5,
                "household_measure": "1 tsp",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Olive oil",
                "amount_g": 5,
                "household_measure": "1 tsp",
            },
        ],
    },
    "manti": {
        "serving_label": "1 bowl (220 g)",
        "ingredients": [
            {
                "ingredient_key": "wheat_flour",
                "display_name": "Dumpling pasta dough",
                "amount_g": 65,
                "household_measure": "1/2 cup dry eq.",
            },
            {
                "ingredient_key": "ground_beef",
                "display_name": "Spiced beef filling",
                "amount_g": 50,
                "household_measure": "3 tbsp",
            },
            {
                "ingredient_key": "yogurt",
                "display_name": "Garlic yogurt sauce",
                "amount_g": 75,
                "household_measure": "1/3 cup",
            },
            {
                "ingredient_key": "egg",
                "display_name": "Egg (in pasta dough)",
                "amount_g": 12,
                "household_measure": "1/4 egg",
            },
            {
                "ingredient_key": "butter",
                "display_name": "Paprika-mint melted butter",
                "amount_g": 12,
                "household_measure": "2.5 tsp",
            },
            {
                "ingredient_key": "tomato_paste",
                "display_name": "Tomato paste (sauce)",
                "amount_g": 6,
                "household_measure": "1 tsp",
            },
        ],
    },
    "mercimek_corbasi": {
        "serving_label": "1 bowl (250 g)",
        "ingredients": [
            {
                "ingredient_key": "red_lentils_dry",
                "display_name": "Red lentils (dry equivalent)",
                "amount_g": 45,
                "household_measure": "1/4 cup dry",
            },
            {
                "ingredient_key": "water_broth",
                "display_name": "Water / vegetable broth",
                "amount_g": 145,
                "household_measure": "2/3 cup",
            },
            {
                "ingredient_key": "onion",
                "display_name": "Yellow onion",
                "amount_g": 20,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "carrot",
                "display_name": "Carrot",
                "amount_g": 15,
                "household_measure": "1.5 tbsp",
            },
            {
                "ingredient_key": "potato",
                "display_name": "Potato",
                "amount_g": 13,
                "household_measure": "1.5 tbsp",
            },
            {
                "ingredient_key": "wheat_flour",
                "display_name": "Wheat flour (thickener)",
                "amount_g": 5,
                "household_measure": "1.5 tsp",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Olive oil",
                "amount_g": 7,
                "household_measure": "1.5 tsp",
            },
        ],
    },
    "midye": {
        "serving_label": "1 skewer serving (150 g)",
        "ingredients": [
            {
                "ingredient_key": "mussels",
                "display_name": "Fresh mussel meats",
                "amount_g": 100,
                "household_measure": "12-14 mussels",
            },
            {
                "ingredient_key": "wheat_flour",
                "display_name": "Crispy wheat batter",
                "amount_g": 28,
                "household_measure": "3.5 tbsp",
            },
            {
                "ingredient_key": "sunflower_oil",
                "display_name": "Absorbed frying oil",
                "amount_g": 17,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "lemon_juice",
                "display_name": "Fresh lemon juice",
                "amount_g": 5,
                "household_measure": "1 tsp",
            },
        ],
    },
    "omlet": {
        "serving_label": "1 omelet (180 g)",
        "ingredients": [
            {
                "ingredient_key": "egg",
                "display_name": "Fresh whole eggs",
                "amount_g": 135,
                "household_measure": "2.5 large eggs",
            },
            {
                "ingredient_key": "kashar_cheese",
                "display_name": "Melted kashar cheese",
                "amount_g": 20,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "whole_milk",
                "display_name": "Whole milk",
                "amount_g": 15,
                "household_measure": "1 tbsp",
            },
            {
                "ingredient_key": "butter",
                "display_name": "Pan butter",
                "amount_g": 10,
                "household_measure": "2 tsp",
            },
        ],
    },
    "pankek": {
        "serving_label": "3 pancakes (150 g)",
        "ingredients": [
            {
                "ingredient_key": "wheat_flour",
                "display_name": "All-purpose wheat flour",
                "amount_g": 50,
                "household_measure": "1/3 cup",
            },
            {
                "ingredient_key": "whole_milk",
                "display_name": "Whole milk",
                "amount_g": 55,
                "household_measure": "1/4 cup",
            },
            {
                "ingredient_key": "egg",
                "display_name": "Whole egg",
                "amount_g": 28,
                "household_measure": "1/2 egg",
            },
            {
                "ingredient_key": "sugar",
                "display_name": "Granulated sugar",
                "amount_g": 10,
                "household_measure": "2.5 tsp",
            },
            {
                "ingredient_key": "sunflower_oil",
                "display_name": "Sunflower oil",
                "amount_g": 7,
                "household_measure": "1.5 tsp",
            },
        ],
    },
    "patates_kizartmasi": {
        "serving_label": "1 medium portion (150 g)",
        "ingredients": [
            {
                "ingredient_key": "potato",
                "display_name": "Russet/frying potatoes",
                "amount_g": 132,
                "household_measure": "1 large potato",
            },
            {
                "ingredient_key": "sunflower_oil",
                "display_name": "Absorbed frying oil",
                "amount_g": 18,
                "household_measure": "1.2 tbsp",
            },
        ],
    },
    "pirinc_pilavi": {
        "serving_label": "1 serving (180 g)",
        "ingredients": [
            {
                "ingredient_key": "rice_cooked",
                "display_name": "Steamed baldo rice",
                "amount_g": 152,
                "household_measure": "1 cup cooked",
            },
            {
                "ingredient_key": "orzo_dry",
                "display_name": "Toasted wheat vermicelli/orzo",
                "amount_g": 16,
                "household_measure": "1.5 tbsp",
            },
            {
                "ingredient_key": "butter",
                "display_name": "Butter",
                "amount_g": 12,
                "household_measure": "2.5 tsp",
            },
        ],
    },
    "pizza": {
        "serving_label": "2 slices (190 g)",
        "ingredients": [
            {
                "ingredient_key": "wheat_flour",
                "display_name": "Baked wheat pizza crust",
                "amount_g": 85,
                "household_measure": "2 slice base",
            },
            {
                "ingredient_key": "mozzarella",
                "display_name": "Mozzarella cheese",
                "amount_g": 45,
                "household_measure": "1/3 cup shredded",
            },
            {
                "ingredient_key": "tomato",
                "display_name": "Seasoned tomato sauce",
                "amount_g": 32,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "beef_sucuk",
                "display_name": "Sliced beef sucuk",
                "amount_g": 22,
                "household_measure": "6 slices",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Olive oil",
                "amount_g": 6,
                "household_measure": "1 tsp",
            },
        ],
    },
    "simit": {
        "serving_label": "1 whole ring (100 g)",
        "ingredients": [
            {
                "ingredient_key": "wheat_flour",
                "display_name": "Baked wheat dough",
                "amount_g": 78,
                "household_measure": "1 ring base",
            },
            {
                "ingredient_key": "sesame_seeds",
                "display_name": "Roasted sesame seeds",
                "amount_g": 14,
                "household_measure": "1.5 tbsp",
            },
            {
                "ingredient_key": "grape_molasses",
                "display_name": "Grape molasses glaze",
                "amount_g": 8,
                "household_measure": "1.5 tsp",
            },
        ],
    },
    "sutlac": {
        "serving_label": "1 bowl (200 g)",
        "ingredients": [
            {
                "ingredient_key": "whole_milk",
                "display_name": "Whole milk",
                "amount_g": 145,
                "household_measure": "2/3 cup",
            },
            {
                "ingredient_key": "rice_cooked",
                "display_name": "Simmered short-grain rice",
                "amount_g": 28,
                "household_measure": "2 tbsp cooked",
            },
            {
                "ingredient_key": "sugar",
                "display_name": "Granulated sugar",
                "amount_g": 22,
                "household_measure": "1.5 tbsp",
            },
            {
                "ingredient_key": "cornstarch",
                "display_name": "Cornstarch thickener",
                "amount_g": 5,
                "household_measure": "1.5 tsp",
            },
        ],
    },
    "tavuk_suyu_corba": {
        "serving_label": "1 bowl (250 g)",
        "ingredients": [
            {
                "ingredient_key": "water_broth",
                "display_name": "Strained chicken broth",
                "amount_g": 165,
                "household_measure": "2/3 cup",
            },
            {
                "ingredient_key": "chicken_thigh",
                "display_name": "Shredded poached chicken",
                "amount_g": 45,
                "household_measure": "1/3 cup",
            },
            {
                "ingredient_key": "orzo_dry",
                "display_name": "Wheat vermicelli",
                "amount_g": 18,
                "household_measure": "1.5 tbsp",
            },
            {
                "ingredient_key": "egg",
                "display_name": "Egg yolk liaison",
                "amount_g": 8,
                "household_measure": "1/2 yolk",
            },
            {
                "ingredient_key": "wheat_flour",
                "display_name": "Wheat flour (roux)",
                "amount_g": 5,
                "household_measure": "1.5 tsp",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Olive oil",
                "amount_g": 5,
                "household_measure": "1 tsp",
            },
            {
                "ingredient_key": "lemon_juice",
                "display_name": "Fresh lemon juice",
                "amount_g": 4,
                "household_measure": "1 tsp",
            },
        ],
    },
    "yaprak_sarma": {
        "serving_label": "6 stuffed leaves (180 g)",
        "ingredients": [
            {
                "ingredient_key": "rice_cooked",
                "display_name": "Seasoned rice filling",
                "amount_g": 80,
                "household_measure": "1/2 cup cooked",
            },
            {
                "ingredient_key": "vine_leaves",
                "display_name": "Brined grape vine leaves",
                "amount_g": 38,
                "household_measure": "6 leaves",
            },
            {
                "ingredient_key": "ground_beef",
                "display_name": "Minced beef filling",
                "amount_g": 30,
                "household_measure": "2 tbsp",
            },
            {
                "ingredient_key": "onion",
                "display_name": "Finely diced onion",
                "amount_g": 16,
                "household_measure": "1.5 tbsp",
            },
            {
                "ingredient_key": "tomato_paste",
                "display_name": "Tomato paste",
                "amount_g": 6,
                "household_measure": "1 tsp",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Extra-virgin olive oil",
                "amount_g": 10,
                "household_measure": "2 tsp",
            },
        ],
    },
    "zeytinyagli_fasulye": {
        "serving_label": "1 serving (220 g)",
        "ingredients": [
            {
                "ingredient_key": "green_beans",
                "display_name": "Fresh green beans",
                "amount_g": 125,
                "household_measure": "1 cup",
            },
            {
                "ingredient_key": "tomato",
                "display_name": "Diced ripe tomatoes",
                "amount_g": 55,
                "household_measure": "1/2 medium",
            },
            {
                "ingredient_key": "onion",
                "display_name": "Sliced yellow onion",
                "amount_g": 26,
                "household_measure": "2.5 tbsp",
            },
            {
                "ingredient_key": "olive_oil",
                "display_name": "Extra-virgin olive oil",
                "amount_g": 12,
                "household_measure": "2.5 tsp",
            },
            {
                "ingredient_key": "sugar",
                "display_name": "Pinch of sugar",
                "amount_g": 2,
                "household_measure": "1/2 tsp",
            },
        ],
    },
}


def _compute_dish_nutrition(spec: DishNutritionSpec) -> DishNutrition:
    raw_rows: list[tuple[DishIngredientSpec, IngredientRef, float, float, float, float, float]] = []
    total_g = 0.0
    total_kcal = 0.0
    total_protein = 0.0
    total_carbs = 0.0
    total_fat = 0.0
    total_fiber = 0.0

    for item in spec["ingredients"]:
        ref = INGREDIENT_NUTRITION_PER_100G[item["ingredient_key"]]
        grams = float(item["amount_g"])
        factor = grams / 100.0

        kcal = round(ref["kcal_per_100g"] * factor, 1)
        protein = round(ref["protein_per_100g"] * factor, 1)
        carbs = round(ref["carbs_per_100g"] * factor, 1)
        fat = round(ref["fat_per_100g"] * factor, 1)
        fiber = round(ref["fiber_per_100g"] * factor, 1)

        total_g += grams
        total_kcal += kcal
        total_protein += protein
        total_carbs += carbs
        total_fat += fat
        total_fiber += fiber
        raw_rows.append((item, ref, kcal, protein, carbs, fat, fiber))

    breakdown: list[IngredientBreakdownItem] = []
    for item, ref, kcal, protein, carbs, fat, fiber in raw_rows:
        share_pct = round((kcal / total_kcal) * 100.0, 1) if total_kcal > 0 else 0.0
        breakdown.append(
            IngredientBreakdownItem(
                name=item["display_name"],
                household_measure=item["household_measure"],
                amount_g=round(float(item["amount_g"]), 1),
                kcal_per_100g=round(ref["kcal_per_100g"], 1),
                calories_kcal=kcal,
                protein_g=protein,
                carbs_g=carbs,
                fat_g=fat,
                fiber_g=fiber,
                calorie_share_pct=share_pct,
                reference_source=ref["reference_source"],
            )
        )

    serving_size_g = int(round(total_g))
    calories_kcal = int(round(total_kcal))
    calories_per_100g = int(round((total_kcal / total_g) * 100.0)) if total_g > 0 else 0

    return DishNutrition(
        serving_label=spec["serving_label"],
        serving_size_g=serving_size_g,
        calories_kcal=calories_kcal,
        calories_per_100g=calories_per_100g,
        protein_g=round(total_protein, 1),
        carbs_g=round(total_carbs, 1),
        fat_g=round(total_fat, 1),
        fiber_g=round(total_fiber, 1),
        calculation_method=CALCULATION_METHOD,
        source=NUTRITION_SOURCE,
        source_url=NUTRITION_SOURCE_URL,
        ingredients_breakdown=breakdown,
    )


NUTRITION_CATALOG: dict[str, DishNutrition] = {
    class_name: _compute_dish_nutrition(spec) for class_name, spec in DISH_NUTRITION_SPECS.items()
}


def get_nutrition(class_name: str) -> DishNutrition | None:
    """Return programmatic ingredient-level nutrition for a dish class, or None if unknown."""
    return NUTRITION_CATALOG.get(class_name)
