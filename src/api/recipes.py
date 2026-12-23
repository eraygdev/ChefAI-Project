"""Structured English recipe catalog for all 30 supported ChefAI dish classes."""

from __future__ import annotations

from typing import TypedDict

from src.api.allergens import DISH_ALLERGENS
from src.api.nutrition import NUTRITION_SOURCE, get_nutrition


class Recipe(TypedDict):
    """Structured recipe schema for a supported ChefAI dish."""

    display_name: str
    description: str
    prep_time_min: int
    cook_time_min: int
    servings: str
    ingredients: list[str]
    steps: list[str]


class DishSummary(TypedDict):
    """Summary metadata for the /dishes endpoint."""

    class_name: str
    display_name: str
    allergens: list[str]
    calories_kcal: int
    serving_label: str
    protein_g: float
    carbs_g: float
    fat_g: float
    nutrition_source: str


RECIPES: dict[str, Recipe] = {
    "avokado_tost": {
        "display_name": "Avocado Toast",
        "description": "Crisp toasted whole-wheat sourdough topped with lemon-brightened mashed avocado and extra-virgin olive oil.",
        "prep_time_min": 10,
        "cook_time_min": 5,
        "servings": "2 servings",
        "ingredients": [
            "4 slices whole-wheat sourdough bread",
            "1 ripe avocado",
            "Juice of 1/2 fresh lemon",
            "1 tbsp extra-virgin olive oil",
            "Sea salt, freshly cracked black pepper, and red pepper flakes",
        ],
        "steps": [
            "Toast the whole-wheat bread slices in a toaster or skillet until crisp and golden.",
            "Halve the avocado, remove the pit, and scoop the flesh into a bowl.",
            "Add lemon juice, olive oil, salt, and black pepper, then mash gently with a fork to a chunky texture.",
            "Spread the avocado generously over the warm toast slices.",
            "Finish with red pepper flakes and serve immediately.",
        ],
    },
    "baklava": {
        "display_name": "Baklava",
        "description": "Crisp layers of paper-thin phyllo pastry filled with crushed hazelnuts, brushed with clarified butter, and soaked in light syrup.",
        "prep_time_min": 40,
        "cook_time_min": 45,
        "servings": "12 servings",
        "ingredients": [
            "40 sheets phyllo pastry (egg-enriched)",
            "250 g clarified butter, melted",
            "2 cups coarsely crushed hazelnuts",
            "3 cups granulated sugar",
            "3 cups water",
            "Juice of 1/4 lemon",
        ],
        "steps": [
            "Simmer sugar and water for 15 minutes, add lemon juice, cook 5 minutes more, and let the syrup cool completely.",
            "Brush a baking pan with melted butter and layer half the phyllo sheets, brushing butter every two sheets.",
            "Spread the crushed hazelnuts evenly across the center layer.",
            "Layer the remaining phyllo sheets on top with butter, then slice cleanly into diamonds or squares.",
            "Pour the remaining warm butter over the cuts and bake at 175°C (350°F) for 40–45 minutes until deeply golden.",
            "Ladle the cool syrup evenly over the hot baklava and rest at least 2 hours before serving.",
        ],
    },
    "borek": {
        "display_name": "Börek (Savory Pastry)",
        "description": "Flaky layered Turkish tray pastry filled with white cheese and sautéed beef, baked with a rich milk-and-egg wash.",
        "prep_time_min": 20,
        "cook_time_min": 35,
        "servings": "8 servings",
        "ingredients": [
            "4 sheets Turkish yufka pastry",
            "200 g Turkish white cheese, crumbled",
            "200 g ground beef, sautéed with black pepper",
            "1/2 bunch fresh parsley, finely chopped",
            "1 cup whole milk",
            "1/2 cup sunflower oil",
            "2 eggs (reserve 1 yolk for brushing)",
        ],
        "steps": [
            "Whisk the milk, sunflower oil, and eggs (setting aside 1 yolk) in a bowl.",
            "Combine the crumbled white cheese, sautéed beef, and chopped parsley for the filling.",
            "Line an oiled baking pan with the first yufka sheet, letting the edges overhang, and drizzle with the milk wash.",
            "Layer torn yufka pieces soaked in the wash, spread the filling evenly across the middle, and fold the overhang closed.",
            "Brush the top with the reserved egg yolk, score into squares, and bake at 185°C (365°F) for 35 minutes until crisp and golden.",
        ],
    },
    "bulgur_pilavi": {
        "display_name": "Bulgur Pilaf",
        "description": "Hearty Anatolian coarse bulgur simmered with grated tomatoes, sweet green peppers, onion, and olive oil.",
        "prep_time_min": 10,
        "cook_time_min": 20,
        "servings": "4 servings",
        "ingredients": [
            "2 cups coarse pilaf bulgur",
            "1 medium yellow onion, finely diced",
            "2 green peppers, chopped",
            "2 ripe tomatoes, grated",
            "3 tbsp extra-virgin olive oil",
            "3.5 cups hot water or vegetable stock",
            "Salt and freshly cracked black pepper",
        ],
        "steps": [
            "Sauté the diced onion and green peppers in olive oil until softened.",
            "Stir in the grated tomatoes and cook for 3 minutes until fragrant.",
            "Add the rinsed and drained bulgur and toast for 2 minutes while stirring.",
            "Pour in hot water, season with salt and pepper, cover, and simmer on low heat until liquid is absorbed.",
            "Remove from heat, rest covered for 10 minutes, and fluff gently before serving.",
        ],
    },
    "domates_corbasi": {
        "display_name": "Tomato Soup",
        "description": "Velvety Turkish tomato soup thickened with a light butter-and-flour roux, finished with milk and melted kashar cheese.",
        "prep_time_min": 10,
        "cook_time_min": 25,
        "servings": "4 servings",
        "ingredients": [
            "5 ripe tomatoes, grated",
            "2 tbsp butter",
            "2 tbsp all-purpose wheat flour",
            "1 tbsp tomato paste",
            "4 cups hot water",
            "1/2 cup whole milk",
            "Salt, black pepper, and grated kashar cheese for serving",
        ],
        "steps": [
            "Melt butter in a pot, whisk in the wheat flour, and cook for 2 minutes until lightly toasted.",
            "Stir in tomato paste and grated tomatoes, cooking for 5 minutes.",
            "Gradually pour in hot water while whisking continuously to keep the soup smooth.",
            "Simmer over low heat for 15 minutes, then blend with an immersion blender until velvety.",
            "Stir in milk, salt, and pepper, bring to a gentle simmer, and serve topped with grated kashar cheese.",
        ],
    },
    "etli_nohut": {
        "display_name": "Etli Nohut (Beef & Chickpea Stew)",
        "description": "Slow-simmered Turkish comfort stew combining tender cubed beef and creamy chickpeas in a rich tomato-onion broth.",
        "prep_time_min": 20,
        "cook_time_min": 60,
        "servings": "4 servings",
        "ingredients": [
            "2 cups dried chickpeas, soaked overnight",
            "300 g beef chuck, cut into bite-size cubes",
            "1 large yellow onion, diced",
            "1.5 tbsp tomato paste",
            "3 tbsp olive oil",
            "5 cups hot water",
            "Salt, red pepper flakes, and ground cumin",
        ],
        "steps": [
            "Drain the soaked chickpeas and parboil them in fresh water for 15 minutes, then drain.",
            "Sear the beef cubes in olive oil in a heavy pot until browned and juices reduce.",
            "Add diced onion and sauté until translucent, then stir in tomato paste for 1 minute.",
            "Add the parboiled chickpeas, hot water, salt, cumin, and red pepper flakes.",
            "Simmer covered on low heat for 55–60 minutes (or 25 minutes in a pressure cooker) until tender.",
        ],
    },
    "firin_sebze": {
        "display_name": "Oven-Roasted Vegetables",
        "description": "Colorful medley of seasonal vegetables tossed in extra-virgin olive oil, garlic, and Mediterranean herbs, roasted until caramelized.",
        "prep_time_min": 15,
        "cook_time_min": 30,
        "servings": "4 servings",
        "ingredients": [
            "2 medium potatoes, cubed",
            "1 zucchini and 1 eggplant, cubed",
            "1 carrot and 1 sweet pepper, sliced",
            "3 tbsp extra-virgin olive oil",
            "2 cloves garlic, minced",
            "Salt, black pepper, dried oregano, and rosemary",
        ],
        "steps": [
            "Preheat the oven to 200°C (400°F) and line a sheet pan with parchment paper.",
            "Cut all vegetables into even bite-size pieces so they roast uniformly.",
            "Toss the vegetables with olive oil, minced garlic, salt, pepper, and herbs in a large bowl.",
            "Spread in a single uncrowded layer on the baking sheet.",
            "Roast for 25–30 minutes until tender inside and lightly caramelized on the edges.",
        ],
    },
    "gozleme": {
        "display_name": "Gözleme (Stuffed Flatbread)",
        "description": "Hand-rolled thin wheat flatbread filled with white cheese, seasoned ground beef, and spinach, griddled and brushed with butter.",
        "prep_time_min": 25,
        "cook_time_min": 15,
        "servings": "4 servings",
        "ingredients": [
            "3 cups all-purpose wheat flour",
            "1 cup warm water and 1 tsp salt",
            "150 g Turkish white cheese, crumbled",
            "150 g seasoned cooked ground beef",
            "1 cup chopped fresh spinach",
            "2 tbsp butter for brushing",
        ],
        "steps": [
            "Knead flour, salt, and warm water into a smooth soft dough and rest covered for 15 minutes.",
            "Divide into 4 balls and roll each out very thinly on a lightly floured surface.",
            "Spread cheese, seasoned beef, and chopped spinach over one half, fold over, and press the edges to seal.",
            "Cook on a hot dry griddle or skillet for 2–3 minutes per side until blistered and golden.",
            "Brush hot flatbreads with butter, slice into quarters, and serve warm.",
        ],
    },
    "hamsi_tava": {
        "display_name": "Hamsi Tava (Pan-Fried Anchovies)",
        "description": "Fresh Black Sea anchovies coated in gluten-free yellow cornmeal and pan-fried in a crisp golden wheel.",
        "prep_time_min": 20,
        "cook_time_min": 15,
        "servings": "4 servings",
        "ingredients": [
            "1 kg fresh anchovies, cleaned and deboned",
            "1 cup yellow cornmeal (gluten-free)",
            "1 tsp salt",
            "3 tbsp sunflower oil",
            "Fresh lemon wedges for serving",
        ],
        "steps": [
            "Rinse and thoroughly drain the cleaned anchovies, then season evenly with salt.",
            "Dredge each fish lightly in yellow cornmeal and shake off any excess.",
            "Arrange the anchovies tightly in a circular pattern in a lightly oiled wide skillet.",
            "Pan-fry over medium-high heat for 6–7 minutes until the bottom is crisp and golden.",
            "Flip carefully using a flat plate, add 1 tbsp oil, and fry the second side for 5–6 minutes; serve with lemon.",
        ],
    },
    "izgara_tavuk": {
        "display_name": "Grilled Chicken",
        "description": "Juicy chicken breast marinated with olive oil, garlic, oregano, and paprika, then seared over high heat.",
        "prep_time_min": 15,
        "cook_time_min": 15,
        "servings": "2 servings",
        "ingredients": [
            "500 g boneless skinless chicken breast",
            "2 tbsp extra-virgin olive oil",
            "1 clove garlic, finely grated",
            "1 tsp dried oregano and 1/2 tsp sweet paprika",
            "Salt and freshly cracked black pepper",
        ],
        "steps": [
            "Slice or gently pound the chicken breasts to even thickness.",
            "Whisk olive oil, garlic, oregano, paprika, salt, and pepper, then marinate the chicken for at least 20 minutes.",
            "Preheat a cast-iron grill pan over high heat until lightly smoking.",
            "Grill the chicken for 5–6 minutes per side until well-marked and cooked through.",
            "Rest for 3 minutes before slicing and serving.",
        ],
    },
    "karniyarik": {
        "display_name": "Karnıyarık (Stuffed Eggplant)",
        "description": "Whole tender eggplants split and filled with savory spiced ground beef, tomatoes, and green peppers, baked in tomato sauce.",
        "prep_time_min": 25,
        "cook_time_min": 35,
        "servings": "4 servings",
        "ingredients": [
            "4 medium eggplants, peeled in stripes",
            "300 g ground beef",
            "1 onion and 2 cloves garlic, finely diced",
            "2 green peppers and 2 ripe tomatoes, diced",
            "1 tbsp tomato paste and 3 tbsp olive oil",
            "Salt, black pepper, and chopped parsley",
        ],
        "steps": [
            "Brush striped eggplants with olive oil and roast at 200°C (400°F) for 20 minutes until tender.",
            "Brown the ground beef in a skillet, then sauté onion, garlic, and green peppers until soft.",
            "Stir in diced tomatoes, half the tomato paste, salt, pepper, and parsley; simmer for 5 minutes.",
            "Slit each roasted eggplant lengthwise, gently open a pocket, and spoon in the beef filling.",
            "Whisk the remaining tomato paste with 1 cup hot water, pour into the dish, and bake at 190°C (375°F) for 20 minutes.",
        ],
    },
    "kek": {
        "display_name": "Homemade Hazelnut Cake",
        "description": "Light, tender Turkish tea-time sponge cake made with milk, eggs, and toasted crushed hazelnuts.",
        "prep_time_min": 15,
        "cook_time_min": 40,
        "servings": "8 servings",
        "ingredients": [
            "3 eggs (room temperature)",
            "1 cup granulated sugar",
            "1 cup whole milk",
            "1/2 cup sunflower oil",
            "2.5 cups all-purpose wheat flour",
            "1 tbsp baking powder and 1 tsp vanilla extract",
            "1/2 cup chopped hazelnuts",
        ],
        "steps": [
            "Beat eggs and sugar with a mixer for 4 minutes until pale and fluffy.",
            "Mix in the milk, sunflower oil, and vanilla extract.",
            "Fold in sifted wheat flour, baking powder, and chopped hazelnuts until just smooth.",
            "Pour the batter into a greased and floured bundt or loaf pan.",
            "Bake at 175°C (350°F) for 35–40 minutes until a toothpick inserted in the center comes out clean.",
        ],
    },
    "kisir": {
        "display_name": "Kısır (Bulgur Salad)",
        "description": "Vibrant Turkish fine bulgur salad dressed with tomato-pepper paste, pomegranate molasses, lemon, olive oil, and crisp herbs.",
        "prep_time_min": 20,
        "cook_time_min": 5,
        "servings": "6 servings",
        "ingredients": [
            "2 cups fine bulgur",
            "2 cups boiling water",
            "2 tbsp tomato and red pepper paste",
            "1/3 cup extra-virgin olive oil and 3 tbsp pomegranate molasses",
            "Juice of 1 lemon",
            "2 tomatoes, 1 cucumber, 4 scallions, and 1/2 bunch parsley, finely diced",
            "Salt, cumin, and red pepper flakes",
        ],
        "steps": [
            "Place fine bulgur in a large bowl, pour boiling water over it, cover, and let steam for 10 minutes.",
            "Work in the tomato-pepper paste, olive oil, lemon juice, pomegranate molasses, and spices until evenly colored.",
            "Fold in the diced tomatoes, cucumber, scallions, and parsley.",
            "Adjust seasoning to taste and serve chilled or at room temperature with crisp lettuce leaves.",
        ],
    },
    "kofte": {
        "display_name": "Köfte (Turkish Meatballs)",
        "description": "Juicy pan-seared Turkish beef patties seasoned with grated onion, cumin, breadcrumbs, egg, and a splash of milk.",
        "prep_time_min": 20,
        "cook_time_min": 15,
        "servings": "4 servings",
        "ingredients": [
            "500 g medium-fat ground beef",
            "1 yellow onion, grated and squeezed dry",
            "1 egg",
            "3 tbsp fine breadcrumbs",
            "2 tbsp whole milk",
            "1 tsp cumin, 1/2 tsp black pepper, salt, and chopped parsley",
            "1 tbsp sunflower oil for searing",
        ],
        "steps": [
            "Combine beef, onion, breadcrumbs, egg, milk, parsley, and spices in a bowl and knead thoroughly for 8 minutes.",
            "Cover and chill the mixture in the refrigerator for at least 30 minutes.",
            "Shape into oval patties about 1.5 cm thick.",
            "Sear in a lightly oiled skillet over medium-high heat for 4–5 minutes per side until browned and cooked through.",
            "Serve hot alongside roasted peppers, salad, or pilaf.",
        ],
    },
    "kurabiye": {
        "display_name": "Kurabiye (Hazelnut Butter Cookies)",
        "description": "Melt-in-your-mouth Turkish shortbread-style butter cookies studded with crushed hazelnuts.",
        "prep_time_min": 15,
        "cook_time_min": 18,
        "servings": "16 cookies",
        "ingredients": [
            "125 g unsalted butter, softened",
            "1 egg",
            "1/2 cup powdered sugar",
            "2.5 cups all-purpose wheat flour",
            "1 tsp baking powder and 1 tsp vanilla extract",
            "1/2 cup crushed hazelnuts",
        ],
        "steps": [
            "Cream the softened butter, egg, vanilla, and powdered sugar until smooth.",
            "Gradually incorporate flour and baking powder to form a soft, non-sticky dough.",
            "Fold in the crushed hazelnuts.",
            "Roll walnut-size portions into balls and place on a parchment-lined baking sheet.",
            "Bake at 175°C (350°F) for 15–18 minutes until the edges are lightly golden, then cool on a rack.",
        ],
    },
    "kuru_fasulye": {
        "display_name": "Kuru Fasulye (White Bean & Beef Stew)",
        "description": "Iconic slow-cooked Turkish white bean stew simmered with tender beef cubes, onion, and tomato paste.",
        "prep_time_min": 20,
        "cook_time_min": 55,
        "servings": "4 servings",
        "ingredients": [
            "2 cups dried white beans, soaked overnight",
            "250 g beef chuck, cubed",
            "1 large onion, finely diced",
            "1.5 tbsp tomato paste",
            "3 tbsp olive oil",
            "5 cups hot water, salt, and red pepper flakes",
        ],
        "steps": [
            "Drain the soaked beans, parboil in fresh water for 15 minutes, and drain.",
            "Brown the beef cubes in olive oil in a heavy pot.",
            "Add diced onion and cook until golden, then stir in tomato paste for 1 minute.",
            "Add the parboiled beans, hot water, salt, and red pepper flakes.",
            "Simmer gently covered for 50–55 minutes (or 20 minutes in a pressure cooker) until creamy and tender.",
        ],
    },
    "lahmacun": {
        "display_name": "Lahmacun (Turkish Flatbread)",
        "description": "Crisp, ultra-thin wheat flatbread topped with finely minced spiced beef, tomatoes, peppers, and herbs.",
        "prep_time_min": 30,
        "cook_time_min": 10,
        "servings": "6 flatbreads",
        "ingredients": [
            "3 cups wheat flour, 1 cup warm water, 1 tsp salt",
            "300 g finely ground beef",
            "2 tomatoes, 2 green peppers, and 1 onion, finely minced",
            "1/2 bunch parsley and 2 cloves garlic, minced",
            "1 tbsp tomato paste, 2 tbsp olive oil, paprika, and salt",
        ],
        "steps": [
            "Knead flour, water, and salt into a smooth dough, rest 20 minutes, and divide into 6 balls.",
            "Pulse the vegetables finely and mix with ground beef, tomato paste, olive oil, and spices into a spreadable topping.",
            "Roll each dough ball into a paper-thin round and spread a thin layer of topping edge to edge.",
            "Bake on a preheated baking sheet at 245°C (475°F) for 7–9 minutes until crisp at the edges.",
            "Serve hot rolled up with fresh parsley and squeezed lemon.",
        ],
    },
    "manti": {
        "display_name": "Mantı (Turkish Dumplings)",
        "description": "Hand-pinched tiny beef dumplings served with garlic yogurt and a sizzling paprika-mint butter drizzle.",
        "prep_time_min": 45,
        "cook_time_min": 15,
        "servings": "4 servings",
        "ingredients": [
            "3 cups wheat flour, 1 egg, ~1 cup water, 1 tsp salt",
            "250 g ground beef, 1 grated onion, salt, and black pepper",
            "1.5 cups plain yogurt and 2 cloves crushed garlic",
            "3 tbsp butter, 1 tsp tomato paste, dried mint, and red pepper flakes",
        ],
        "steps": [
            "Knead flour, egg, salt, and water into a firm pasta dough and rest 20 minutes.",
            "Roll the dough thin, cut into small squares, place a pinch of spiced beef in each, and pinch the corners closed.",
            "Boil the dumplings in salted water for 10–12 minutes until tender, then drain.",
            "Spoon garlic yogurt generously over the warm dumplings.",
            "Sizzle tomato paste, dried mint, and red pepper flakes in melted butter and drizzle on top before serving.",
        ],
    },
    "mercimek_corbasi": {
        "display_name": "Red Lentil Soup",
        "description": "Comforting smooth Turkish red lentil soup simmered with onion, carrot, potato, and olive oil, served with fresh lemon.",
        "prep_time_min": 10,
        "cook_time_min": 25,
        "servings": "4 servings",
        "ingredients": [
            "1.5 cups red lentils, rinsed well",
            "1 yellow onion, 1 carrot, and 1 small potato, chopped",
            "2 tbsp olive oil",
            "1 tbsp wheat flour (for body)",
            "6 cups hot water or vegetable stock",
            "Salt, cumin, black pepper, and lemon wedges",
        ],
        "steps": [
            "Sauté chopped onion, carrot, and potato in olive oil for 4 minutes, then stir in wheat flour for 1 minute.",
            "Add the rinsed red lentils and hot water.",
            "Simmer covered over medium-low heat for 20 minutes until lentils and vegetables are completely soft.",
            "Season with salt, cumin, and black pepper, then blend until silky smooth.",
            "Adjust consistency with hot water if needed and serve with fresh lemon wedges.",
        ],
    },
    "midye": {
        "display_name": "Midye Tava (Fried Mussels)",
        "description": "Skewered fresh mussels dipped in a crisp sparkling-water wheat batter and fried golden, served with lemon.",
        "prep_time_min": 20,
        "cook_time_min": 10,
        "servings": "4 servings",
        "ingredients": [
            "500 g fresh shucked mussel meats, cleaned and patted dry",
            "1 cup all-purpose wheat flour",
            "200 ml sparkling mineral water",
            "1 tsp baking soda and 1 tsp salt",
            "Sunflower oil for frying and wooden skewers",
            "Fresh lemon wedges for serving",
        ],
        "steps": [
            "Thread 4–5 dried mussel meats onto each wooden skewer.",
            "Whisk wheat flour, sparkling water, baking soda, and salt into a smooth batter.",
            "Dip each skewer lightly in dry flour, then coat evenly in the batter.",
            "Fry in hot sunflower oil for 3–4 minutes until crisp and golden brown.",
            "Drain on paper towels and serve hot with lemon wedges.",
        ],
    },
    "omlet": {
        "display_name": "Cheese Omelet",
        "description": "Fluffy pan-cooked omelet whisked with a splash of milk, cooked in butter, and folded over melted kashar cheese.",
        "prep_time_min": 5,
        "cook_time_min": 5,
        "servings": "1 serving",
        "ingredients": [
            "3 large eggs",
            "2 tbsp whole milk",
            "1 tbsp butter",
            "20 g grated kashar cheese",
            "Salt, black pepper, and chopped parsley",
        ],
        "steps": [
            "Whisk the eggs, milk, salt, and black pepper until completely combined.",
            "Melt butter in a nonstick skillet over medium heat until foaming.",
            "Pour in the eggs and gently pull the set edges toward the center as it cooks.",
            "Sprinkle grated kashar cheese and parsley over one half while the top is still slightly glossy.",
            "Fold in half, cook 30 seconds more, and slide onto a warm plate.",
        ],
    },
    "pankek": {
        "display_name": "Fluffy Pancakes",
        "description": "Golden, tender breakfast pancakes whisked from milk, eggs, and wheat flour, cooked lightly in a skillet.",
        "prep_time_min": 10,
        "cook_time_min": 15,
        "servings": "3 servings",
        "ingredients": [
            "2 eggs",
            "2 tbsp granulated sugar",
            "1 cup whole milk",
            "1.5 cups all-purpose wheat flour",
            "2 tsp baking powder and 1 tsp vanilla extract",
            "2 tbsp sunflower oil",
        ],
        "steps": [
            "Whisk eggs and sugar together, then add milk, sunflower oil, and vanilla.",
            "Sift in wheat flour and baking powder and stir just until smooth.",
            "Heat a lightly oiled nonstick pan over medium-low heat and ladle batter into rounds.",
            "Flip when bubbles form on the surface and cook 1 minute more until golden.",
            "Serve warm stacked with fresh fruit or honey.",
        ],
    },
    "patates_kizartmasi": {
        "display_name": "French Fries",
        "description": "Crisp golden potato batons soaked to remove excess starch and fried until crunchy outside and fluffy inside.",
        "prep_time_min": 15,
        "cook_time_min": 15,
        "servings": "4 servings",
        "ingredients": [
            "4 medium frying potatoes, peeled and cut into batons",
            "Sunflower oil for deep-frying",
            "1 tsp fine sea salt",
        ],
        "steps": [
            "Soak cut potato batons in cold water for 15 minutes to release excess starch.",
            "Drain thoroughly and pat completely dry with a clean kitchen towel.",
            "Heat sunflower oil in a deep pan to 180°C (355°F) and fry potatoes in batches.",
            "Cook 7–8 minutes until crisp and golden yellow.",
            "Drain on paper towels, toss immediately with sea salt, and serve hot.",
        ],
    },
    "pirinc_pilavi": {
        "display_name": "Turkish Rice Pilaf",
        "description": "Fragrant buttery baldo rice cooked with toasted golden wheat vermicelli for a classic fluffy Turkish side dish.",
        "prep_time_min": 20,
        "cook_time_min": 15,
        "servings": "4 servings",
        "ingredients": [
            "2 cups baldo rice",
            "3 tbsp wheat vermicelli or orzo",
            "3 tbsp butter",
            "3 cups hot water",
            "1 tsp salt and a few drops of lemon juice",
        ],
        "steps": [
            "Soak the rice in warm salted water for 20 minutes, then rinse until water runs clear and drain.",
            "Melt butter in a wide pot and toast the wheat vermicelli until golden brown.",
            "Add the drained rice and stir gently for 3–4 minutes until translucent.",
            "Pour in hot water, salt, and lemon juice; cover and simmer on lowest heat for 12–15 minutes.",
            "Place a paper towel under the lid, rest off heat for 15 minutes, and fluff before serving.",
        ],
    },
    "pizza": {
        "display_name": "Pizza",
        "description": "Crisp yeast-risen wheat crust topped with seasoned tomato sauce, melted mozzarella, and sliced beef sucuk.",
        "prep_time_min": 45,
        "cook_time_min": 15,
        "servings": "4 servings",
        "ingredients": [
            "3 cups wheat flour, 1 cup warm water, 1 tsp instant yeast, 2 tbsp olive oil, 1 tsp salt",
            "1 cup seasoned tomato pizza sauce",
            "200 g shredded mozzarella cheese",
            "100 g sliced Turkish beef sucuk",
        ],
        "steps": [
            "Knead flour, yeast, salt, olive oil, and warm water into a smooth dough and let rise 40 minutes.",
            "Stretch or roll into a thin round on a baking pan and prick lightly with a fork.",
            "Spread tomato sauce evenly, top with shredded mozzarella, and arrange beef sucuk slices.",
            "Bake in a preheated 230°C (450°F) oven for 12–15 minutes until bubbling and golden.",
            "Slice and serve hot.",
        ],
    },
    "simit": {
        "display_name": "Simit (Turkish Sesame Bagel)",
        "description": "Iconic twisted Turkish bread ring dipped in grape molasses water and crusted generously with roasted sesame seeds.",
        "prep_time_min": 50,
        "cook_time_min": 20,
        "servings": "6 simits",
        "ingredients": [
            "4 cups wheat flour",
            "1.5 cups warm water",
            "1 packet instant yeast, 1 tsp salt, 1 tbsp sugar",
            "1/4 cup grape molasses mixed with 1/4 cup water",
            "1.5 cups roasted sesame seeds",
        ],
        "steps": [
            "Knead flour, yeast, sugar, salt, and warm water into a smooth dough and let rise 40 minutes.",
            "Divide into 12 ropes, twist pairs together, and pinch ends to form 6 rings.",
            "Dip each ring into the diluted grape molasses, then coat thoroughly in roasted sesame seeds.",
            "Arrange on a parchment-lined baking sheet and rest 10 minutes.",
            "Bake at 210°C (410°F) for 18–20 minutes until deeply golden and crisp.",
        ],
    },
    "sutlac": {
        "display_name": "Sütlaç (Turkish Rice Pudding)",
        "description": "Creamy chilled milk pudding gently simmered with tender rice, sugar, and cornstarch, dusted with cinnamon.",
        "prep_time_min": 10,
        "cook_time_min": 35,
        "servings": "6 servings",
        "ingredients": [
            "1 liter whole milk",
            "1/2 cup short-grain rice",
            "1.5 cups water",
            "1 cup granulated sugar",
            "2 tbsp cornstarch dissolved in 1/4 cup milk",
            "1 tsp vanilla extract and ground cinnamon for serving",
        ],
        "steps": [
            "Simmer rinsed rice in water on low heat until tender and water is absorbed.",
            "Pour in whole milk, bring to a gentle boil, stir in sugar, and cook 10 minutes.",
            "Whisk in the dissolved cornstarch and vanilla, simmering 5 more minutes until creamy.",
            "Ladle into serving bowls, cool to room temperature, and chill in the refrigerator.",
            "Dust with cinnamon right before serving.",
        ],
    },
    "tavuk_suyu_corba": {
        "display_name": "Chicken Noodle Soup",
        "description": "Restorative Turkish chicken broth soup with shredded chicken, wheat vermicelli, and a bright egg-lemon liaison.",
        "prep_time_min": 15,
        "cook_time_min": 30,
        "servings": "4 servings",
        "ingredients": [
            "2 chicken thighs, poached and shredded",
            "5 cups strained chicken broth",
            "1/3 cup wheat vermicelli",
            "1 tbsp olive oil and 1 tbsp wheat flour",
            "1 egg yolk and juice of 1/2 lemon (liaison)",
            "Salt, black pepper, and chopped parsley",
        ],
        "steps": [
            "Warm olive oil in a pot, stir in wheat flour for 1 minute, and whisk in hot chicken broth.",
            "Add wheat vermicelli and shredded chicken; simmer for 10 minutes until pasta is tender.",
            "Whisk egg yolk and lemon juice in a bowl, tempering slowly with a ladle of hot broth.",
            "Stir the tempered liaison back into the pot over low heat and cook 3 minutes without boiling.",
            "Season with salt, black pepper, and fresh parsley, then serve hot.",
        ],
    },
    "yaprak_sarma": {
        "display_name": "Yaprak Sarma (Stuffed Vine Leaves)",
        "description": "Tender brined grape leaves hand-rolled around spiced rice, minced beef, onion, and olive oil, slow-braised with lemon.",
        "prep_time_min": 45,
        "cook_time_min": 45,
        "servings": "6 servings",
        "ingredients": [
            "350 g brined grape vine leaves, rinsed",
            "1.5 cups short-grain rice, rinsed",
            "200 g ground beef",
            "2 onions, finely diced",
            "1 tbsp tomato paste and 1/3 cup extra-virgin olive oil",
            "Dried mint, black pepper, salt, parsley, and 2 cups hot water",
        ],
        "steps": [
            "Soak brined grape leaves in warm water to remove excess salt, then trim stems.",
            "Mix rice, ground beef, diced onion, tomato paste, olive oil, herbs, and spices thoroughly.",
            "Place a teaspoon of filling near the stem end of each leaf, fold in the sides, and roll tightly.",
            "Pack rolls snugly in a leaf-lined pot, drizzle with olive oil and lemon slices, and pour in hot water.",
            "Weight down with a heatproof plate and simmer covered on low heat for 40–45 minutes until tender.",
        ],
    },
    "zeytinyagli_fasulye": {
        "display_name": "Olive Oil Braised Green Beans",
        "description": "Classic Aegean-style fresh green beans slow-braised in extra-virgin olive oil with sweet onions and ripe tomatoes.",
        "prep_time_min": 20,
        "cook_time_min": 40,
        "servings": "4 servings",
        "ingredients": [
            "500 g fresh green beans, trimmed and snapped",
            "1 large yellow onion, thinly sliced",
            "3 ripe tomatoes, diced",
            "1/3 cup extra-virgin olive oil",
            "2 cloves garlic, sliced",
            "1 tsp sugar, 1 tsp salt, and 1/2 cup hot water",
        ],
        "steps": [
            "Sauté sliced onion and garlic in olive oil in a wide pot until translucent.",
            "Add the trimmed green beans and stir for 5 minutes until bright green.",
            "Layer diced tomatoes, salt, sugar, and hot water on top and cover tightly.",
            "Simmer on low heat for 35–40 minutes until the beans are meltingly tender and sauce thickens.",
            "Let cool covered in the pot; serve at room temperature or lightly chilled.",
        ],
    },
}


def get_recipe(class_name: str) -> Recipe | None:
    """Return the English recipe for a supported dish class, or None if unknown."""
    return RECIPES.get(class_name)


def list_supported_dishes() -> list[DishSummary]:
    """Return sorted metadata for all 30 supported dishes (single source of truth)."""
    items: list[DishSummary] = []
    for class_name in sorted(RECIPES.keys()):
        nutr = get_nutrition(class_name)
        items.append(
            DishSummary(
                class_name=class_name,
                display_name=RECIPES[class_name]["display_name"],
                allergens=list(DISH_ALLERGENS.get(class_name, ())),
                calories_kcal=nutr["calories_kcal"] if nutr is not None else 0,
                serving_label=nutr["serving_label"] if nutr is not None else "",
                protein_g=nutr["protein_g"] if nutr is not None else 0.0,
                carbs_g=nutr["carbs_g"] if nutr is not None else 0.0,
                fat_g=nutr["fat_g"] if nutr is not None else 0.0,
                nutrition_source=nutr["source"] if nutr is not None else NUTRITION_SOURCE,
            )
        )
    return items
