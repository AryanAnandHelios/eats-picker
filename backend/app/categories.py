"""Our cuisine list, and maps onto it from Yelp categories and Google place types.

The model learns one vector per cuisine (not per restaurant), so every
restaurant, whether it comes from the Yelp training data or from Google Places
at demo time, has to be described as a set of cuisines from CUISINES.

Three ways a place gets a cuisine:

1. Its Yelp categories (YELP_CATEGORY_MAP) or Google types (GOOGLE_TYPE_MAP).
2. Name rules (NAME_RULES): Yelp has no "Pho" or "Korean BBQ" category, so a
   Vietnamese place called "Pho Saigon" would otherwise never count as Pho.
3. Combination rules (COMBO_RULES): for example Vietnamese + Noodles -> Pho.

Labels that are dietary needs rather than cuisines (Halal, Kosher, Gluten-Free)
are deliberately not cuisines: they are hard filters handled elsewhere.
"""

from __future__ import annotations

import re
from typing import Iterable

# ---------------------------------------------------------------------------
# The cuisine list (order is stable: indexes are used in the trained vectors).
# ---------------------------------------------------------------------------

CUISINES: tuple[str, ...] = (
    # American and comfort
    "American", "New American", "Southern", "Soul Food", "Cajun & Creole", "BBQ",
    "Burgers", "Hot Dogs", "Chicken Wings", "Fried Chicken", "Sandwiches", "Delis",
    "Cheesesteaks", "Diners", "Comfort Food", "Steakhouse", "Seafood", "Fast Food",
    "Buffet", "Food Trucks",
    # Italian and pizza
    "Pizza", "Italian",
    # Latin American and Caribbean
    "Mexican", "Tacos", "Tex-Mex", "Latin American", "Peruvian", "Brazilian",
    "Caribbean", "Cuban",
    # East Asian
    "Chinese", "Szechuan", "Dim Sum", "Dumplings", "Hot Pot", "Taiwanese",
    "Japanese", "Sushi", "Ramen", "Korean", "Korean BBQ",
    # Southeast Asian and Pacific
    "Thai", "Vietnamese", "Pho", "Filipino", "Southeast Asian", "Asian Fusion",
    "Noodles", "Poke", "Hawaiian",
    # South Asian
    "Indian", "Pakistani & Afghan",
    # Mediterranean, Middle Eastern, African
    "Mediterranean", "Greek", "Middle Eastern", "Turkish", "Ethiopian", "African",
    # European
    "French", "Spanish & Tapas", "German", "British & Irish", "Eastern European",
    "European", "Canadian",
    # Breakfast, cafes, sweets
    "Breakfast & Brunch", "Bagels", "Coffee & Cafe", "Bakery", "Donuts", "Desserts",
    "Ice Cream", "Bubble Tea", "Juice & Smoothies",
    # Light and plant-based
    "Salads", "Soup", "Vegetarian", "Vegan",
    # Drinks with food
    "Pub & Bar Food", "Wine & Cocktail Bars",
)

CUISINE_INDEX: dict[str, int] = {c: i for i, c in enumerate(CUISINES)}

# ---------------------------------------------------------------------------
# Yelp category -> cuisines. Yelp categories not listed here carry no cuisine
# (for example "Restaurants", "Food", "Grocery", "Event Planning & Services").
# ---------------------------------------------------------------------------

YELP_CATEGORY_MAP: dict[str, tuple[str, ...]] = {
    "American (Traditional)": ("American",),
    "American (New)": ("New American",),
    "Southern": ("Southern",),
    "Soul Food": ("Soul Food",),
    "Cajun/Creole": ("Cajun & Creole",),
    "Barbeque": ("BBQ",),
    "Smokehouse": ("BBQ",),
    "Burgers": ("Burgers",),
    "Hot Dogs": ("Hot Dogs",),
    "Chicken Wings": ("Chicken Wings",),
    "Chicken Shop": ("Fried Chicken",),
    "Sandwiches": ("Sandwiches",),
    "Wraps": ("Sandwiches",),
    "Delis": ("Delis",),
    "Delicatessen": ("Delis",),
    "Cheesesteaks": ("Cheesesteaks",),
    "Diners": ("Diners",),
    "Comfort Food": ("Comfort Food",),
    "Steakhouses": ("Steakhouse",),
    "Seafood": ("Seafood",),
    "Fish & Chips": ("Seafood", "British & Irish"),
    "Fast Food": ("Fast Food",),
    "Buffets": ("Buffet",),
    "Food Trucks": ("Food Trucks",),
    "Food Stands": ("Food Trucks",),
    "Street Vendors": ("Food Trucks",),
    "Pizza": ("Pizza",),
    "Italian": ("Italian",),
    "Pasta Shops": ("Italian",),
    "Mexican": ("Mexican",),
    "New Mexican Cuisine": ("Mexican",),
    "Tacos": ("Tacos",),
    "Tex-Mex": ("Tex-Mex",),
    "Latin American": ("Latin American",),
    "Salvadoran": ("Latin American",),
    "Honduran": ("Latin American",),
    "Colombian": ("Latin American",),
    "Venezuelan": ("Latin American",),
    "Argentine": ("Latin American",),
    "Empanadas": ("Latin American",),
    "Peruvian": ("Peruvian",),
    "Brazilian": ("Brazilian",),
    "Caribbean": ("Caribbean",),
    "Puerto Rican": ("Caribbean",),
    "Dominican": ("Caribbean",),
    "Trinidadian": ("Caribbean",),
    "Haitian": ("Caribbean",),
    "Cuban": ("Cuban",),
    "Chinese": ("Chinese",),
    "Cantonese": ("Chinese",),
    "Shanghainese": ("Chinese",),
    "Szechuan": ("Szechuan", "Chinese"),
    "Dim Sum": ("Dim Sum", "Chinese"),
    "Dumplings": ("Dumplings",),
    "Hot Pot": ("Hot Pot",),
    "Taiwanese": ("Taiwanese",),
    "Japanese": ("Japanese",),
    "Teppanyaki": ("Japanese",),
    "Izakaya": ("Japanese",),
    "Sushi Bars": ("Sushi",),
    "Ramen": ("Ramen", "Noodles"),
    "Korean": ("Korean",),
    "Thai": ("Thai",),
    "Vietnamese": ("Vietnamese",),
    "Filipino": ("Filipino",),
    "Malaysian": ("Southeast Asian",),
    "Indonesian": ("Southeast Asian",),
    "Singaporean": ("Southeast Asian",),
    "Burmese": ("Southeast Asian",),
    "Laotian": ("Southeast Asian",),
    "Cambodian": ("Southeast Asian",),
    "Asian Fusion": ("Asian Fusion",),
    "Pan Asian": ("Asian Fusion",),
    "Mongolian": ("Asian Fusion",),
    "Noodles": ("Noodles",),
    "Poke": ("Poke",),
    "Hawaiian": ("Hawaiian",),
    "Indian": ("Indian",),
    "Himalayan/Nepalese": ("Indian",),
    "Pakistani": ("Pakistani & Afghan",),
    "Afghan": ("Pakistani & Afghan",),
    "Mediterranean": ("Mediterranean",),
    "Greek": ("Greek", "Mediterranean"),
    "Middle Eastern": ("Middle Eastern",),
    "Lebanese": ("Middle Eastern", "Mediterranean"),
    "Arabic": ("Middle Eastern",),
    "Persian/Iranian": ("Middle Eastern",),
    "Falafel": ("Middle Eastern",),
    "Turkish": ("Turkish",),
    "Kebab": ("Turkish",),
    "Donairs": ("Turkish",),
    "Ethiopian": ("Ethiopian", "African"),
    "African": ("African",),
    "Moroccan": ("African",),
    "French": ("French",),
    "Brasseries": ("French",),
    "Bistros": ("French",),
    "Creperies": ("French", "Desserts"),
    "Spanish": ("Spanish & Tapas",),
    "Tapas Bars": ("Spanish & Tapas",),
    "Tapas/Small Plates": ("Spanish & Tapas",),
    "Basque": ("Spanish & Tapas",),
    "German": ("German",),
    "British": ("British & Irish",),
    "Irish": ("British & Irish",),
    "Irish Pub": ("British & Irish", "Pub & Bar Food"),
    "Polish": ("Eastern European",),
    "Russian": ("Eastern European",),
    "Ukrainian": ("Eastern European",),
    "Modern European": ("European",),
    "Belgian": ("European",),
    "Portuguese": ("European",),
    "Fondue": ("European",),
    "Canadian (New)": ("Canadian",),
    "Poutineries": ("Canadian",),
    "Breakfast & Brunch": ("Breakfast & Brunch",),
    "Waffles": ("Breakfast & Brunch",),
    "Pancakes": ("Breakfast & Brunch",),
    "Bagels": ("Bagels",),
    "Coffee & Tea": ("Coffee & Cafe",),
    "Cafes": ("Coffee & Cafe",),
    "Coffee Roasteries": ("Coffee & Cafe",),
    "Tea Rooms": ("Coffee & Cafe",),
    "Themed Cafes": ("Coffee & Cafe",),
    "Bakeries": ("Bakery",),
    "Patisserie/Cake Shop": ("Bakery", "Desserts"),
    "Cupcakes": ("Bakery", "Desserts"),
    "Custom Cakes": ("Bakery",),
    "Macarons": ("Bakery", "Desserts"),
    "Pretzels": ("Bakery",),
    "Donuts": ("Donuts",),
    "Desserts": ("Desserts",),
    "Shaved Ice": ("Desserts",),
    "Shaved Snow": ("Desserts",),
    "Ice Cream & Frozen Yogurt": ("Ice Cream",),
    "Gelato": ("Ice Cream",),
    "Bubble Tea": ("Bubble Tea",),
    "Juice Bars & Smoothies": ("Juice & Smoothies",),
    "Acai Bowls": ("Juice & Smoothies",),
    "Salad": ("Salads",),
    "Soup": ("Soup",),
    "Vegetarian": ("Vegetarian",),
    "Vegan": ("Vegan",),
    "Live/Raw Food": ("Vegan",),
    "Pubs": ("Pub & Bar Food",),
    "Gastropubs": ("Pub & Bar Food",),
    "Sports Bars": ("Pub & Bar Food",),
    "Bars": ("Pub & Bar Food",),
    "Beer Bar": ("Pub & Bar Food",),
    "Brewpubs": ("Pub & Bar Food",),
    "Dive Bars": ("Pub & Bar Food",),
    "Beer Gardens": ("Pub & Bar Food",),
    "Breweries": ("Pub & Bar Food",),
    "Wine Bars": ("Wine & Cocktail Bars",),
    "Cocktail Bars": ("Wine & Cocktail Bars",),
    "Lounges": ("Wine & Cocktail Bars",),
    "Tiki Bars": ("Wine & Cocktail Bars",),
    "Whiskey Bars": ("Wine & Cocktail Bars",),
}

# ---------------------------------------------------------------------------
# Google Places (New) primary/secondary types -> cuisines. Types not listed
# (restaurant, food, point_of_interest, establishment, ...) carry no cuisine.
# Unknown keys are harmless, so newer Google types are listed generously.
# ---------------------------------------------------------------------------

GOOGLE_TYPE_MAP: dict[str, tuple[str, ...]] = {
    "american_restaurant": ("American",),
    "southern_restaurant": ("Southern",),
    "soul_food_restaurant": ("Soul Food",),
    "cajun_restaurant": ("Cajun & Creole",),
    "barbecue_restaurant": ("BBQ",),
    "hamburger_restaurant": ("Burgers",),
    "hot_dog_restaurant": ("Hot Dogs",),
    "hot_dog_stand": ("Hot Dogs",),
    "chicken_wings_restaurant": ("Chicken Wings",),
    "chicken_restaurant": ("Fried Chicken",),
    "sandwich_shop": ("Sandwiches",),
    "deli": ("Delis",),
    "diner": ("Diners",),
    "steak_house": ("Steakhouse",),
    "seafood_restaurant": ("Seafood",),
    "fish_and_chips_restaurant": ("Seafood", "British & Irish"),
    "fast_food_restaurant": ("Fast Food",),
    "buffet_restaurant": ("Buffet",),
    "food_truck": ("Food Trucks",),
    "pizza_restaurant": ("Pizza",),
    "pizza_delivery": ("Pizza",),
    "italian_restaurant": ("Italian",),
    "mexican_restaurant": ("Mexican",),
    "taco_restaurant": ("Tacos", "Mexican"),
    "tex_mex_restaurant": ("Tex-Mex",),
    "latin_american_restaurant": ("Latin American",),
    "south_american_restaurant": ("Latin American",),
    "colombian_restaurant": ("Latin American",),
    "argentinian_restaurant": ("Latin American",),
    "peruvian_restaurant": ("Peruvian",),
    "brazilian_restaurant": ("Brazilian",),
    "caribbean_restaurant": ("Caribbean",),
    "cuban_restaurant": ("Cuban",),
    "chinese_restaurant": ("Chinese",),
    "cantonese_restaurant": ("Chinese",),
    "sichuan_restaurant": ("Szechuan", "Chinese"),
    "dim_sum_restaurant": ("Dim Sum", "Chinese"),
    "dumpling_restaurant": ("Dumplings",),
    "hot_pot_restaurant": ("Hot Pot",),
    "taiwanese_restaurant": ("Taiwanese",),
    "japanese_restaurant": ("Japanese",),
    "japanese_izakaya_restaurant": ("Japanese",),
    "sushi_restaurant": ("Sushi",),
    "ramen_restaurant": ("Ramen", "Noodles"),
    "korean_restaurant": ("Korean",),
    "korean_barbecue_restaurant": ("Korean BBQ", "Korean"),
    "thai_restaurant": ("Thai",),
    "vietnamese_restaurant": ("Vietnamese",),
    "filipino_restaurant": ("Filipino",),
    "indonesian_restaurant": ("Southeast Asian",),
    "malaysian_restaurant": ("Southeast Asian",),
    "burmese_restaurant": ("Southeast Asian",),
    "asian_restaurant": ("Asian Fusion",),
    "asian_fusion_restaurant": ("Asian Fusion",),
    "noodle_shop": ("Noodles",),
    "poke_restaurant": ("Poke",),
    "hawaiian_restaurant": ("Hawaiian",),
    "indian_restaurant": ("Indian",),
    "north_indian_restaurant": ("Indian",),
    "south_indian_restaurant": ("Indian",),
    "nepalese_restaurant": ("Indian",),
    "pakistani_restaurant": ("Pakistani & Afghan",),
    "afghani_restaurant": ("Pakistani & Afghan",),
    "mediterranean_restaurant": ("Mediterranean",),
    "greek_restaurant": ("Greek", "Mediterranean"),
    "middle_eastern_restaurant": ("Middle Eastern",),
    "lebanese_restaurant": ("Middle Eastern", "Mediterranean"),
    "persian_restaurant": ("Middle Eastern",),
    "falafel_restaurant": ("Middle Eastern",),
    "turkish_restaurant": ("Turkish",),
    "kebab_shop": ("Turkish",),
    "ethiopian_restaurant": ("Ethiopian", "African"),
    "african_restaurant": ("African",),
    "moroccan_restaurant": ("African",),
    "french_restaurant": ("French",),
    "bistro": ("French",),
    "spanish_restaurant": ("Spanish & Tapas",),
    "tapas_restaurant": ("Spanish & Tapas",),
    "german_restaurant": ("German",),
    "british_restaurant": ("British & Irish",),
    "irish_restaurant": ("British & Irish",),
    "irish_pub": ("British & Irish", "Pub & Bar Food"),
    "polish_restaurant": ("Eastern European",),
    "russian_restaurant": ("Eastern European",),
    "ukrainian_restaurant": ("Eastern European",),
    "eastern_european_restaurant": ("Eastern European",),
    "european_restaurant": ("European",),
    "belgian_restaurant": ("European",),
    "portuguese_restaurant": ("European",),
    "fondue_restaurant": ("European",),
    "canadian_restaurant": ("Canadian",),
    "breakfast_restaurant": ("Breakfast & Brunch",),
    "brunch_restaurant": ("Breakfast & Brunch",),
    "pancake_restaurant": ("Breakfast & Brunch",),
    "bagel_shop": ("Bagels",),
    "cafe": ("Coffee & Cafe",),
    "coffee_shop": ("Coffee & Cafe",),
    "tea_house": ("Coffee & Cafe",),
    "cat_cafe": ("Coffee & Cafe",),
    "dog_cafe": ("Coffee & Cafe",),
    "bakery": ("Bakery",),
    "cake_shop": ("Bakery", "Desserts"),
    "pastry_shop": ("Bakery", "Desserts"),
    "donut_shop": ("Donuts",),
    "dessert_restaurant": ("Desserts",),
    "dessert_shop": ("Desserts",),
    "chocolate_shop": ("Desserts",),
    "confectionery": ("Desserts",),
    "ice_cream_shop": ("Ice Cream",),
    "frozen_yogurt_shop": ("Ice Cream",),
    "bubble_tea_shop": ("Bubble Tea",),
    "juice_shop": ("Juice & Smoothies",),
    "acai_shop": ("Juice & Smoothies",),
    "salad_shop": ("Salads",),
    "soup_restaurant": ("Soup",),
    "vegetarian_restaurant": ("Vegetarian",),
    "vegan_restaurant": ("Vegan",),
    "pub": ("Pub & Bar Food",),
    "bar_and_grill": ("Pub & Bar Food",),
    "gastropub": ("Pub & Bar Food",),
    "sports_bar": ("Pub & Bar Food",),
    "brewpub": ("Pub & Bar Food",),
    "brewery": ("Pub & Bar Food",),
    "beer_garden": ("Pub & Bar Food",),
    "bar": ("Pub & Bar Food",),
    "wine_bar": ("Wine & Cocktail Bars",),
    "cocktail_bar": ("Wine & Cocktail Bars",),
    "lounge_bar": ("Wine & Cocktail Bars",),
}

# ---------------------------------------------------------------------------
# Name rules: (regex on the business name, cuisines it adds). Word boundaries
# keep "Phoenix" from matching Pho and "Poker" from matching Poke.
# ---------------------------------------------------------------------------

NAME_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), cuisines)
    for pattern, cuisines in (
        (r"\bpho\b", ("Pho", "Vietnamese")),
        (r"\bramen\b", ("Ramen", "Noodles")),
        (r"\b(korean (bbq|barbecue)|k-?bbq|gogi)\b", ("Korean BBQ", "Korean")),
        (r"\b(hot ?pot|shabu)\b", ("Hot Pot",)),
        (r"\bdumplings?\b", ("Dumplings",)),
        (r"\b(taco|tacos|taqueria)\b", ("Tacos",)),
        (r"\b(boba|bubble tea)\b", ("Bubble Tea",)),
        (r"\bpok[eé]\b", ("Poke",)),
        (r"\b(pizza|pizzeria)\b", ("Pizza",)),
        (r"\bsushi\b", ("Sushi",)),
    )
)

# Combination rules: if a place has all the cuisines on the left (after the
# maps and name rules), it also gets the ones on the right.
COMBO_RULES: tuple[tuple[frozenset[str], tuple[str, ...]], ...] = (
    (frozenset({"Vietnamese", "Noodles"}), ("Pho",)),
    (frozenset({"Vietnamese", "Soup"}), ("Pho",)),
    (frozenset({"Korean", "BBQ"}), ("Korean BBQ",)),
    (frozenset({"Japanese", "Noodles"}), ("Ramen",)),
)


def _check_tables() -> None:
    """Fail fast at import if a map points at a cuisine that is not on the list."""
    known = set(CUISINES)
    assert len(known) == len(CUISINES), "duplicate cuisine names"
    tables = [YELP_CATEGORY_MAP.values(), GOOGLE_TYPE_MAP.values(),
              (c for _, c in NAME_RULES), (c for _, c in COMBO_RULES)]
    for table in tables:
        for targets in table:
            bad = set(targets) - known
            assert not bad, f"unknown cuisines in map: {bad}"
    for needs, _ in COMBO_RULES:
        assert needs <= known, f"unknown cuisines in combo rule: {needs - known}"


_check_tables()


def split_yelp_categories(raw: str | None) -> list[str]:
    """Yelp stores categories as one comma-separated string."""
    return [c.strip() for c in (raw or "").split(",") if c.strip()]


def _finish(found: set[str], name: str | None) -> list[str]:
    if name:
        for pattern, cuisines in NAME_RULES:
            if pattern.search(name):
                found.update(cuisines)
    # Apply combination rules until nothing new is added (they can chain).
    changed = True
    while changed:
        changed = False
        for needs, adds in COMBO_RULES:
            if needs <= found and not set(adds) <= found:
                found.update(adds)
                changed = True
    return sorted(found, key=CUISINE_INDEX.__getitem__)


def cuisines_from_yelp(categories: Iterable[str], name: str | None = None) -> list[str]:
    """Cuisines for a Yelp business, in CUISINES order."""
    found: set[str] = set()
    for cat in categories:
        found.update(YELP_CATEGORY_MAP.get(cat, ()))
    return _finish(found, name)


def cuisines_from_google(types: Iterable[str], name: str | None = None) -> list[str]:
    """Cuisines for a Google place from its types (primaryType included), in CUISINES order."""
    found: set[str] = set()
    for t in types:
        found.update(GOOGLE_TYPE_MAP.get(t, ()))
    return _finish(found, name)
