from app.categories import (
    CUISINES,
    CUISINE_INDEX,
    GOOGLE_TYPE_MAP,
    YELP_CATEGORY_MAP,
    cuisines_from_google,
    cuisines_from_yelp,
    split_yelp_categories,
)


def test_list_size_and_spec_examples():
    # Spec: "about 80" cuisines, including these examples.
    assert 70 <= len(CUISINES) <= 90
    for c in ["Ramen", "Pho", "Thai", "Sushi", "Korean BBQ", "Indian", "Ethiopian", "Mexican",
              "Tacos", "Pizza", "Burgers", "BBQ", "Mediterranean", "Vegan", "Breakfast & Brunch",
              "Bubble Tea", "Desserts", "Steakhouse"]:
        assert c in CUISINE_INDEX, c


def test_every_map_target_is_a_cuisine():
    known = set(CUISINES)
    for targets in list(YELP_CATEGORY_MAP.values()) + list(GOOGLE_TYPE_MAP.values()):
        assert set(targets) <= known


def test_dietary_labels_are_not_cuisines():
    # Halal, kosher and gluten-free are hard filters, not tastes.
    for label in ["Halal", "Kosher", "Gluten-Free"]:
        assert cuisines_from_yelp([label, "Restaurants"]) == []


def test_split_yelp_categories():
    assert split_yelp_categories("Ramen, Japanese , Restaurants") == ["Ramen", "Japanese", "Restaurants"]
    assert split_yelp_categories(None) == []
    assert split_yelp_categories("") == []


def test_yelp_basic_and_order():
    got = cuisines_from_yelp(["Restaurants", "Sushi Bars", "Japanese"])
    assert got == ["Japanese", "Sushi"]  # CUISINES order, generic tags ignored


def test_pho_from_name_and_combo():
    assert "Pho" in cuisines_from_yelp(["Vietnamese", "Restaurants"], name="Pho Saigon")
    assert "Pho" in cuisines_from_yelp(["Vietnamese", "Noodles"], name="Saigon Kitchen")
    assert "Pho" in cuisines_from_yelp(["Vietnamese", "Soup"])
    assert "Pho" not in cuisines_from_yelp(["Vietnamese", "Sandwiches"], name="Banh Mi Place")


def test_name_rules_respect_word_boundaries():
    assert "Pho" not in cuisines_from_yelp(["American (New)"], name="Phoenix Grill")
    assert "Poke" not in cuisines_from_yelp(["Bars"], name="Poker Room")
    assert "Poke" in cuisines_from_yelp(["Hawaiian"], name="Aloha Poké")


def test_korean_bbq():
    assert "Korean BBQ" in cuisines_from_yelp(["Korean", "Barbeque"])
    assert "Korean BBQ" in cuisines_from_yelp(["Restaurants"], name="Gen Korean BBQ House")
    assert "Korean BBQ" not in cuisines_from_yelp(["Barbeque"], name="Smoky Joe's")


def test_ramen_maps_to_noodles_too():
    assert cuisines_from_yelp(["Ramen"]) == ["Ramen", "Noodles"]


def test_google_types():
    # Real types returned by the Phase 0 check near Purdue.
    assert cuisines_from_google(
        ["american_restaurant", "hamburger_restaurant", "diner", "restaurant", "food"]
    ) == ["American", "Burgers", "Diners"]
    assert cuisines_from_google(["irish_restaurant", "irish_pub", "pub"]) == ["British & Irish", "Pub & Bar Food"]
    assert cuisines_from_google(["restaurant", "point_of_interest"]) == []
    assert "Ramen" in cuisines_from_google(["ramen_restaurant"])
    assert "Pho" in cuisines_from_google(["vietnamese_restaurant"], name="Pho Real")
