import json

import httpx
import pytest

from app.places import (
    MissingKeyError,
    PlacesClient,
    PlacesError,
    Tier,
    highest_tier,
    price_symbol,
    sku_for,
)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make_client(handler, ttl=60, clock=None):
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return PlacesClient("test-key", http=http, cache_ttl_s=ttl, clock=clock or FakeClock())


# ---- SKU / tier logic ---------------------------------------------------------

def test_tiers():
    assert highest_tier(["id"]) == Tier.ESSENTIALS_IDS_ONLY
    assert highest_tier(["id", "location"]) == Tier.ESSENTIALS
    assert highest_tier(["id", "displayName", "types"]) == Tier.PRO
    assert highest_tier(["displayName", "rating"]) == Tier.ENTERPRISE
    assert highest_tier(["rating", "servesVegetarianFood"]) == Tier.ENTERPRISE_ATMOSPHERE
    assert highest_tier(["location.latitude"]) == Tier.ESSENTIALS


def test_sku_names():
    assert sku_for("nearby_search", ["id"]) == "Nearby Search Pro"  # no Essentials SKU
    assert sku_for("nearby_search", ["displayName", "priceLevel"]) == "Nearby Search Enterprise"
    assert sku_for("text_search", ["id"]) == "Text Search Essentials (IDs Only)"
    assert sku_for("text_search", ["id", "formattedAddress"]) == "Text Search Pro"
    assert sku_for("text_search", ["displayName", "location"]) == "Text Search Pro"
    assert sku_for("place_details", ["location"]) == "Place Details Essentials"
    assert sku_for("place_details", ["websiteUri"]) == "Place Details Enterprise"
    assert sku_for("place_details", ["editorialSummary"]) == "Place Details Enterprise + Atmosphere"
    assert sku_for("photo", []) == "Place Details Photos"


@pytest.mark.parametrize("bad", [[], ["*"], ["places.*"], ["notAField"]])
def test_field_mask_required_and_explicit(bad):
    with pytest.raises(ValueError):
        highest_tier(bad)


def test_price_symbol():
    assert price_symbol("PRICE_LEVEL_MODERATE") == "$$"
    assert price_symbol(None) is None


# ---- HTTP behavior ------------------------------------------------------------

def test_nearby_sends_field_mask_and_key_header():
    seen = {}

    def handler(req: httpx.Request):
        seen["mask"] = req.headers["X-Goog-FieldMask"]
        seen["key"] = req.headers["X-Goog-Api-Key"]
        seen["url"] = str(req.url)
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"places": [{"id": "a"}]})

    c = make_client(handler)
    out = c.nearby_search(40.0, -86.0, 1000, ["id", "displayName", "rating"], max_results=5)
    assert out == [{"id": "a"}]
    assert seen["mask"] == "places.id,places.displayName,places.rating"
    assert seen["key"] == "test-key"
    assert seen["url"].endswith("/v1/places:searchNearby")
    assert seen["body"]["maxResultCount"] == 5
    assert seen["body"]["includedTypes"] == ["restaurant"]
    assert c.calls[0].sku == "Nearby Search Enterprise"


def test_details_mask_has_no_prefix():
    seen = {}

    def handler(req):
        seen["mask"] = req.headers["X-Goog-FieldMask"]
        return httpx.Response(200, json={"id": "p1"})

    c = make_client(handler)
    c.place_details("p1", ["id", "googleMapsUri"])
    assert seen["mask"] == "id,googleMapsUri"


def test_cache_hit_is_not_billed_and_expires():
    hits = {"n": 0}

    def handler(req):
        hits["n"] += 1
        return httpx.Response(200, json={"places": []})

    clock = FakeClock()
    c = make_client(handler, ttl=60, clock=clock)
    c.text_search("ramen", ["id", "displayName"])
    c.text_search("ramen", ["displayName", "id"])  # same fields, different order
    assert hits["n"] == 1
    assert c.usage() == {"Text Search Pro": 1}
    assert [x.cached for x in c.calls] == [False, True]

    clock.t = 61
    c.text_search("ramen", ["id", "displayName"])
    assert hits["n"] == 2


def test_different_fields_are_separate_cache_entries():
    hits = {"n": 0}

    def handler(req):
        hits["n"] += 1
        return httpx.Response(200, json={"id": "p"})

    c = make_client(handler)
    c.place_details("p", ["id"])
    c.place_details("p", ["id", "rating"])
    assert hits["n"] == 2


def test_photo_uri_skips_redirect():
    seen = {}

    def handler(req):
        seen["params"] = dict(req.url.params)
        seen["has_mask"] = "X-Goog-FieldMask" in req.headers
        return httpx.Response(200, json={"photoUri": "https://lh3.example/photo"})

    c = make_client(handler)
    assert c.photo_uri("places/X/photos/Y", 400) == "https://lh3.example/photo"
    assert seen["params"] == {"maxWidthPx": "400", "skipHttpRedirect": "true"}
    assert not seen["has_mask"]
    assert c.calls[0].sku == "Place Details Photos"


def test_error_is_raised_without_key():
    def handler(req):
        return httpx.Response(403, json={"error": {"message": "API key not valid"}})

    c = make_client(handler)
    with pytest.raises(PlacesError) as e:
        c.place_details("p", ["id"])
    assert e.value.status == 403
    assert "test-key" not in str(e.value)
    assert len(c.cache) == 0  # errors are not cached


def test_missing_key():
    c = PlacesClient("", http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))))
    with pytest.raises(MissingKeyError):
        c.place_details("p", ["id"])
