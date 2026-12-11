"""Google Places API (New) client.

Rules this module enforces (see CLAUDE.md):

* Every request carries an explicit field mask. Wildcards are refused, and so is
  any field not listed in FIELD_TIERS, because the fields decide the billing SKU.
* Each call is logged with the SKU it was billed under, and counted per SKU, so
  quota use can be watched against the free monthly caps.
* Places content is cached in process memory only, for a short TTL, and is never
  written to disk. Only place IDs may be stored long term (by other modules).
* The API key stays on the server. Photos are returned as short-lived
  ``photoUri`` links that contain no key.

SKU tiers below follow Google's Places API (New) field lists (2025 pricing
model). Recheck https://developers.google.com/maps/documentation/places/web-service/usage-and-billing
if Google changes them.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Iterable, Sequence

import httpx

from .config import get_settings

log = logging.getLogger("places")

BASE_URL = "https://places.googleapis.com/v1"


class Tier(IntEnum):
    ESSENTIALS_IDS_ONLY = 0
    ESSENTIALS = 1
    PRO = 2
    ENTERPRISE = 3
    ENTERPRISE_ATMOSPHERE = 4


# Field name (without the "places." prefix) -> the tier it bills at.
FIELD_TIERS: dict[str, Tier] = {}


def _tier(t: Tier, names: str) -> None:
    for name in names.split():
        FIELD_TIERS[name] = t


_tier(Tier.ESSENTIALS_IDS_ONLY, "attributions id name photos")
_tier(
    Tier.ESSENTIALS,
    "addressComponents adrFormatAddress formattedAddress location plusCode "
    "postalAddress shortFormattedAddress types viewport",
)
_tier(
    Tier.PRO,
    "accessibilityOptions businessStatus containingPlaces displayName "
    "googleMapsLinks googleMapsUri iconBackgroundColor iconMaskBaseUri "
    "primaryType primaryTypeDisplayName pureServiceAreaBusiness subDestinations "
    "utcOffsetMinutes",
)
_tier(
    Tier.ENTERPRISE,
    "currentOpeningHours currentSecondaryOpeningHours internationalPhoneNumber "
    "nationalPhoneNumber priceLevel priceRange rating regularOpeningHours "
    "regularSecondaryOpeningHours userRatingCount websiteUri",
)
_tier(
    Tier.ENTERPRISE_ATMOSPHERE,
    "allowsDogs curbsidePickup delivery dineIn editorialSummary "
    "evChargeAmenitySummary evChargeOptions fuelOptions generativeSummary "
    "goodForChildren goodForGroups goodForWatchingSports liveMusic "
    "menuForChildren neighborhoodSummary outdoorSeating parkingOptions "
    "paymentOptions reservable restroom reviewSummary reviews routingSummaries "
    "servesBeer servesBreakfast servesBrunch servesCocktails servesCoffee "
    "servesDessert servesDinner servesLunch servesVegetarianFood servesWine "
    "takeout",
)

# Search-level fields that are not place fields (free to request).
SEARCH_EXTRA_FIELDS = {"nextPageToken"}

_TIER_LABEL = {
    Tier.ESSENTIALS_IDS_ONLY: "Essentials (IDs Only)",
    Tier.ESSENTIALS: "Essentials",
    Tier.PRO: "Pro",
    Tier.ENTERPRISE: "Enterprise",
    Tier.ENTERPRISE_ATMOSPHERE: "Enterprise + Atmosphere",
}

# Free monthly calls per SKU tier (2025 pricing model). Atmosphere shares the
# Enterprise cap. Photos bill as an Enterprise SKU.
FREE_MONTHLY_CAP = {
    "Essentials": 10_000,
    "Pro": 5_000,
    "Enterprise": 1_000,
}


def free_cap_for(sku: str) -> int:
    if "Enterprise" in sku or sku == "Place Details Photos":
        return FREE_MONTHLY_CAP["Enterprise"]
    if "Pro" in sku:
        return FREE_MONTHLY_CAP["Pro"]
    return FREE_MONTHLY_CAP["Essentials"]


def highest_tier(fields: Iterable[str]) -> Tier:
    """Return the billing tier of a set of place fields. Refuses unknown fields."""
    fields = list(fields)
    if not fields:
        raise ValueError("A field mask is required: pass at least one field.")
    tiers = []
    for f in fields:
        if f in ("*", "places.*") or "*" in f:
            raise ValueError("Wildcard field masks are not allowed (they bill at the top tier).")
        if f in SEARCH_EXTRA_FIELDS:
            continue
        top = f.split(".", 1)[0]  # "location.latitude" -> "location"
        if top not in FIELD_TIERS:
            raise ValueError(f"Unknown Places field {f!r}. Add it to FIELD_TIERS with its tier first.")
        tiers.append(FIELD_TIERS[top])
    return max(tiers) if tiers else Tier.ESSENTIALS_IDS_ONLY


def sku_for(endpoint: str, fields: Iterable[str]) -> str:
    """Name of the SKU a request bills under, e.g. 'Nearby Search Enterprise'."""
    if endpoint == "photo":
        return "Place Details Photos"
    tier = highest_tier(fields)
    if endpoint == "nearby_search":
        # Nearby Search has no Essentials SKU: Essentials fields bill as Pro.
        tier = max(tier, Tier.PRO)
        return f"Nearby Search {_TIER_LABEL[tier]}"
    if endpoint == "text_search":
        # Text Search has an IDs-only Essentials SKU; other Essentials fields bill as Pro.
        if tier == Tier.ESSENTIALS:
            tier = Tier.PRO
        return f"Text Search {_TIER_LABEL[tier]}"
    if endpoint == "place_details":
        return f"Place Details {_TIER_LABEL[tier]}"
    raise ValueError(f"Unknown endpoint {endpoint!r}")


def field_mask(fields: Sequence[str], prefix: str = "") -> str:
    out = []
    for f in fields:
        out.append(f if f in SEARCH_EXTRA_FIELDS else f"{prefix}{f}")
    return ",".join(out)


PRICE_LEVEL_SYMBOL = {
    "PRICE_LEVEL_FREE": "Free",
    "PRICE_LEVEL_INEXPENSIVE": "$",
    "PRICE_LEVEL_MODERATE": "$$",
    "PRICE_LEVEL_EXPENSIVE": "$$$",
    "PRICE_LEVEL_VERY_EXPENSIVE": "$$$$",
}


def price_symbol(price_level: str | None) -> str | None:
    return PRICE_LEVEL_SYMBOL.get(price_level or "")


class PlacesError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"Places API error {status}: {message}")
        self.status = status


class MissingKeyError(RuntimeError):
    pass


@dataclass
class CallRecord:
    endpoint: str
    sku: str
    cached: bool
    fields: tuple[str, ...]
    at: float = field(default_factory=time.time)


class TTLCache:
    """Small in-memory LRU cache with expiry. Never persisted."""

    def __init__(self, ttl_s: float, max_entries: int = 512, clock: Callable[[], float] = time.monotonic):
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.clock = clock
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            expires, value = item
            if self.clock() >= expires:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = (self.clock() + self.ttl_s, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


class PlacesClient:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        http: httpx.Client | None = None,
        cache_ttl_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        settings = get_settings()
        self._api_key = api_key if api_key is not None else settings.google_places_key
        self._http = http or httpx.Client(timeout=10.0)
        ttl = cache_ttl_s if cache_ttl_s is not None else settings.places_cache_ttl_s
        self.cache = TTLCache(ttl, clock=clock)
        self.calls: list[CallRecord] = []
        self._lock = threading.Lock()

    # ---- usage -------------------------------------------------------------

    def usage(self) -> Counter[str]:
        """Billed (non-cached) calls per SKU since this client started."""
        return Counter(c.sku for c in self.calls if not c.cached)

    def _record(self, endpoint: str, sku: str, cached: bool, fields: Sequence[str]) -> None:
        with self._lock:
            self.calls.append(CallRecord(endpoint, sku, cached, tuple(fields)))
        if cached:
            log.info("places %s | cache hit, not billed (would be %s)", endpoint, sku)
        else:
            log.info("places %s | billed as SKU: %s (free cap %d/month)", endpoint, sku, free_cap_for(sku))

    # ---- HTTP --------------------------------------------------------------

    def _headers(self, mask: str | None) -> dict[str, str]:
        if not self._api_key:
            raise MissingKeyError(
                "GOOGLE_PLACES_KEY is not set. Put it in backend/.env or the environment."
            )
        h = {"X-Goog-Api-Key": self._api_key}
        if mask is not None:
            h["X-Goog-FieldMask"] = mask
        return h

    def _send(self, method: str, url: str, *, mask: str | None, json_body: dict | None = None,
              params: dict | None = None) -> dict:
        resp = self._http.request(method, url, headers=self._headers(mask), json=json_body, params=params)
        if resp.status_code >= 400:
            try:
                msg = resp.json().get("error", {}).get("message", resp.text)
            except ValueError:
                msg = resp.text
            raise PlacesError(resp.status_code, msg[:500])
        return resp.json()

    def _cached_call(self, endpoint: str, fields: Sequence[str], cache_key_parts: dict,
                     do_request: Callable[[], dict]) -> dict:
        sku = sku_for(endpoint, fields)
        key = json.dumps({"e": endpoint, "f": sorted(fields), **cache_key_parts}, sort_keys=True)
        hit = self.cache.get(key)
        if hit is not None:
            self._record(endpoint, sku, True, fields)
            return hit
        result = do_request()
        self._record(endpoint, sku, False, fields)
        self.cache.set(key, result)
        return result

    # ---- endpoints ---------------------------------------------------------

    def nearby_search(
        self,
        lat: float,
        lng: float,
        radius_m: float,
        fields: Sequence[str],
        *,
        included_types: Sequence[str] = ("restaurant",),
        max_results: int = 20,
        rank: str = "POPULARITY",
    ) -> list[dict]:
        body = {
            "includedTypes": list(included_types),
            "maxResultCount": max(1, min(20, max_results)),
            "rankPreference": rank,
            "locationRestriction": {
                "circle": {"center": {"latitude": lat, "longitude": lng}, "radius": float(radius_m)}
            },
        }
        mask = field_mask(fields, "places.")
        data = self._cached_call(
            "nearby_search", fields, {"b": body},
            lambda: self._send("POST", f"{BASE_URL}/places:searchNearby", mask=mask, json_body=body),
        )
        return data.get("places", [])

    def text_search(
        self,
        query: str,
        fields: Sequence[str],
        *,
        bias_lat: float | None = None,
        bias_lng: float | None = None,
        bias_radius_m: float = 15_000,
        included_type: str | None = None,
        page_size: int = 10,
    ) -> list[dict]:
        body: dict[str, Any] = {"textQuery": query, "pageSize": max(1, min(20, page_size))}
        if bias_lat is not None and bias_lng is not None:
            body["locationBias"] = {
                "circle": {"center": {"latitude": bias_lat, "longitude": bias_lng},
                           "radius": float(bias_radius_m)}
            }
        if included_type:
            body["includedType"] = included_type
        mask = field_mask(fields, "places.")
        data = self._cached_call(
            "text_search", fields, {"b": body},
            lambda: self._send("POST", f"{BASE_URL}/places:searchText", mask=mask, json_body=body),
        )
        return data.get("places", [])

    def place_details(self, place_id: str, fields: Sequence[str]) -> dict:
        mask = field_mask(fields)
        return self._cached_call(
            "place_details", fields, {"id": place_id},
            lambda: self._send("GET", f"{BASE_URL}/places/{place_id}", mask=mask),
        )

    def photo_uri(self, photo_name: str, max_width_px: int = 800) -> str:
        """Short-lived image URL for a photo resource name ('places/X/photos/Y').

        Uses skipHttpRedirect so the returned link carries no API key.
        """
        params = {"maxWidthPx": max_width_px, "skipHttpRedirect": "true"}
        data = self._cached_call(
            "photo", (), {"p": photo_name, "w": max_width_px},
            lambda: self._send("GET", f"{BASE_URL}/{photo_name}/media", mask=None, params=params),
        )
        return data["photoUri"]


_client: PlacesClient | None = None


def get_client() -> PlacesClient:
    """Process-wide shared client, so the cache and usage log are shared."""
    global _client
    if _client is None:
        _client = PlacesClient()
    return _client
