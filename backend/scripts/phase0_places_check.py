"""Phase 0 check: print 5 restaurants near Purdue and the SKU each call used.

Run from the backend folder:  .venv/bin/python scripts/phase0_places_check.py

In a Claude Code cloud session the key is injected by the proxy, so run:
    GOOGLE_PLACES_KEY=proxy-injected .venv/bin/python scripts/phase0_places_check.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import PURDUE_LAT, PURDUE_LNG  # noqa: E402
from app.places import MissingKeyError, PlacesClient, PlacesError, price_symbol  # noqa: E402

FIELDS = ["id", "displayName", "types", "rating", "userRatingCount", "priceLevel"]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    client = PlacesClient()
    try:
        places = client.nearby_search(PURDUE_LAT, PURDUE_LNG, 1500, FIELDS, max_results=5)
        # Same request again: should be served from the in-memory cache, not billed.
        client.nearby_search(PURDUE_LAT, PURDUE_LNG, 1500, FIELDS, max_results=5)
    except MissingKeyError as e:
        print(f"ERROR: {e}")
        return 2
    except PlacesError as e:
        print(f"ERROR: {e}")
        return 1

    print(f"\n5 restaurants near Purdue ({PURDUE_LAT}, {PURDUE_LNG}):\n")
    for i, p in enumerate(places, 1):
        name = p.get("displayName", {}).get("text", "?")
        rating = p.get("rating")
        count = p.get("userRatingCount")
        price = price_symbol(p.get("priceLevel")) or "n/a"
        types = ", ".join(p.get("types", []))
        print(f"{i}. {name}")
        print(f"   rating: {rating if rating is not None else 'n/a'} ({count or 0} reviews) | price: {price}")
        print(f"   types: {types}")

    print("\nCalls made:")
    for c in client.calls:
        status = "cache hit, not billed" if c.cached else "billed"
        print(f"  {c.endpoint:<14} SKU: {c.sku:<28} {status}")
    print("\nBilled calls per SKU:", dict(client.usage()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
