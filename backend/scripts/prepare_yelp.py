"""Phase 1: prepare the Yelp Open Dataset for cuisine training.

Reads backend/data/yelp/business.json and review.json (Aryan downloads them
after accepting Yelp's terms) and writes, all under backend/data/prepared/
(gitignored, because it is derived from Yelp data and never leaves this box):

* businesses.csv     kept businesses: id, metro, coordinates, cuisines
* reviews.npz        kept reviews as integer arrays (user, business, stars)
* user_cuisine.npz   for users with at least MIN_USER_REVIEWS restaurant
                     reviews: per-cuisine mean of (star - user average), and
                     the review count per cell as the confidence weight
* summary.json       the numbers printed below

Run from the backend folder:  .venv/bin/python scripts/prepare_yelp.py
Exit code 0 means the Phase 1 check passed (at least 90% of restaurant reviews
map to one or more cuisines).
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.categories import CUISINE_INDEX, CUISINES, cuisines_from_yelp, split_yelp_categories  # noqa: E402

BACKEND = Path(__file__).resolve().parent.parent
RAW = BACKEND / "data" / "yelp"
OUT = BACKEND / "data" / "prepared"

MIN_USER_REVIEWS = 10
COVERAGE_TARGET = 0.90
METRO_MAX_KM = 150.0

# The 11 metro areas in the Yelp Open Dataset. The data has no metro field, so
# each business goes to the nearest center (suburbs in other states included,
# for example Cherry Hill, NJ -> Philadelphia).
METRO_CENTERS: dict[str, tuple[float, float]] = {
    "Philadelphia": (39.9526, -75.1652),
    "Tampa": (27.9506, -82.4572),
    "Nashville": (36.1627, -86.7816),
    "Indianapolis": (39.7684, -86.1581),
    "St. Louis": (38.6270, -90.1994),
    "New Orleans": (29.9511, -90.0715),
    "Tucson": (32.2226, -110.9747),
    "Edmonton": (53.5461, -113.4938),
    "Reno": (39.5296, -119.8138),
    "Boise": (43.6150, -116.2023),
    "Santa Barbara": (34.4208, -119.6982),
}


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def assign_metro(lat: float | None, lng: float | None, max_km: float = METRO_MAX_KM) -> str | None:
    """Nearest metro center within max_km, or None."""
    if lat is None or lng is None:
        return None
    best, best_km = None, max_km
    for metro, (mlat, mlng) in METRO_CENTERS.items():
        d = haversine_km(lat, lng, mlat, mlng)
        if d <= best_km:
            best, best_km = metro, d
    return best


def is_kept(categories: list[str]) -> bool:
    return "Restaurants" in categories or "Food" in categories


def build_user_cuisine(
    users: np.ndarray, biz: np.ndarray, stars: np.ndarray,
    biz_cuisine: sparse.csr_matrix, min_reviews: int = MIN_USER_REVIEWS,
) -> tuple[np.ndarray, sparse.csr_matrix, sparse.csr_matrix]:
    """Build the user x cuisine training matrix.

    Only reviews of businesses with at least one cuisine count. Users with
    fewer than min_reviews such reviews are dropped.

    Returns (user_ids, values, weights):
      user_ids  original user index of each row
      values    mean of (star - that user's average star) over the user's
                reviews of businesses tagged with the cuisine
      weights   number of those reviews (the confidence weight)
    Both matrices share the same sparsity pattern.
    """
    has_cuisine = np.asarray(biz_cuisine.getnnz(axis=1) > 0)
    mask = has_cuisine[biz]
    users, biz, stars = users[mask], biz[mask], stars[mask].astype(np.float64)

    n_users = int(users.max()) + 1 if users.size else 0
    counts = np.bincount(users, minlength=n_users)
    sums = np.bincount(users, weights=stars, minlength=n_users)
    keep_user = counts >= min_reviews
    sel = keep_user[users]
    users, biz, stars = users[sel], biz[sel], stars[sel]

    user_ids = np.flatnonzero(keep_user)
    row_of = np.full(n_users, -1, dtype=np.int64)
    row_of[user_ids] = np.arange(user_ids.size)
    rows = row_of[users]
    avg = sums[users] / counts[users]
    dev = stars - avg

    # Expand each review into one entry per cuisine of its business.
    bc = biz_cuisine.tocsr()
    n_c = (bc.indptr[biz + 1] - bc.indptr[biz]).astype(np.int64)
    total = int(n_c.sum())
    starts = np.repeat(bc.indptr[biz].astype(np.int64), n_c)
    offsets = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(n_c) - n_c, n_c)
    cols_e = bc.indices[starts + offsets].astype(np.int64)
    rows_e = np.repeat(rows, n_c)
    dev_e = np.repeat(dev, n_c)

    # Group by (user row, cuisine): sum of deviations and number of reviews.
    n_cuisines = bc.shape[1]
    keys, inverse = np.unique(rows_e * n_cuisines + cols_e, return_inverse=True)
    dev_sum = np.bincount(inverse, weights=dev_e, minlength=keys.size)
    count = np.bincount(inverse, minlength=keys.size).astype(np.float64)
    r, c = np.divmod(keys, n_cuisines)
    shape = (user_ids.size, n_cuisines)
    # Build both from the same (row, col) list so they share one pattern, even
    # where a mean deviation is exactly 0.
    values = sparse.csr_matrix((dev_sum / count, (r, c)), shape=shape)
    weights = sparse.csr_matrix((count, (r, c)), shape=shape)
    return user_ids, values, weights


# Fast path for review lines. Yelp writes the keys in a fixed order, so the ids
# and stars can be read without parsing the (long) review text. Lines that do
# not match fall back to json.loads.
_REVIEW_RX = re.compile(
    rb'\{"review_id":"[^"]*","user_id":"([^"]*)","business_id":"([^"]*)","stars":([0-9.]+)'
)


def iter_reviews(path: Path):
    with open(path, "rb") as f:
        for line in f:
            m = _REVIEW_RX.match(line)
            if m:
                yield m.group(1), m.group(2), float(m.group(3))
            elif line.strip():
                r = json.loads(line)
                yield r["user_id"].encode(), r["business_id"].encode(), float(r["stars"])


def main() -> int:
    t0 = time.time()
    if not (RAW / "business.json").exists() or not (RAW / "review.json").exists():
        print(f"ERROR: put business.json and review.json in {RAW}")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- Businesses ---------------------------------------------------------
    rows = []
    total_biz = 0
    for line in open(RAW / "business.json", encoding="utf-8"):
        b = json.loads(line)
        total_biz += 1
        cats = split_yelp_categories(b.get("categories"))
        if not is_kept(cats):
            continue
        metro = assign_metro(b.get("latitude"), b.get("longitude"))
        if metro is None:
            continue
        rows.append({
            "business_id": b["business_id"],
            "metro": metro,
            "lat": b["latitude"],
            "lng": b["longitude"],
            "stars": b["stars"],
            "review_count": b["review_count"],
            "is_restaurant": "Restaurants" in cats,
            "cuisines": "|".join(cuisines_from_yelp(cats, b.get("name"))),
        })
    bdf = pd.DataFrame(rows)
    biz_index = {bid.encode(): i for i, bid in enumerate(bdf["business_id"])}
    print(f"Businesses: {total_biz:,} in file, {len(bdf):,} kept (Restaurants or Food, in a metro)")

    # Business x cuisine 0/1 matrix.
    r_idx, c_idx = [], []
    for i, cs in enumerate(bdf["cuisines"]):
        for c in cs.split("|") if cs else ():
            r_idx.append(i)
            c_idx.append(CUISINE_INDEX[c])
    biz_cuisine = sparse.csr_matrix(
        (np.ones(len(r_idx), dtype=np.float64), (r_idx, c_idx)), shape=(len(bdf), len(CUISINES))
    )

    # ---- Reviews (streamed) -------------------------------------------------
    user_index: dict[bytes, int] = {}
    u_list, b_list, s_list = [], [], []
    total_reviews = 0
    for uid, bid, stars in iter_reviews(RAW / "review.json"):
        total_reviews += 1
        bi = biz_index.get(bid)
        if bi is None:
            continue
        ui = user_index.setdefault(uid, len(user_index))
        u_list.append(ui)
        b_list.append(bi)
        s_list.append(stars)
        if total_reviews % 1_000_000 == 0:
            print(f"  read {total_reviews:,} reviews ({time.time() - t0:.0f}s)", flush=True)
    users = np.asarray(u_list, dtype=np.int32)
    biz = np.asarray(b_list, dtype=np.int32)
    stars = np.asarray(s_list, dtype=np.int8)
    del u_list, b_list, s_list
    print(f"Reviews: {total_reviews:,} in file, {biz.size:,} of kept businesses, "
          f"by {len(user_index):,} users")

    # ---- Coverage -----------------------------------------------------------
    has_cuisine = np.asarray(biz_cuisine.getnnz(axis=1) > 0)
    is_rest = bdf["is_restaurant"].to_numpy()
    rev_has = has_cuisine[biz]
    rev_rest = is_rest[biz]
    cov_rest = float(rev_has[rev_rest].mean())
    cov_all = float(rev_has.mean())

    # ---- Per metro ----------------------------------------------------------
    rev_per_biz = np.bincount(biz, minlength=len(bdf))
    bdf["reviews_in_file"] = rev_per_biz
    per_metro = (bdf.groupby("metro")
                 .agg(businesses=("business_id", "size"),
                      restaurants=("is_restaurant", "sum"),
                      reviews=("reviews_in_file", "sum"))
                 .sort_values("reviews", ascending=False))

    # ---- User x cuisine matrix ---------------------------------------------
    user_ids, values, weights = build_user_cuisine(users, biz, stars, biz_cuisine)

    # ---- Cuisine counts -----------------------------------------------------
    cuisine_biz = np.asarray(biz_cuisine.sum(axis=0)).ravel().astype(int)
    cuisine_rev = np.asarray((sparse.csr_matrix(
        (np.ones(biz.size), (np.zeros(biz.size, dtype=np.int32), biz)), shape=(1, len(bdf))
    ) @ biz_cuisine).todense()).ravel().astype(int)

    # ---- Save ---------------------------------------------------------------
    bdf.drop(columns=["reviews_in_file"]).to_csv(OUT / "businesses.csv", index=False)
    np.savez_compressed(OUT / "reviews.npz", user=users, biz=biz, stars=stars)
    sparse.save_npz(OUT / "user_cuisine_values.npz", values)
    sparse.save_npz(OUT / "user_cuisine_weights.npz", weights)
    np.save(OUT / "user_cuisine_user_ids.npy", user_ids)

    summary = {
        "businesses_in_file": total_biz,
        "businesses_kept": int(len(bdf)),
        "restaurants_kept": int(is_rest.sum()),
        "reviews_in_file": total_reviews,
        "reviews_kept": int(biz.size),
        "users": len(user_index),
        "training_users": int(user_ids.size),
        "min_user_reviews": MIN_USER_REVIEWS,
        "coverage_restaurant_reviews": cov_rest,
        "coverage_all_kept_reviews": cov_all,
        "metros": per_metro.reset_index().to_dict(orient="records"),
        "cuisines": {c: {"businesses": int(cuisine_biz[i]), "reviews": int(cuisine_rev[i])}
                     for i, c in enumerate(CUISINES)},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=int))

    # ---- Print --------------------------------------------------------------
    print("\nMetros (by reviews):")
    print(f"  {'metro':<15}{'businesses':>12}{'restaurants':>13}{'reviews':>12}")
    for metro, r in per_metro.iterrows():
        print(f"  {metro:<15}{r.businesses:>12,}{r.restaurants:>13,}{r.reviews:>12,}")
    print(f"  {'total':<15}{len(bdf):>12,}{int(is_rest.sum()):>13,}{biz.size:>12,}")

    print(f"\nTraining matrix: {user_ids.size:,} users with >= {MIN_USER_REVIEWS} restaurant reviews "
          f"x {len(CUISINES)} cuisines, {weights.nnz:,} filled cells "
          f"({weights.nnz / max(1, user_ids.size * len(CUISINES)):.1%})")

    order = np.argsort(-cuisine_rev)
    print("\nMost reviewed cuisines:", ", ".join(f"{CUISINES[i]} {cuisine_rev[i]:,}" for i in order[:12]))
    print("Least reviewed cuisines:", ", ".join(f"{CUISINES[i]} {cuisine_rev[i]:,}" for i in order[-8:]))

    print(f"\nCoverage, reviews of Restaurants-tagged businesses: {cov_rest:.1%}")
    print(f"Coverage, all kept reviews (Restaurants or Food):  {cov_all:.1%}")
    passed = cov_rest >= COVERAGE_TARGET
    print(f"\nPhase 1 check (>= {COVERAGE_TARGET:.0%} of restaurant reviews map to a cuisine): "
          f"{'PASS' if passed else 'FAIL'}   ({time.time() - t0:.0f}s)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
