"""Phase 2 evaluation: hit rate at 10 on held-out Yelp users, against baselines.

For each held-out user (never trained on):
  1. Hide 20% of their reviews. Fold their taste vector in from the other 80%.
  2. Rank restaurants in their home metro (the metro of most of their visible
     reviews), skipping places they already reviewed in the visible 80%.
  3. A hit means at least one hidden review they rated 4 or 5 stars is in
     the top 10.

Rankers compared:
  model           personal + 0.6 (quality - 4.2) + beta log(1 + reviews)   (the app's formula)
  taste only      personal                          (what the cuisine vectors add)
  quality only    0.6 (quality - 4.2)
  highest rated   Yelp stars, ties by review count  (baseline)
  most reviewed   review count                      (baseline)

Three candidate pools are reported:
  all restaurants         every restaurant in the metro (the spec's wording,
                          and the pool the Phase 2 check uses)
  4.0+ and 30+ reviews    the same filter the Decider applies to candidates
  60 most reviewed ...    a short popular list, like Google Nearby Search returns

The 0 to 10 match score calibration is also set here: the raw scores of the
model's top-10 picks for these users map their 10th percentile to 7 and 90th
to 9 (the "4.0+ and 30+ reviews" pool, which is closest to what the app sees).

Run from the backend folder:  .venv/bin/python scripts/evaluate.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import (  # noqa: E402
    ARTIFACT, QUALITY_PRIOR, QUALITY_WEIGHT, CuisineModel, _solve_side,
    calibration_from_percentiles, choice_values, choice_weights, quality,
)
from scripts.yelp_split import HeldOut, YelpData, hide_reviews, load, split_rows  # noqa: E402

TOP_N = 10
LIKED = 4
REPORT = ARTIFACT.parent / "phase2_report.json"


def home_metros(data: YelpData, held: HeldOut) -> np.ndarray:
    metros = data.businesses["metro"].to_numpy()
    codes, uniq = np.unique(metros, return_inverse=True)
    n = held.users.size
    counts = np.zeros((n, codes.size), dtype=np.int64)
    np.add.at(counts, (held.vis_row, uniq[held.vis_biz]), 1)
    home = np.where(counts.sum(axis=1) > 0, codes[counts.argmax(axis=1)], None)
    return home


def hit_rates(data: YelpData, held: HeldOut, user_vecs: np.ndarray, items: np.ndarray,
              good_pool: bool, popular_top: int | None = None,
              pop_weight: float = 0.0) -> tuple[dict, np.ndarray]:
    """Hit rate at TOP_N for each ranker. Also returns the model's top-N raw scores.

    popular_top: keep only the N most reviewed places of each metro's pool, like
    the short, popularity-ranked candidate list Google Nearby Search returns.
    """
    b = data.businesses
    bc = data.biz_cuisine
    n_cuis = bc.getnnz(axis=1)
    pool_mask = b["is_restaurant"].to_numpy() & (n_cuis > 0)
    if good_pool:
        pool_mask &= (b["stars"].to_numpy() >= 4.0) & (b["review_count"].to_numpy() >= 30)
    rest_vecs = (bc @ items) / np.maximum(n_cuis, 1)[:, None]
    qual = np.array([quality(s, n) for s, n in zip(b["stars"], b["review_count"])])
    qual_term = QUALITY_WEIGHT * (qual - QUALITY_PRIOR)
    stars = b["stars"].to_numpy(dtype=float)
    revs = b["review_count"].to_numpy(dtype=float)
    static = {
        "highest rated": stars + revs / (revs.max() + 1.0),   # review count breaks ties
        "most reviewed": revs,
    }

    home = home_metros(data, held)
    metros = b["metro"].to_numpy()
    rankers = ["model", "taste only", "quality only", "highest rated", "most reviewed"]
    hits = {r: 0 for r in rankers}
    n_users = 0
    top_raw = []

    for metro in np.unique(metros):
        pool = np.flatnonzero(pool_mask & (metros == metro))
        if popular_top is not None and pool.size > popular_top:
            pool = pool[np.argsort(-revs[pool], kind="stable")[:popular_top]]
        if pool.size == 0:
            continue
        pos_in_pool = np.full(len(b), -1)
        pos_in_pool[pool] = np.arange(pool.size)
        users = np.flatnonzero(home == metro)
        if users.size == 0:
            continue
        # Positives: hidden, liked, in this pool, not already reviewed in the visible part.
        sel = np.isin(held.hid_row, users) & (held.hid_stars >= LIKED) & (pos_in_pool[held.hid_biz] >= 0)
        vis_sel = np.isin(held.vis_row, users) & (pos_in_pool[held.vis_biz] >= 0)
        local = np.full(held.users.size, -1)
        local[users] = np.arange(users.size)
        pos = np.zeros((users.size, pool.size), dtype=bool)
        pos[local[held.hid_row[sel]], pos_in_pool[held.hid_biz[sel]]] = True
        seen = np.zeros_like(pos)
        seen[local[held.vis_row[vis_sel]], pos_in_pool[held.vis_biz[vis_sel]]] = True
        pos &= ~seen
        has_pos = pos.any(axis=1)
        n_users += int(has_pos.sum())

        personal = user_vecs[users] @ rest_vecs[pool].T
        scores = {
            "model": personal + qual_term[pool] + pop_weight * np.log1p(revs[pool]),
            "taste only": personal,
            "quality only": np.broadcast_to(qual_term[pool], personal.shape),
            "highest rated": np.broadcast_to(static["highest rated"][pool], personal.shape),
            "most reviewed": np.broadcast_to(static["most reviewed"][pool], personal.shape),
        }
        for r in rankers:
            s = np.where(seen, -np.inf, scores[r])
            k = min(TOP_N, pool.size)
            top = np.argpartition(-s, k - 1, axis=1)[:, :k]
            got = np.take_along_axis(pos, top, axis=1).any(axis=1)
            hits[r] += int((got & has_pos).sum())
            if r == "model":
                top_raw.append(np.take_along_axis(s, top, axis=1)[has_pos].ravel())

    rates = {r: hits[r] / max(n_users, 1) for r in rankers}
    rates["users"] = n_users
    return rates, np.concatenate(top_raw) if top_raw else np.array([])


def evaluate(data: YelpData, model: CuisineModel, rows: np.ndarray) -> dict:
    held = hide_reviews(data, data.matrix_user_ids[rows])
    # Fold-in from the visible 80%, with the same choice target as training.
    v = choice_values(held.w, held.n_visible, model.rates)
    user_vecs = _solve_side(choice_weights(held.w), v, model.vectors, model.reg)
    out = {}
    for name, good, top in (("all restaurants", False, None),
                            ("4.0+ and 30+ reviews", True, None),
                            ("60 most reviewed with 4.0+ and 30+", True, 60)):
        rates, top_raw = hit_rates(data, held, user_vecs, model.vectors, good,
                                   popular_top=top, pop_weight=model.popularity_weight)
        out[name] = {"rates": rates, "top_raw": top_raw}
    return out


def print_rates(results: dict) -> None:
    for pool, r in results.items():
        rates = r["rates"]
        print(f"\n  Pool: {pool} ({rates['users']:,} users with a liked hidden review in the pool)")
        for k in ("model", "taste only", "quality only", "highest rated", "most reviewed"):
            print(f"    {k:<15} hit rate at {TOP_N}: {rates[k]:.2%}")


def main() -> int:
    t0 = time.time()
    data = load()
    model = CuisineModel.load(ARTIFACT)
    _, _, test_rows = split_rows(data.matrix_user_ids.size)
    print(f"Evaluating on {test_rows.size:,} held-out test users "
          f"(k={model.k}, reg={model.reg}, beta={model.popularity_weight}, "
          f"trained on {model.meta.get('train_users', '?'):,} other users)")

    results = evaluate(data, model, test_rows)
    print_rates(results)

    near = model.nearest("Pho", 5)
    ramen_ok = "Ramen" in [c for c, _ in near]
    ramen_rank = [c for c, _ in model.nearest("Pho", len(model.cuisines) - 1)].index("Ramen") + 1
    print("\n  Pho's 5 nearest cuisines: " + ", ".join(f"{c} ({s:.2f})" for c, s in near)
          + f". Ramen is number {ramen_rank} of {len(model.cuisines) - 1}.")

    good = results["4.0+ and 30+ reviews"]
    p10, p90 = np.percentile(good["top_raw"], [10, 90])
    model.calib_center, model.calib_scale = calibration_from_percentiles(float(p10), float(p90))
    model.meta["calibration"] = {"top10_raw_p10": float(p10), "top10_raw_p90": float(p90)}
    model.save(ARTIFACT)
    print(f"\n  Calibration: raw {p10:.3f} -> 7.0, raw {p90:.3f} -> 9.0 "
          f"(center {model.calib_center:.3f}, scale {model.calib_scale:.3f}). Saved to {ARTIFACT.name}")

    primary = results["all restaurants"]["rates"]
    beats = primary["model"] > primary["highest rated"] and primary["model"] > primary["most reviewed"]
    report = {
        "test_users": int(test_rows.size),
        "k": model.k, "reg": model.reg, "popularity_weight": model.popularity_weight,
        "pho_nearest": near,
        "ramen_rank_for_pho": ramen_rank,
        "pools": {p: r["rates"] for p, r in results.items()},
        "calibration": model.meta["calibration"],
        "check_ramen_near_pho": ramen_ok,
        "check_beats_baselines_all_restaurants": beats,
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"\nPhase 2 checks:")
    print(f"  Ramen among Pho's 5 nearest: {'PASS' if ramen_ok else 'FAIL'}")
    print(f"  Model beats both baselines (all restaurants): {'PASS' if beats else 'FAIL'}")
    print(f"  ({time.time() - t0:.0f}s)")
    return 0 if (ramen_ok and beats) else 1


if __name__ == "__main__":
    raise SystemExit(main())
