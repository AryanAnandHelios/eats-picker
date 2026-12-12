"""Phase 2: train the cuisine vectors with weighted ALS.

1. Split users (scripts/yelp_split.py). The 20% test users are never touched here.
2. Build the training target: how much more often than a typical person each
   user picks each cuisine (app.model.choice_values), on every cell.
3. Pick k and the regularization on the validation users by hit rate at 10
   (all restaurants in their metro, popularity weight fixed at the default).
   Rule, fixed before looking at the results: among settings within one
   standard error of the best hit rate, take the smallest k, then the largest
   regularization (the simplest model that is as good as the best).
4. With that model, pick the popularity weight beta by the same hit rate.
5. Train on training + validation users and save artifacts/cuisine_vectors.npz.
   scripts/evaluate.py then runs the test users once and sets the calibration.

Run from the backend folder:  .venv/bin/python scripts/train_cuisine_als.py
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import (  # noqa: E402
    ARTIFACT, DEFAULT_POPULARITY_WEIGHT, CuisineModel, _solve_side, choice_values,
    choice_weights, train_als,
)
from scripts.evaluate import hit_rates  # noqa: E402
from scripts.yelp_split import hide_reviews, load, split_rows, tagged_review_counts  # noqa: E402

K_GRID = (16, 20, 24)
REG_GRID = (20.0, 80.0, 200.0)
BETA_GRID = (0.4, 0.6, 0.8, 1.0, 1.3, 1.7)
ITERS = 15


def main() -> int:
    t0 = time.time()
    data = load()
    train_rows, val_rows, test_rows = split_rows(data.matrix_user_ids.size)
    print(f"Users with >= 10 restaurant reviews: {data.matrix_user_ids.size:,} "
          f"(train {train_rows.size:,}, validation {val_rows.size:,}, test {test_rows.size:,}, test untouched)")

    counts = data.weights.toarray()          # reviews per (user, cuisine)
    n_tagged = tagged_review_counts(data)    # cuisine-tagged reviews per user
    rates = counts[train_rows].sum(axis=0) / n_tagged[train_rows].sum()

    def target(rows):
        return choice_values(counts[rows], n_tagged[rows], rates), choice_weights(counts[rows])

    held = hide_reviews(data, data.matrix_user_ids[val_rows])
    v_val = choice_values(held.w, held.n_visible, rates)
    w_val = choice_weights(held.w)
    v_tr, w_tr = target(train_rows)

    print("\nTuning k and regularization on validation users (hit rate at 10, all restaurants):")
    results = []
    for k in K_GRID:
        for reg in REG_GRID:
            _, items = train_als(v_tr, w_tr, k=k, reg=reg, iters=ITERS)
            users = _solve_side(w_val, v_val, items, reg)
            r, _ = hit_rates(data, held, users, items, good_pool=False, pop_weight=DEFAULT_POPULARITY_WEIGHT)
            results.append({"k": k, "reg": reg, "hit_rate": r["model"], "users": r["users"],
                            "items": items, "user_vecs": users})
            print(f"  k={k:<3} reg={reg:<6} hit rate {r['model']:.2%}  ({time.time() - t0:.0f}s)", flush=True)

    best = max(results, key=lambda r: r["hit_rate"])
    se = math.sqrt(best["hit_rate"] * (1 - best["hit_rate"]) / best["users"])
    near_best = [r for r in results if r["hit_rate"] >= best["hit_rate"] - se]
    chosen = min(near_best, key=lambda r: (r["k"], -r["reg"]))
    print(f"\nBest hit rate {best['hit_rate']:.2%} (one standard error = {se:.2%}). "
          f"Simplest setting within one standard error: k={chosen['k']} reg={chosen['reg']} "
          f"({chosen['hit_rate']:.2%})")

    print("\nTuning the popularity weight beta (validation, hit rate at 10):")
    beta_results = []
    for beta in BETA_GRID:
        r_all, _ = hit_rates(data, held, chosen["user_vecs"], chosen["items"], False, pop_weight=beta)
        r_good, _ = hit_rates(data, held, chosen["user_vecs"], chosen["items"], True, pop_weight=beta)
        beta_results.append({"beta": beta, "all": r_all["model"], "good": r_good["model"]})
        print(f"  beta={beta:<4} all restaurants {r_all['model']:.2%}   4.0+ and 30+ reviews {r_good['model']:.2%}",
              flush=True)
    beta = max(beta_results, key=lambda r: r["all"])["beta"]
    print(f"Chosen beta={beta}")

    fit_rows = np.sort(np.concatenate([train_rows, val_rows]))
    rates_fit = counts[fit_rows].sum(axis=0) / n_tagged[fit_rows].sum()
    v_fit = choice_values(counts[fit_rows], n_tagged[fit_rows], rates_fit)
    _, items = train_als(v_fit, choice_weights(counts[fit_rows]), k=chosen["k"], reg=chosen["reg"], iters=ITERS)
    model = CuisineModel(vectors=items, reg=chosen["reg"], popularity_weight=beta, rates=rates_fit, meta={
        "k": chosen["k"], "reg": chosen["reg"], "iters": ITERS, "popularity_weight": beta,
        "train_users": int(fit_rows.size), "target": "choice (log lift), all cells",
        "tuning": [{k: v for k, v in r.items() if k not in ("items", "user_vecs")} for r in results],
        "beta_tuning": beta_results,
        "source": "Yelp Open Dataset (non-commercial learning use)",
    })
    model.save(ARTIFACT)
    print(f"\nTrained on {fit_rows.size:,} users. Saved {ARTIFACT}")
    for c in ("Pho", "Ramen", "Tacos", "Sushi", "Burgers"):
        print(f"  nearest to {c}: " + ", ".join(f"{n} ({s:.2f})" for n, s in model.nearest(c, 5)))
    print(f"({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
