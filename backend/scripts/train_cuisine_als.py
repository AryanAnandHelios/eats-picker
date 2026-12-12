"""Phase 2: train the cuisine vectors with weighted ALS.

1. Split users (scripts/yelp_split.py): the 20% test users are never touched here.
2. Pick k (16, 20, 24) and the regularization on the validation users: fold
   each one in from 80% of their reviews, then predict how far above or below
   their own average they rated the hidden 20%. Lowest error wins.
3. Train on all training + validation users with the winner and save
   artifacts/cuisine_vectors.npz. scripts/evaluate.py then adds the calibration.

Run from the backend folder:  .venv/bin/python scripts/train_cuisine_als.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import ARTIFACT, CuisineModel, _solve_side, train_als, weighted_rmse  # noqa: E402
from scripts.yelp_split import YelpData, hide_reviews, load, split_rows  # noqa: E402

K_GRID = (16, 20, 24)
REG_GRID = (2.0, 5.0, 10.0, 25.0, 50.0)
ITERS = 15


def hidden_deviation_rmse(data: YelpData, held, items: np.ndarray, reg: float) -> tuple[float, float]:
    """RMSE of predicted (star - visible average) on hidden reviews, and of predicting 0."""
    users = _solve_side(held.w, held.v, items, reg)  # fold-in = the ALS user step
    ok = ~np.isnan(held.visible_avg[held.hid_row])
    rows, biz = held.hid_row[ok], held.hid_biz[ok]
    target = held.hid_stars[ok] - held.visible_avg[rows]
    bc = data.biz_cuisine
    rest_vecs = (bc @ items) / np.maximum(bc.getnnz(axis=1), 1)[:, None]
    pred = np.einsum("ij,ij->i", users[rows], rest_vecs[biz])
    return float(np.sqrt(np.mean((pred - target) ** 2))), float(np.sqrt(np.mean(target ** 2)))


def main() -> int:
    t0 = time.time()
    data = load()
    train_rows, val_rows, test_rows = split_rows(data.matrix_user_ids.size)
    print(f"Users with >= 10 restaurant reviews: {data.matrix_user_ids.size:,} "
          f"(train {train_rows.size:,}, validation {val_rows.size:,}, test {test_rows.size:,}, test untouched)")

    V = data.values.toarray()
    W = data.weights.toarray()
    held = hide_reviews(data, data.matrix_user_ids[val_rows])

    results = []
    print(f"\nTuning on validation users (hidden-review deviation RMSE, lower is better):")
    for k in K_GRID:
        for reg in REG_GRID:
            _, items = train_als(V[train_rows], W[train_rows], k=k, reg=reg, iters=ITERS)
            rmse, zero = hidden_deviation_rmse(data, held, items, reg)
            results.append({"k": k, "reg": reg, "rmse": rmse, "zero_rmse": zero})
            print(f"  k={k:<3} reg={reg:<5} rmse={rmse:.4f}  (predict-0 baseline {zero:.4f})  "
                  f"{time.time() - t0:.0f}s", flush=True)
    best = min(results, key=lambda r: r["rmse"])
    print(f"\nBest: k={best['k']} reg={best['reg']} rmse={best['rmse']:.4f} "
          f"vs {best['zero_rmse']:.4f} for predicting 0 "
          f"({1 - best['rmse'] / best['zero_rmse']:.1%} lower)")

    fit_rows = np.sort(np.concatenate([train_rows, val_rows]))
    users, items = train_als(V[fit_rows], W[fit_rows], k=best["k"], reg=best["reg"], iters=ITERS)
    fit = weighted_rmse(V[fit_rows], W[fit_rows], users, items)
    model = CuisineModel(vectors=items, reg=best["reg"], meta={
        "k": best["k"], "reg": best["reg"], "iters": ITERS, "train_users": int(fit_rows.size),
        "train_weighted_rmse": fit, "tuning": results,
        "source": "Yelp Open Dataset (non-commercial learning use)",
    })
    model.save(ARTIFACT)
    print(f"Final fit on {fit_rows.size:,} users: weighted RMSE {fit:.4f}. Saved {ARTIFACT}")

    for c in ("Pho", "Ramen", "Tacos", "Sushi", "Burgers"):
        print(f"  nearest to {c}: " + ", ".join(f"{n} ({s:.2f})" for n, s in model.nearest(c, 5)))
    print(f"({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
