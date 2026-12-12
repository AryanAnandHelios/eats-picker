"""Shared helpers for Phase 2: load the prepared Yelp data and make the splits.

The splits are fixed by a seed so training and evaluation always agree on
which users are held out:

* test users (20%): never trained on, used once for the final evaluation
* validation users (10% of the rest): used to pick k and the regularization
* training users: everyone else with at least 10 restaurant reviews
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.categories import CUISINE_INDEX, CUISINES  # noqa: E402
from scripts.prepare_yelp import build_user_cuisine  # noqa: E402

PREPARED = Path(__file__).resolve().parent.parent / "data" / "prepared"
SEED = 42
TEST_FRACTION = 0.20
VALIDATION_FRACTION = 0.10
HIDE_FRACTION = 0.20


@dataclass
class YelpData:
    businesses: pd.DataFrame
    biz_cuisine: sparse.csr_matrix
    users: np.ndarray      # per review
    biz: np.ndarray        # per review
    stars: np.ndarray      # per review
    matrix_user_ids: np.ndarray
    values: sparse.csr_matrix
    weights: sparse.csr_matrix


def biz_cuisine_matrix(cuisine_strings) -> sparse.csr_matrix:
    rows, cols = [], []
    for i, cs in enumerate(cuisine_strings):
        if isinstance(cs, str) and cs:
            for c in cs.split("|"):
                rows.append(i)
                cols.append(CUISINE_INDEX[c])
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(cuisine_strings), len(CUISINES)))


def load() -> YelpData:
    if not (PREPARED / "reviews.npz").exists():
        raise SystemExit(f"Missing {PREPARED}. Run scripts/prepare_yelp.py first.")
    bdf = pd.read_csv(PREPARED / "businesses.csv")
    r = np.load(PREPARED / "reviews.npz")
    return YelpData(
        businesses=bdf,
        biz_cuisine=biz_cuisine_matrix(bdf["cuisines"].tolist()),
        users=r["user"], biz=r["biz"], stars=r["stars"],
        matrix_user_ids=np.load(PREPARED / "user_cuisine_user_ids.npy"),
        values=sparse.load_npz(PREPARED / "user_cuisine_values.npz").tocsr(),
        weights=sparse.load_npz(PREPARED / "user_cuisine_weights.npz").tocsr(),
    )


def tagged_review_counts(data: YelpData) -> np.ndarray:
    """Cuisine-tagged reviews per matrix row (the n in the choice target)."""
    has_cuisine = np.asarray(data.biz_cuisine.getnnz(axis=1) > 0)
    n_all = np.bincount(data.users[has_cuisine[data.biz]], minlength=int(data.users.max()) + 1)
    return n_all[data.matrix_user_ids].astype(float)


def split_rows(n_rows: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row indexes (into the user x cuisine matrix) for train, validation, test."""
    perm = np.random.default_rng(seed).permutation(n_rows)
    n_test = int(round(n_rows * TEST_FRACTION))
    test = np.sort(perm[:n_test])
    rest = perm[n_test:]
    n_val = int(round(rest.size * VALIDATION_FRACTION))
    return np.sort(rest[n_val:]), np.sort(rest[:n_val]), test


@dataclass
class HeldOut:
    """Eval users with 20% of their reviews hidden.

    users: original user index per eval user (row order of the dense arrays)
    w, v:  dense (eval users x cuisines) review counts and mean star deviations
           from VISIBLE reviews (build_user_cuisine output)
    visible_avg: each user's average star over visible cuisine-tagged reviews
    vis_*: visible reviews; hid_*: hidden reviews (user given as row index)
    """
    users: np.ndarray
    w: np.ndarray
    v: np.ndarray
    visible_avg: np.ndarray
    n_visible: np.ndarray   # visible cuisine-tagged reviews per user
    vis_row: np.ndarray
    vis_biz: np.ndarray
    hid_row: np.ndarray
    hid_biz: np.ndarray
    hid_stars: np.ndarray


def hide_reviews(data: YelpData, eval_user_ids: np.ndarray, seed: int = SEED + 1) -> HeldOut:
    has_cuisine = np.asarray(data.biz_cuisine.getnnz(axis=1) > 0)
    is_eval = np.zeros(int(data.users.max()) + 1, dtype=bool)
    is_eval[eval_user_ids] = True
    sel = is_eval[data.users] & has_cuisine[data.biz]
    u, b, s = data.users[sel], data.biz[sel], data.stars[sel]
    hidden = np.random.default_rng(seed).random(u.size) < HIDE_FRACTION

    ids, vals, wts = build_user_cuisine(u[~hidden], b[~hidden], s[~hidden], data.biz_cuisine, min_reviews=1)
    # Users whose every review got hidden have no row; give them an empty one.
    row_of = np.full(is_eval.size, -1, dtype=np.int64)
    row_of[eval_user_ids] = np.arange(eval_user_ids.size)
    w = np.zeros((eval_user_ids.size, len(CUISINES)))
    v = np.zeros_like(w)
    w[row_of[ids]] = wts.toarray()
    v[row_of[ids]] = vals.toarray()

    rows_vis = row_of[u[~hidden]]
    cnt = np.bincount(rows_vis, minlength=eval_user_ids.size)
    tot = np.bincount(rows_vis, weights=s[~hidden].astype(float), minlength=eval_user_ids.size)
    avg = np.divide(tot, cnt, out=np.full(eval_user_ids.size, np.nan), where=cnt > 0)
    return HeldOut(users=eval_user_ids, w=w, v=v, visible_avg=avg, n_visible=cnt.astype(float),
                   vis_row=rows_vis, vis_biz=b[~hidden],
                   hid_row=row_of[u[hidden]], hid_biz=b[hidden], hid_stars=s[hidden])
