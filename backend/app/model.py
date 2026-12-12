"""Cuisine taste model: training (weighted ALS), fold-in, and scoring.

The model learns one vector per cuisine. A person's taste is one vector of the
same length, and how much they should like a cuisine is the dot product of
the two. See docs/SPEC.md section 5.

* train_als: factorize the user x cuisine matrix (Phase 2, offline).
* CuisineModel.fold_in: a new person's vector from their signals (ridge
  regression against the fixed cuisine vectors).
* CuisineModel.raw_score / match_score: score one restaurant for one person.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .categories import CUISINE_INDEX, CUISINES

ARTIFACT = Path(__file__).resolve().parent.parent / "artifacts" / "cuisine_vectors.npz"

# Scoring constants from the spec.
QUALITY_PRIOR = 4.2      # rating every place is shrunk toward
QUALITY_PRIOR_N = 50     # how many "virtual reviews" the prior is worth
QUALITY_WEIGHT = 0.6
MOOD_BOOST = 0.3

# Signal values from the spec (section 5, fold-in).
FAVORITE = 1.5
DISLIKED = -1.5
CHIP_LOVE = 1.0
CHIP_SKIP = -1.5
THIS_OR_THAT_PICK = 1.0


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _solve_side(weights: np.ndarray, values: np.ndarray, fixed: np.ndarray, reg: float) -> np.ndarray:
    """One ALS half-step.

    For each row r, solve  (F^T diag(w_r) F + reg I) x_r = F^T (w_r * v_r),
    where F is the fixed side. weights and values are dense (rows x cols),
    with weight 0 where a cell is unobserved.
    """
    n, k = weights.shape[0], fixed.shape[1]
    outer = (fixed[:, :, None] * fixed[:, None, :]).reshape(fixed.shape[0], k * k)
    a = (weights @ outer).reshape(n, k, k)
    a += reg * np.eye(k)
    b = (weights * values) @ fixed
    return np.linalg.solve(a, b[:, :, None])[:, :, 0]


def train_als(values: np.ndarray, weights: np.ndarray, k: int, reg: float,
              iters: int = 15, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Weighted ALS on observed cells only (weight 0 = unobserved).

    values, weights: dense (users x cuisines). Returns (user_vecs, cuisine_vecs).
    Minimizes  sum_obs w_uc (v_uc - x_u . y_c)^2 + reg (|X|^2 + |Y|^2).
    """
    rng = np.random.default_rng(seed)
    n_users, n_items = values.shape
    users = rng.normal(0, 0.1, (n_users, k))
    items = rng.normal(0, 0.1, (n_items, k))
    for _ in range(iters):
        users = _solve_side(weights, values, items, reg)
        items = _solve_side(weights.T, values.T, users, reg)
    return users, items


def weighted_rmse(values: np.ndarray, weights: np.ndarray, users: np.ndarray, items: np.ndarray) -> float:
    pred = users @ items.T
    mask = weights > 0
    err = (values - pred)[mask]
    return float(np.sqrt(np.sum(weights[mask] * err ** 2) / np.sum(weights[mask])))


# ---------------------------------------------------------------------------
# Signals and fold-in
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Signal:
    """One thing a person told us: a value applied to a set of cuisines.

    Examples:
      Signal(("Ramen",), CHIP_LOVE, source="chip")
      Signal(("Japanese", "Ramen"), FAVORITE, source="Ramen Dojo")
      Signal(("Thai",), 4 - 3.4, source="Takeout: Thai Basil")   # rating - their average
    `source` is kept for the reason line ("Because you loved Ramen Dojo").
    """
    cuisines: tuple[str, ...]
    value: float
    weight: float = 1.0
    source: str = ""


def quality(rating: float | None, n: int | None,
            prior: float = QUALITY_PRIOR, prior_n: float = QUALITY_PRIOR_N) -> float:
    """Rating shrunk toward the prior by review count: (n r + 50 * 4.2) / (n + 50)."""
    if rating is None or not n:
        return prior
    return (n * rating + prior_n * prior) / (n + prior_n)


@dataclass
class CuisineModel:
    vectors: np.ndarray                     # cuisines x k
    reg: float
    cuisines: tuple[str, ...] = CUISINES
    calib_center: float = 0.0               # raw score that maps to 5.0
    calib_scale: float = 0.25               # raw units per logit unit
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.index = {c: i for i, c in enumerate(self.cuisines)}
        if self.vectors.shape[0] != len(self.cuisines):
            raise ValueError("one vector per cuisine expected")

    @property
    def k(self) -> int:
        return self.vectors.shape[1]

    # ---- persistence --------------------------------------------------------
    def save(self, path: Path = ARTIFACT) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, vectors=self.vectors.astype(np.float32),
                 cuisines=np.array(self.cuisines), reg=self.reg,
                 calib_center=self.calib_center, calib_scale=self.calib_scale,
                 meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path: Path = ARTIFACT) -> "CuisineModel":
        z = np.load(path, allow_pickle=False)
        cuisines = tuple(str(c) for c in z["cuisines"])
        if cuisines != CUISINES:
            raise ValueError("artifact cuisine list differs from app.categories; retrain")
        return cls(vectors=z["vectors"].astype(np.float64), reg=float(z["reg"]),
                   cuisines=cuisines, calib_center=float(z["calib_center"]),
                   calib_scale=float(z["calib_scale"]), meta=json.loads(str(z["meta"])))

    # ---- taste vector -------------------------------------------------------
    def _idx(self, names: Iterable[str]) -> list[int]:
        return [self.index[n] for n in names if n in self.index]

    def fold_in(self, signals: Sequence[Signal]) -> np.ndarray:
        """Ridge regression of the signals against the fixed cuisine vectors.

        Each signal adds its value (times weight) to every cuisine it names.
        Solves (Y^T diag(w) Y + reg I) u = Y^T s, which is exactly the ALS user
        step, so a folded-in person lives in the same space as training users.
        No signals gives the zero vector (a neutral taste).
        """
        w = np.zeros(len(self.cuisines))
        s = np.zeros(len(self.cuisines))
        for sig in signals:
            for i in self._idx(sig.cuisines):
                w[i] += sig.weight
                s[i] += sig.weight * sig.value
        return self.fold_in_arrays(w, s)

    def fold_in_arrays(self, w: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Fold-in from per-cuisine total weight w and weighted value sum s."""
        y = self.vectors
        a = (y * w[:, None]).T @ y + self.reg * np.eye(self.k)
        return np.linalg.solve(a, y.T @ s)

    # ---- scoring ------------------------------------------------------------
    def cuisine_affinity(self, user: np.ndarray) -> dict[str, float]:
        """Predicted liking (stars above the person's average) for every cuisine."""
        return dict(zip(self.cuisines, (self.vectors @ user).tolist()))

    def restaurant_vector(self, cuisines: Iterable[str]) -> np.ndarray | None:
        idx = self._idx(cuisines)
        if not idx:
            return None
        return self.vectors[idx].mean(axis=0)

    def personal(self, user: np.ndarray, cuisines: Iterable[str]) -> float:
        v = self.restaurant_vector(cuisines)
        return 0.0 if v is None else float(user @ v)

    def raw_score(self, user: np.ndarray, cuisines: Iterable[str], rating: float | None,
                  n_ratings: int | None, mood_match: bool = False) -> float:
        """raw = personal + 0.6 (quality - 4.2) + 0.3 if it matches tonight's cravings."""
        return (self.personal(user, cuisines)
                + QUALITY_WEIGHT * (quality(rating, n_ratings) - QUALITY_PRIOR)
                + (MOOD_BOOST if mood_match else 0.0))

    def match_score(self, raw: float) -> float:
        """Fixed sigmoid from raw to 0..10, set in Phase 2 (good matches land 7 to 9)."""
        z = (raw - self.calib_center) / self.calib_scale
        return 10.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))

    def nearest(self, cuisine: str, n: int = 5) -> list[tuple[str, float]]:
        """Most similar cuisines by cosine similarity."""
        y = self.vectors / np.maximum(np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-12)
        i = self.index[cuisine]
        sims = y @ y[i]
        order = [j for j in np.argsort(-sims) if j != i][:n]
        return [(self.cuisines[j], float(sims[j])) for j in order]


def calibration_from_percentiles(p10: float, p90: float, lo: float = 7.0, hi: float = 9.0) -> tuple[float, float]:
    """Sigmoid (center, scale) that maps raw p10 -> lo and p90 -> hi on a 0..10 scale."""
    l_lo = math.log((lo / 10) / (1 - lo / 10))
    l_hi = math.log((hi / 10) / (1 - hi / 10))
    scale = (p90 - p10) / (l_hi - l_lo)
    center = p10 - l_lo * scale
    return center, scale
