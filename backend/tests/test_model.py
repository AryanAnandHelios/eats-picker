import numpy as np
import pytest

from app.categories import CUISINES
from app.model import (
    CHIP_LOVE,
    CHIP_SKIP,
    CuisineModel,
    Signal,
    _solve_side,
    calibration_from_percentiles,
    choice_values,
    choice_weights,
    quality,
    train_als,
    weighted_rmse,
)


def _synthetic(n_users=600, n_items=30, k=4, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.6, (n_users, k))
    y = rng.normal(0, 0.6, (n_items, k))
    truth = x @ y.T
    observed = rng.random((n_users, n_items)) < 0.5
    weights = np.where(observed, rng.integers(1, 6, (n_users, n_items)), 0).astype(float)
    values = np.where(observed, truth + rng.normal(0, 0.1, truth.shape), 0.0)
    return values, weights, truth, observed


def test_solve_side_matches_per_row_solve():
    rng = np.random.default_rng(0)
    w = rng.integers(0, 3, (5, 7)).astype(float)
    v = rng.normal(size=(5, 7))
    f = rng.normal(size=(7, 3))
    got = _solve_side(w, v, f, reg=0.5)
    for r in range(5):
        a = f.T @ np.diag(w[r]) @ f + 0.5 * np.eye(3)
        np.testing.assert_allclose(got[r], np.linalg.solve(a, f.T @ (w[r] * v[r])), rtol=1e-9)


def test_als_recovers_low_rank_and_predicts_unseen_cells():
    values, weights, truth, observed = _synthetic()
    users, items = train_als(values, weights, k=4, reg=0.5, iters=25)
    assert weighted_rmse(values, weights, users, items) < 0.15
    pred = users @ items.T
    hidden = ~observed
    corr = np.corrcoef(pred[hidden], truth[hidden])[0, 1]
    assert corr > 0.95


def _model(k=4, seed=3, reg=1.0):
    rng = np.random.default_rng(seed)
    return CuisineModel(vectors=rng.normal(0, 0.5, (len(CUISINES), k)), reg=reg)


def test_fold_in_closed_form():
    m = _model()
    sigs = [Signal(("Ramen",), CHIP_LOVE), Signal(("Burgers",), CHIP_SKIP),
            Signal(("Japanese", "Ramen"), 1.5, source="Ramen Dojo")]
    u = m.fold_in(sigs)
    w = np.zeros(len(CUISINES)); s = np.zeros(len(CUISINES))
    for c, val in [("Ramen", 1.0), ("Burgers", -1.5), ("Japanese", 1.5), ("Ramen", 1.5)]:
        i = CUISINES.index(c); w[i] += 1; s[i] += val
    y = m.vectors
    expected = np.linalg.solve(y.T @ np.diag(w) @ y + m.reg * np.eye(m.k), y.T @ s)
    np.testing.assert_allclose(u, expected)


def test_fold_in_no_signals_is_neutral_and_unknown_cuisines_ignored():
    m = _model()
    np.testing.assert_allclose(m.fold_in([]), 0.0)
    np.testing.assert_allclose(m.fold_in([Signal(("Not A Cuisine",), 1.0)]), 0.0)


def test_fold_in_moves_the_right_way():
    m = _model(reg=0.1)
    love = m.fold_in([Signal(("Thai",), CHIP_LOVE)])
    skip = m.fold_in([Signal(("Thai",), CHIP_SKIP)])
    assert m.cuisine_affinity(love)["Thai"] > 0
    assert m.cuisine_affinity(skip)["Thai"] < 0


def test_quality_shrinkage():
    assert quality(4.6, 100) == pytest.approx((100 * 4.6 + 50 * 4.2) / 150)
    assert quality(5.0, 2) == pytest.approx((2 * 5.0 + 50 * 4.2) / 52)  # few reviews: near 4.2
    assert quality(None, None) == 4.2
    assert quality(4.8, 0) == 4.2


def test_raw_score_formula():
    m = _model()
    u = m.fold_in([Signal(("Pho",), CHIP_LOVE)])
    personal = float(u @ m.vectors[[CUISINES.index("Pho"), CUISINES.index("Vietnamese")]].mean(axis=0))
    q = quality(4.5, 300)
    pop = m.popularity_weight * np.log1p(300)
    assert m.raw_score(u, ["Pho", "Vietnamese"], 4.5, 300) == pytest.approx(personal + 0.6 * (q - 4.2) + pop)
    assert m.raw_score(u, ["Pho", "Vietnamese"], 4.5, 300, mood_match=True) == pytest.approx(
        personal + 0.6 * (q - 4.2) + pop + 0.3)
    # A place with no known cuisine is scored on quality and popularity only.
    assert m.raw_score(u, ["restaurant"], 4.5, 300) == pytest.approx(0.6 * (q - 4.2) + pop)


def test_adventurous_scales_popularity():
    m = _model()
    usual, sometimes, weird = (m.popularity(1000, a) for a in ("usual", "sometimes", "weird"))
    assert usual > sometimes > weird > 0
    assert sometimes == pytest.approx(m.popularity_weight * np.log1p(1000))
    assert m.popularity(None) == 0.0 and m.popularity(0) == 0.0
    # A hidden gem can beat a famous place for an adventurous person, not for a creature of habit.
    u = np.zeros(m.k)
    gem = lambda a: m.raw_score(u, [], 4.8, 40, adventurous=a)
    famous = lambda a: m.raw_score(u, [], 4.3, 3000, adventurous=a)
    assert famous("usual") - gem("usual") > famous("weird") - gem("weird")


def test_choice_values_worked_example():
    # Sam: 50 tagged reviews, 6 at pho places, 0 at burger places. Pho is 1% of all
    # tagged reviews, Burgers 8%.
    rates = np.array([0.01, 0.08])
    v = choice_values(np.array([[6.0, 0.0]]), np.array([50.0]), rates)
    assert v[0, 0] == pytest.approx(np.log(7 / 1.5))   # +1.54: picks Pho far more than typical
    assert v[0, 1] == pytest.approx(np.log(1 / 5.0))   # -1.61: expected 4 burger visits, had none
    # Exactly typical behavior is neutral.
    assert choice_values(np.array([[4.0]]), np.array([50.0]), np.array([0.08]))[0, 0] == pytest.approx(0.0)
    np.testing.assert_allclose(choice_weights(np.array([0.0, 6.0])), [1.0, 1.0 + np.log(7)])


def test_calibration_maps_percentiles():
    center, scale = calibration_from_percentiles(0.2, 0.8)
    m = CuisineModel(vectors=np.zeros((len(CUISINES), 2)), reg=1.0, calib_center=center, calib_scale=scale)
    assert m.match_score(0.2) == pytest.approx(7.0)
    assert m.match_score(0.8) == pytest.approx(9.0)
    assert m.match_score(center) == pytest.approx(5.0)
    xs = np.linspace(-3, 3, 50)
    scores = [m.match_score(x) for x in xs]
    assert all(a < b or b == pytest.approx(10) for a, b in zip(scores, scores[1:]))
    assert 0 <= min(scores) and max(scores) <= 10
    assert m.match_score(1e9) == pytest.approx(10.0) and m.match_score(-1e9) == pytest.approx(0.0)


def test_nearest_excludes_self_and_finds_twin():
    m = _model()
    m.vectors[CUISINES.index("Ramen")] = m.vectors[CUISINES.index("Pho")] * 2  # same direction
    near = m.nearest("Pho", 5)
    assert near[0][0] == "Ramen" and near[0][1] == pytest.approx(1.0)
    assert "Pho" not in [c for c, _ in near]


def test_save_load_roundtrip(tmp_path):
    m = _model()
    m.calib_center, m.calib_scale, m.meta = 0.1, 0.3, {"k": 4}
    m.popularity_weight, m.rates = 0.7, np.linspace(0.001, 0.05, len(CUISINES))
    p = tmp_path / "v.npz"
    m.save(p)
    m2 = CuisineModel.load(p)
    np.testing.assert_allclose(m2.vectors, m.vectors, rtol=1e-6)
    assert (m2.reg, m2.calib_center, m2.calib_scale, m2.meta) == (1.0, 0.1, 0.3, {"k": 4})
    assert m2.popularity_weight == 0.7
    np.testing.assert_allclose(m2.rates, m.rates)
