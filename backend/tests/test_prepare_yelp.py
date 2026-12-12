import numpy as np
import pytest
from scipy import sparse

from scripts.prepare_yelp import _REVIEW_RX, assign_metro, build_user_cuisine, is_kept


def test_assign_metro():
    assert assign_metro(39.95, -75.16) == "Philadelphia"
    assert assign_metro(39.93, -75.03) == "Philadelphia"   # Cherry Hill, NJ
    assert assign_metro(38.52, -89.98) == "St. Louis"      # Belleville, IL
    assert assign_metro(40.42, -86.91) == "Indianapolis"   # West Lafayette, ~100 km
    assert assign_metro(21.30, -157.85) is None             # Honolulu: no metro
    assert assign_metro(None, None) is None


def test_is_kept():
    assert is_kept(["Restaurants", "Thai"])
    assert is_kept(["Food", "Bakeries"])
    assert not is_kept(["Hair Salons"])


def test_review_regex_reads_ids_and_stars():
    line = (b'{"review_id":"r1","user_id":"u_1-x","business_id":"b-2_y","stars":4.0,'
            b'"useful":0,"text":"Great \\"pho\\""}\n')
    m = _REVIEW_RX.match(line)
    assert m.group(1) == b"u_1-x" and m.group(2) == b"b-2_y" and float(m.group(3)) == 4.0


def _biz_cuisine():
    # 4 businesses x 3 cuisines.
    # b0: cuisine 0; b1: cuisines 0 and 1; b2: cuisine 2; b3: no cuisine.
    dense = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=float)
    return sparse.csr_matrix(dense)


def test_build_user_cuisine_math():
    # User 0: stars 5 (b0), 3 (b1), 1 (b2), plus a review of b3 that must be ignored.
    #   Average over cuisine-tagged reviews = 3.
    #   cuisine 0: b0 (+2) and b1 (0) -> mean +1, weight 2
    #   cuisine 1: b1 (0)             -> mean  0, weight 1  (an exact zero must be kept)
    #   cuisine 2: b2 (-2)            -> mean -2, weight 1
    # User 1: only 2 tagged reviews -> dropped with min_reviews=3.
    users = np.array([0, 0, 0, 0, 1, 1])
    biz = np.array([0, 1, 2, 3, 0, 2])
    stars = np.array([5, 3, 1, 5, 4, 2], dtype=np.int8)
    user_ids, values, weights = build_user_cuisine(users, biz, stars, _biz_cuisine(), min_reviews=3)

    assert list(user_ids) == [0]
    np.testing.assert_allclose(weights.toarray(), [[2, 1, 1]])
    np.testing.assert_allclose(values.toarray(), [[1.0, 0.0, -2.0]])
    # Same sparsity pattern, explicit zero included.
    assert values.nnz == weights.nnz == 3


def test_build_user_cuisine_repeat_reviews_count_twice():
    # Two reviews of the same business both count (weight 2).
    users = np.array([0, 0, 0])
    biz = np.array([0, 0, 2])
    stars = np.array([5, 4, 3], dtype=np.int8)  # avg 4
    user_ids, values, weights = build_user_cuisine(users, biz, stars, _biz_cuisine(), min_reviews=3)
    assert weights[0, 0] == 2
    assert values[0, 0] == pytest.approx(0.5)   # (+1 + 0) / 2
    assert values[0, 2] == pytest.approx(-1.0)
    assert weights[0, 1] == 0                    # never reviewed cuisine 1: empty cell
