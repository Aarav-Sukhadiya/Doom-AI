"""The cheap stand-ins for np.nan_to_num and np.isin on the decision path give exactly NumPy's results."""

import numpy as np
import pytest

from doomobs import ENEMY_TYPE_IDS, is_enemy
from landmarks import finite

RNG = np.random.default_rng(0)
CASES = [RNG.normal(size=17), np.array([np.nan, np.inf, -np.inf, 0.0, -1.5]), np.full((4, 3), np.nan), np.zeros(0), np.array([-0.0, 1e300])]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fill", [{"nan": 0.0, "posinf": 0.0, "neginf": 0.0}, {"nan": 1.0, "posinf": 1.0, "neginf": 1.0}, {"nan": 1.0, "posinf": None, "neginf": None}])
def test_finite_is_nan_to_num(dtype, fill):
    for case in CASES:
        with np.errstate(over="ignore"):
            a = case.astype(dtype)
        before = a.copy()
        out, want = finite(a, **fill), np.nan_to_num(a, **fill)
        assert out.dtype == want.dtype and np.array_equal(out, want) and np.array_equal(np.signbit(out), np.signbit(want))
        assert out is not a and np.array_equal(a, before, equal_nan=True)


def test_is_enemy_is_isin():
    types = np.arange(-2, 15)
    assert np.array_equal(is_enemy(types), np.isin(types, ENEMY_TYPE_IDS))
    assert is_enemy(np.zeros(0, np.int64)).shape == (0,)
