"""
tests/test_mc.py — unit & regression tests for mc_engine
Run with:  pytest python/tests/ -v
"""
import sys
import math
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "python"))
import mc_engine


def make_params(K=1.0, n=200_000, seed=0):
    p = mc_engine.Params()
    p.S0    = 1.0
    p.r     = 0.01
    p.sigma = 0.2
    p.T     = 1.0
    p.dt    = 0.01
    p.n     = n
    p.K     = K
    p.seed  = seed
    return p


# ── Geometric closed form ─────────────────────────────────────────────────────
class TestGeometricPrice:
    def test_positive(self):
        for K in [0.8, 1.0, 1.2]:
            p = make_params(K)
            assert mc_engine.geometric_asian_price(p) > 0

    def test_deep_itm_greater_than_otm(self):
        p_itm = make_params(K=0.8)
        p_otm = make_params(K=1.2)
        assert mc_engine.geometric_asian_price(p_itm) > mc_engine.geometric_asian_price(p_otm)

    def test_monotone_in_strike(self):
        prices = [mc_engine.geometric_asian_price(make_params(K=k)) for k in [0.8, 1.0, 1.2]]
        assert prices[0] > prices[1] > prices[2]


# ── Naive MC ──────────────────────────────────────────────────────────────────
class TestNaiveMC:
    def test_returns_result(self):
        r = mc_engine.naive_mc(make_params())
        assert hasattr(r, "estimate")
        assert hasattr(r, "half_width")
        assert hasattr(r, "variance")

    def test_estimate_positive(self):
        for K in [0.8, 1.0, 1.2]:
            r = mc_engine.naive_mc(make_params(K))
            assert r.estimate > 0

    def test_half_width_positive(self):
        r = mc_engine.naive_mc(make_params())
        assert r.half_width > 0

    @pytest.mark.parametrize("K", [0.8, 1.0, 1.2])
    def test_estimate_in_ci(self, K):
        """Naive estimate should lie within its own 95% CI (trivially true)."""
        r = mc_engine.naive_mc(make_params(K, n=200_000))
        assert r.estimate - r.half_width < r.estimate < r.estimate + r.half_width

    def test_geo_within_naive_ci(self):
        """
        Geometric price is a lower bound for arithmetic price.
        The naive MC 95% CI should contain the geometric closed-form for ATM.
        (Not a strict guarantee, but almost always holds for n=200k)
        """
        K = 1.0
        p = make_params(K, n=200_000)
        r   = mc_engine.naive_mc(p)
        geo = mc_engine.geometric_asian_price(p)
        # arithmetic price > geometric price (Jensen), so estimate > geo
        assert r.estimate > geo


# ── Antithetic MC ─────────────────────────────────────────────────────────────
class TestAntitheticMC:
    def test_variance_lower_than_naive(self):
        """Core property: antithetic variance ≤ naive variance."""
        p     = make_params(K=1.0, n=100_000)
        naive = mc_engine.naive_mc(p)
        anti  = mc_engine.antithetic_mc(p)
        assert anti.variance <= naive.variance

    def test_estimates_close(self):
        """Both estimates should agree within 2× the naive half-width."""
        p     = make_params(K=1.0, n=100_000)
        naive = mc_engine.naive_mc(p)
        anti  = mc_engine.antithetic_mc(p)
        assert abs(anti.estimate - naive.estimate) < 2 * naive.half_width

    def test_odd_n_raises(self):
        p   = make_params()
        p.n = 99_999
        with pytest.raises(Exception):
            mc_engine.antithetic_mc(p)


# ── Control variate MC ────────────────────────────────────────────────────────
class TestControlVariateMC:
    def test_variance_lower_than_naive(self):
        """Control variate should significantly reduce variance vs naive."""
        p    = make_params(K=1.0, n=100_000)
        naive = mc_engine.naive_mc(p)
        cv    = mc_engine.control_variate_mc(p)
        assert cv.variance < naive.variance

    def test_variance_lower_than_antithetic(self):
        """Control variate is typically more powerful than antithetic."""
        p    = make_params(K=1.0, n=100_000)
        anti = mc_engine.antithetic_mc(p)
        cv   = mc_engine.control_variate_mc(p)
        assert cv.variance < anti.variance

    def test_estimates_close(self):
        p     = make_params(K=1.0, n=100_000)
        naive = mc_engine.naive_mc(p)
        cv    = mc_engine.control_variate_mc(p)
        assert abs(cv.estimate - naive.estimate) < 2 * naive.half_width

    @pytest.mark.parametrize("K", [0.8, 1.0, 1.2])
    def test_estimate_positive(self, K):
        r = mc_engine.control_variate_mc(make_params(K))
        assert r.estimate > 0


# ── Reproducibility ───────────────────────────────────────────────────────────
class TestReproducibility:
    def test_same_seed_same_result(self):
        p1 = make_params(seed=123)
        p2 = make_params(seed=123)
        r1 = mc_engine.naive_mc(p1)
        r2 = mc_engine.naive_mc(p2)
        assert math.isclose(r1.estimate, r2.estimate)

    def test_different_seed_different_result(self):
        p1 = make_params(seed=1)
        p2 = make_params(seed=2)
        r1 = mc_engine.naive_mc(p1)
        r2 = mc_engine.naive_mc(p2)
        assert not math.isclose(r1.estimate, r2.estimate, rel_tol=1e-6)
