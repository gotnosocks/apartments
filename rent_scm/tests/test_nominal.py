"""A revised price and a concession are different causes of a net adjustment."""

import numpy as np
import pytest

from rent_scm.nominal import Coupling, simulate
from rent_scm.tests.test_contract import model


def test_gross_rank_has_uniform_margin_over_overlap_and_residual_part():
    f, cal, c = model()
    link = Coupling.build(f, cal, c, np.array([0]), np.array([1]), 0.0)
    rng = np.random.default_rng(181)
    size = 150000
    idx = np.zeros(size, dtype=int)
    ranks = rng.random(size)
    for b, rho in ((-1.0, 0.92), (1.0, 0.99), (0.2, 0.0)):
        par = dict(offsets=[b, b], rho=rho)
        out = link.gross_rank(idx, ranks, rng.random(size), rng.normal(size=size), par)
        assert ((out >= 0) & (out <= 1)).all()
        cuts = np.linspace(0.01, 0.99, 99)
        np.testing.assert_allclose(np.quantile(out, cuts), cuts, rtol=0, atol=0.004)
    with pytest.raises(ValueError):
        link.amount(dict(rho=1.1, offsets=[0.0, 0.0]))


def test_simulated_discrete_marginals_retain_formula_prices_and_discounts():
    f, cal, c = model()
    p = dict(offsets=[0.0, 0.0], rho=0.9, base_offset=0.0)
    a, g, n, k = simulate(f, cal, c, p, 175000, np.random.default_rng(5432))
    assert np.all((g >= n) & (n > 0))
    np.testing.assert_array_equal(g > n, k > 0)
    assert (g > n).mean() == pytest.approx(c.discount[0], abs=0.004)
    for v, q in ((a, c.law.quantiles(f, cal, "rent")), (n, c.net_quantiles(f, cal))):
        probs = np.array([0.1, 0.5, 0.9])
        assert ((v.T < q).mean(axis=0) < probs + 0.004).all()
        assert ((v.T <= q).mean(axis=0) > probs - 0.004).all()
    for y in (2789, 2872, 2873, 2500, 2750, 3000):
        expected = c.net_likelihood(f.assign(net=y), cal)[0]
        assert (np.floor(n + 0.5) == y).mean() == pytest.approx(expected, abs=0.0025)


def test_conditional_transport_preserves_population_ranks_and_bayes_rule():
    from rent_scm.sorting import boundaries, posterior
    from rent_scm.terms import COUNT

    f, cal, c = model()
    y = np.array([2873.0] * COUNT)
    k = np.arange(COUNT)
    v = np.zeros(COUNT, dtype=int)
    f["rent"] = 2873.0
    base, sorted_p = posterior(f, cal, c)
    for t in (0.0, 0.3, 1.0):
        link = Coupling.build(f, cal, c, v, k, 0.0, t)
        grid = np.tile(np.linspace(0.00001, 0.99999, 200), (COUNT, 1))
        rank = link.a.rank
        if t:
            np.testing.assert_allclose(
                c.prob @ rank.forward(grid), grid[:1], rtol=0, atol=5.0e-14
            )
            np.testing.assert_allclose(
                rank.inverse(rank.forward(grid)), grid, rtol=0, atol=1.0e-10
            )
        _, p = boundaries(link.a.knots[0], link.a.location, link.a.scale, y, rank)
        joint = c.prob[0] * (p @ c.law.weights[0])
        atom = (c.law.atom * (c.law.points == y[0])).sum()
        assert joint[1:].sum() / (atom + joint.sum()) == pytest.approx(
            (1 - t) * base[0] + t * sorted_p[0]
        )


def test_tilted_draws_hit_the_same_opening_and_net_margins():
    f, cal, c = model()
    params = dict(offsets=[0.0, 0.3], rho=0.94, base_offset=0.0, sorting=0.99)
    a, _, n, k = simulate(f, cal, c, params, 160000, np.random.default_rng(59))
    for sample, q in (
        (a, c.law.quantiles(f, cal, "rent")),
        (n, c.net_quantiles(f, cal)),
    ):
        assert ((sample.T < q).mean(axis=0) < np.array([0.1, 0.5, 0.9]) + 0.004).all()
        assert ((sample.T <= q).mean(axis=0) > np.array([0.1, 0.5, 0.9]) - 0.004).all()
    assert (k > 0).mean() == pytest.approx(c.discount[0], abs=0.004)
