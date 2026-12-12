"""Check the accounting kernel exhaustively at rounding boundaries and at critical dates."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from rent_scm.contract import Contract, centered
from rent_scm.distribution import P
from rent_scm.sticker import Law, grid_probability
from rent_scm.terms import (
    COLS,
    COUNT,
    FRACTION,
    LOG_COST,
    PAID,
    TERM,
    effective,
    gross_ceiling,
    histories,
    package,
)
from rent_scm.tests.test_sticker import sample


def test_each_contract_accounts_for_every_paid_cent():
    gross = np.arange(1, 50001, dtype=np.int64)
    k = np.arange(COUNT)
    # Exact rational arithmetic verifies near-dollar ties even for repeating decimals.
    cent = (200 * gross[:, None] * PAID + TERM) // (TERM * 2)
    np.testing.assert_array_equal(effective(gross[:, None], k), cent / 100.0)
    y = (cent + 50) // 100
    for j in k:
        upper = gross_ceiling(y[:, j])[:, j]
        assert np.all((gross <= upper) & (gross > gross_ceiling(y[:, j] - 1)[:, j]))
    assert effective(np.array([3000]), np.array([1]))[0] == 2750
    with pytest.raises(ValueError):
        effective(np.array([5.7]), np.array([2]))


def test_history_counts_release_and_exclude_exact_same_day():
    today = pd.Timestamp("2026-04-01")
    d = pd.DataFrame(
        dict(
            released=today - pd.to_timedelta([0, 179, 180, 730, 731, 5], unit="D"),
            bid=[1, 1, 1, 1, 1, 2],
            net=[2200, 2200, 2400, 2100, 2200, 2200],
            gross=2400.0,
        )
    )
    f = pd.DataFrame(dict(day=today, bid=[1, 2, 3]))
    y = histories(d, f)
    assert y.columns.tolist() == COLS
    np.testing.assert_array_equal(
        y.to_numpy().reshape(len(f), 2, COUNT).sum(axis=2), [[2, 3], [1, 1], [0, 0]]
    )
    assert y.loc[0, "contracts_180_0"] == y.loc[0, "contracts_180_1"] == 1
    np.testing.assert_array_equal(
        package(np.array([2400, 2200]), np.array([2400, 2400])), [0, 1]
    )


def model():
    f, cal, grid, rule = sample()
    law = Law.make(f, cal, grid, rule)
    prob = np.exp(-FRACTION)[None, :]
    prob /= prob.sum()
    shifts = centered(prob) @ np.array([0.03, -0.8])
    np.testing.assert_allclose((shifts * prob).sum(), 0, atol=1e-14)
    m = np.log(2950) + LOG_COST + shifts
    return f, cal, Contract(law, prob, m, np.array([0.09]))


def test_integrated_probability_matches_enumerated_gross_prices():
    f, cal, c = model()
    y = np.arange(1, 12001)
    nu = np.zeros(len(y) + 1)
    for i, p in enumerate(c.prob[0]):
        l = grid_probability(
            norm.ppf(P), np.full(len(y), c.gross_mu[0, i]), np.full(len(y), 0.09), y
        )
        mass = p * (l @ c.law.weights[0])
        ix = np.floor(effective(y, i) + 0.5).astype(int)
        np.add.at(nu, ix, mass)
    np.add.at(nu, c.law.points[0].astype(int), c.law.atom[0])
    assert nu.sum() == pytest.approx(1.0, abs=1e-10)
    observed = np.array(
        [2292, 2500, 2790, 2872, 2789, 2787, 3096, 3110, 3289, 3750, 4055]
    )
    for t in observed:
        assert c.net_likelihood(f.assign(net=t), cal)[0] == pytest.approx(
            nu[t], abs=1e-12
        )
    levels = (0.02, 0.1, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 0.97)
    truth = np.searchsorted(np.cumsum(nu), levels)
    np.testing.assert_array_equal(c.net_quantiles(f, cal, levels)[0], truth)


def test_no_discount_matches_predecessor():
    f, cal, c = model()
    prob = np.zeros((1, COUNT))
    prob[0, 0] = 1.0
    result = Contract(c.law, prob, np.log(2950) + LOG_COST[None, :], np.array([0.09]))
    np.testing.assert_array_equal(
        result.net_quantiles(f, cal), c.law.quantiles(f, cal, "net")
    )


def test_spline_variance_asymmetric_exponential_tails():
    from scipy.integrate import quad

    from rent_scm.contract import variance
    from rent_scm.distribution import quantile

    q = norm.ppf(P) + 0.08 * norm.ppf(P) ** 2
    expectation = quad(lambda x: quantile(q, x), 0, 1, points=P, limit=200)[0]
    shoulder = quad(
        lambda x: float((quantile(q, x) - expectation) ** 2), 0, 1, points=P, limit=200
    )[0]
    assert variance(q) == pytest.approx(shoulder, abs=1e-8)


def test_copy_allows_new_price_package_while_rule_stays_exact():
    from rent_scm.nominal import simulate
    from rent_scm.sorting import posterior

    f, cal, original = model()
    c = Contract(original.law, original.prob, original.gross_mu, original.scale, True)
    q, m = c.net_atoms()
    np.testing.assert_allclose(m.sum(axis=1) + c.law.weights.sum(axis=1), 1.0)
    assert (q[0, 3:] < q[0, 3]).sum() == COUNT - 1
    before = posterior(f.assign(rent=2789.0), cal, original)
    after = posterior(f.assign(rent=2789.0), cal, c)
    assert after[0][0] > before[0][0]
    params = dict(offsets=[0.0, 0.2], rho=0.95, sorting=0.8, base_offset=0.0)
    a, g, n, k = simulate(f, cal, c, params, 180000, np.random.default_rng(2213))
    assert (k > 0).mean() == pytest.approx(c.discount[0], abs=0.004)
    assert ((g == 2789.0) & (a == g) & (k > 0)).mean() > 0.065
    for y in [2789, 2557, 2873]:
        expected = c.net_likelihood(f.assign(net=y), cal)[0]
        assert (np.floor(n + 0.5) == y).mean() == pytest.approx(expected, abs=0.003)
