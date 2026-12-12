"""Amounts on the same underlying ad in two alternative environments."""

import numpy as np
import pytest

from rent_scm.contract import Contract
from rent_scm.nominal import natural
from rent_scm.posted import budget_probability, remove_discount, replace_rate
from rent_scm.tests.test_contract import model


def inputs():
    f, cal, original = model()
    c = Contract(original.law, original.prob, original.gross_mu, original.scale, True)
    params = dict(base_offset=0.06, offsets=[-0.12, 0.23], rho=0.79, sorting=0.75)
    p = natural(f, cal, c, params, 180000, np.random.default_rng(31))
    return f, cal, c, p


def test_before_observation_budget_at_cents_and_price_atoms():
    f, cal, c, p = inputs()
    for budget in (0.50, 2500, 2788.99, 2789.0, 2872.0, 2873.0, 3180.17, 1.0e6):
        a, n = budget_probability(f, cal, c, budget)
        assert float(a[0]) == pytest.approx((p.opening <= budget).mean(), abs=0.004)
        assert float(n[0]) == pytest.approx((p.net <= budget).mean(), abs=0.004)
    with pytest.raises(ValueError):
        budget_probability(f, cal, c, 2800.004)


def test_annual_intervention_keeps_other_branches_and_same_rate():
    f, _, _, p = inputs()
    rng = np.random.default_rng(525)
    for rate, fraction in ((3.0, 1.0), (0.0, 0.0)):
        alt = replace_rate(f, p, rate, fraction, rng)
        for name in ("opening", "gross", "net", "term", "copied", "formula"):
            np.testing.assert_array_equal(getattr(alt, name), getattr(p, name))
    alt = replace_rate(f, p, 0.0, 0.4, rng)
    assert (alt.net < p.net).mean() == pytest.approx(0.21 * 0.4, abs=0.002)
    np.testing.assert_array_equal(alt.net[~p.formula], p.net[~p.formula])
    np.testing.assert_allclose(alt.opening - p.opening, alt.net - p.net)
    with pytest.raises(ValueError):
        replace_rate(f.assign(annual=False), p, 0.0, 1.0, rng)


def test_zero_and_full_offset_have_different_meanings():
    _, _, _, p = inputs()
    fixed = remove_discount(p, 0)
    compensate = remove_discount(p, 1)
    np.testing.assert_array_equal(fixed.net, p.gross)
    np.testing.assert_array_equal(fixed.opening, p.opening)
    np.testing.assert_allclose(compensate.net, p.net, atol=0.501, rtol=0)
    assert np.all(fixed.net >= p.net)
    np.testing.assert_array_equal(compensate.gross, compensate.net)
