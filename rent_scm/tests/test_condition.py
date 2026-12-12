"""Posterior and rejection conditioning agree, including exact-dollar rule branches."""

import numpy as np
import pytest

from rent_scm.condition import Evidence
from rent_scm.contract import Contract
from rent_scm.nominal import simulate
from rent_scm.sorting import posterior
from rent_scm.sticker import likelihood
from rent_scm.tests.test_contract import model


@pytest.mark.parametrize("value", [2789, 2873, 3000])
def test_conditional_draws_recover_observed_price_and_probabilities(value):
    f, cal, old = model()
    f["rent"] = float(value)
    c = Contract(old.law, old.prob, old.gross_mu, old.scale, True)
    params = dict(sorting=0.72, base_offset=0.05, offsets=[0.0, 0.35], rho=0.96)
    e = Evidence.build(f, cal, c, params, f.rent.to_numpy())
    p = c.law.pmf(f.rent.to_numpy(), likelihood(f, cal, "rent"))
    np.testing.assert_allclose(p, e.price_likelihood, rtol=1.0e-12)
    before, upper = posterior(f, cal, c)
    expected = before + 0.72 * (upper - before)
    draws = e.draw(c, params, 125000, np.random.default_rng(2603))
    assert (draws.term > 0).mean() == pytest.approx(expected[0], abs=0.006)
    assert draws.copied.mean() == pytest.approx(e.branch()[0][0], abs=0.005)
    assert draws.formula.mean() == pytest.approx(e.branch()[1][0], abs=0.005)
    np.testing.assert_array_equal(draws.opening, value)
    assert np.all(draws.net <= draws.gross)
    a, g, n, _ = simulate(f, cal, c, params, 330000, np.random.default_rng(6771))
    hit = a == value
    assert hit.sum() > 800
    assert (g[hit] == value).mean() == pytest.approx(
        (draws.gross == value).mean(), abs=0.02
    )
    assert np.log(n[hit]).mean() == pytest.approx(np.log(draws.net).mean(), abs=0.004)
