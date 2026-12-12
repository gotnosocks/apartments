"""Check the distribution, the shared pricing shocks and the meaning of interventions."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from rent_scm.distribution import P, logpdf, quantile
from rent_scm.joint import Revision
from rent_scm.state import Signal, filter_panel
from rent_scm.structural import Response, intervene, simulate


def example():
    frame = pd.DataFrame(
        dict(
            listing_id=[7],
            boro=["queens"],
            gap=[np.nan],
            rent_mu=[np.log(3000)],
            net_mu=[np.log(2950)],
            rent_scale=[0.1],
            net_scale=[0.09],
            p_change=[0.4],
            rent=[3100.0],
            net=[2875.0],
        )
    )
    calibration = {
        k: {"queens_new": {"q": norm.ppf(P).tolist()}} for k in ("net", "rent")
    }
    return frame, calibration, dict(rho=0.6, offset=0.0)


def test_matched_tails_integrate_and_invert():
    q = norm.ppf(P)

    def pdf(z):
        return np.exp(logpdf(q, np.array([z]))[0])

    total = quad(pdf, -20.0, 20.0, points=list(q))[0]
    assert total == pytest.approx(1.0, abs=1e-8)
    for p in [0.001, 0.3, 0.5, 0.975, 0.999]:
        cut = float(quantile(q, p))
        assert quad(pdf, -20.0, cut, points=list(q[q < cut]))[0] == pytest.approx(
            p, abs=1e-8
        )


def test_joint_reproduces_marginals_and_atom():
    row, cal, params = example()
    law = Revision.from_row(row, cal, params)
    first, net = law.sample(np.random.default_rng(10), 200000)
    assert np.mean(first == net) == pytest.approx(0.60, abs=0.004)
    for draw, level, scale in [(first, 3000, 0.1), (net, 2950, 0.09)]:
        standardized = (draw - np.log(level)) / scale
        np.testing.assert_allclose(
            np.quantile(standardized, [0.1, 0.5, 0.9]),
            norm.ppf([0.1, 0.5, 0.9]),
            atol=0.014,
        )


def test_cannot_assign_larger_atom_than_density_overlap():
    frame, cal, params = example()
    frame["net_mu"] = np.log(1000)
    law = Revision.from_row(frame, cal, params)
    assert law.shared.sum() < 0.01
    assert np.all(law.shared <= law.net + 1e-9)
    assert np.all(law.shared <= law.opening + 1e-9)


def test_abduction_identity_and_residual_price_elasticity():
    row, cal, params = example()
    result = simulate(row, cal, params, observed=True)
    assert result["natural"] == result["scenario"]
    assert result["natural"]["net"] == [2875.0] * 3
    with pytest.raises(ValueError, match="elasticity"):
        simulate(row, cal, params, set_opening=3300)
    for elasticity in (0.0, 1.0):
        result = simulate(
            row, cal, params, observed=True, set_opening=3410, pass_through=elasticity
        )
        assert result["scenario"]["net"][1] == pytest.approx(2875 * 1.1**elasticity)


def test_common_shocks_preserve_log_effect_and_cancel_at_tipping_point():
    x, y = np.log([3000.0, 3900.0]), np.log([2750.0, 4100.0])
    response = Response("test", 0.04, 0.03, (0.01, 0.05), 1.0, 0.03)
    a, b = intervene(x, y, response)
    np.testing.assert_allclose(a - x, 0.01)
    np.testing.assert_array_equal(y, b)


def test_state_simultaneity_and_late_updates():
    when = np.array([1, 1, 2, 3, 4, 5, 5, 6])
    event = np.array([1, 1, 4, 100, 5, 7, 5, 6])

    def make(obs):
        return filter_panel(
            {"u": Signal(np.ones(len(when)), 0.2, 10)}, when, event, obs, 0.1, "a_"
        )

    x = make(np.full(len(when), 0.2))
    # Prior precision 25 and two simultaneous measurements of precision 100 each.
    assert x["a_sum"][2] == pytest.approx((40 / 225) * np.exp(-0.1))
    y = make(np.array([0.2, 0.2, -0.2, 0.9, 0.9, 0.9, 0.9, 0.9]))
    np.testing.assert_allclose(x["a_sum"][:5], y["a_sum"][:5])
    assert x["a_sum"][5] != y["a_sum"][5]
    assert x["a_sum"][5] == x["a_sum"][6]
