"""Exact discrete pricing inside a continuous two-endpoint distribution."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from rent_scm.distribution import P, apply, logpdf, quantile
from rent_scm.formula import (
    Spikes,
    bin_probability,
    cdf,
    coupled,
    fit,
    rounding,
    schedule,
    shares,
)
from rent_scm.tests.test_joint import example


def test_discrete_rounding_uses_previous_and_present_measurement_error():
    base = np.array([2211.0, 2399.0, 2600.0, 2000.0])
    rates = np.array([300.0, 275.0, 325.0, 0.0])
    amounts, mass = rounding(base, rates)
    uniform = (np.arange(100000) + 0.5) / 100000 - 0.5
    for i in range(len(base)):
        y = np.floor((base[i] + uniform) * (1.0 + rates[i] / 10000) + 0.5)
        np.testing.assert_allclose(
            mass[i], [(y == k).mean() for k in amounts[i]], atol=1.1e-5
        )
    assert mass[-1, 1] == 1.0


def test_integer_dollar_likelihood_includes_matched_exponential_tails():
    q = norm.ppf(P) + 0.1 * np.square(norm.ppf(P))
    u = np.linspace(0.00001, 0.99999, 400)
    np.testing.assert_allclose(cdf(q, quantile(q, u)), u, atol=1e-12)
    for x in (-4.0, -0.2, 1.0, 4.0, 18.0):
        a = np.array([x])
        measured = bin_probability(q, a, a + 0.002)[0]
        expected = quad(
            lambda t: np.exp(logpdf(q, np.array([t])))[0], x, x + 0.002, epsabs=1.0e-23
        )[0]
        assert measured == pytest.approx(expected, rel=1e-9, abs=1e-25)


def test_absent_rule_reproduces_continuous_forecast_and_full_rule_creates_jump():
    row, cal, _ = example()
    f = row.assign(prev_gross=3100.0)
    w = Spikes.make(f, np.zeros(1), np.zeros(1))
    base = apply(f, "net", cal["net"])
    result = w.values(f, cal["net"], "net", f.net.to_numpy())
    for k in ("lo80", "mid", "hi80"):
        np.testing.assert_allclose(result[k], base[k])
    w = Spikes.make(f, np.ones(1), np.zeros(1))
    result = w.values(f, cal["net"], "net", f.rent.to_numpy())
    assert result.mid.iloc[0] == 3100.0
    assert result.log_dollar_mass.iloc[0] == 0.0
    w = Spikes.make(f, np.array([0.6]), np.zeros(1))
    assert w.values(f, cal["net"], "net").mid.iloc[0] == 3100.0


def test_rule_respects_date_boundary_and_integrates_under_shared_ranks():
    f, cal, joint = example()
    f = f.assign(prev_gross=2400.0, day=pd.Timestamp("2026-10-01"))
    assert schedule(f)[0] == 0
    assert schedule(f.assign(day=pd.Timestamp("2026-09-30")))[0] == 300
    s = coupled(f, cal, joint, 0.25, 300, 0.5, 60000)
    assert s["difference"].mean() == pytest.approx(9.0, abs=0.35)
    np.testing.assert_allclose(s["difference"], s["alternative_opening"] - s["opening"])
    np.testing.assert_array_equal(
        coupled(f, cal, joint, 0.25, 300, 0.0, 300)["difference"], 0
    )
    np.testing.assert_array_equal(
        coupled(f, cal, joint, 0.25, 0, 1.0, 300)["difference"], 0
    )


def test_history_prior_pooling_and_release_cutoff():
    d = pd.DataFrame(
        dict(
            listing_id=range(4),
            bid=[2, 2, 3, 4],
            rent=[2060.0, 2060.0, 2070.0, 2070.0],
            net=[2060.0, 2060.0, 2070.0, 2070.0],
            prev_gross=2000.0,
            marked=True,
            day=pd.Timestamp("2023-12-20"),
            end_day=pd.Timestamp("2024-02-01"),
        )
    )
    spec = fit(d)
    assert spec["constant"]["all"] == 0.5
    assert shares(d, spec, "building")[0] > 0.5
    np.testing.assert_allclose(shares(d.assign(bid=1234), spec, "building"), 0.5)
    with pytest.raises(ValueError):
        fit(d.assign(end_day=pd.Timestamp("2025-09-24")))
