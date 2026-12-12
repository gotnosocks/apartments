"""Test exact-dollar probabilities, history guards, and the shared rounding equation."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from rent_scm.distribution import P, quantile
from rent_scm.grid_fit import panels, pooling
from rent_scm.prior import eligible
from rent_scm.sticker import (
    FIRST,
    STYLES,
    Law,
    copy_key,
    grid_probability,
    round_price,
    style_key,
)
from rent_scm.tests.test_joint import example


def test_rounding_includes_all_low_price_mass():
    y = np.arange(1, 12001)
    q = norm.ppf(P)
    m = np.full(len(y), np.log(222.0))
    s = np.full(len(y), 0.35)
    probs = grid_probability(q, m, s, y)
    np.testing.assert_allclose(probs.sum(axis=0), 1.0, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(np.argmax(probs > 0, axis=0) + 1, FIRST)
    np.testing.assert_array_equal(
        round_price(np.zeros(len(FIRST)), np.arange(len(FIRST))), FIRST
    )
    u = np.linspace(0.000001, 0.999999, 500000)
    values = np.exp(m[0] + s[0] * quantile(q, u))
    for i in range(len(STYLES)):
        actual = np.bincount(
            round_price(values, np.array(i)).astype(int), minlength=len(y) + 1
        )[1:]
        np.testing.assert_allclose(actual / len(u), probs[:, i], rtol=0, atol=3e-6)


def sample():
    row, cal, _ = example()
    f = row.assign(
        prev_gross=2789.0,
        prior_gap=366,
        day=pd.Timestamp("2026-09-01"),
        bid=2,
        marked=True,
        annual=True,
    )
    w = np.arange(1.0, len(STYLES) + 1)
    model = {
        "grid": "global",
        "styles": STYLES,
        "global": w / w.sum(),
        "copy": {copy_key(f, cal)[0]: 0.11},
        "rule": True,
    }
    rule = {"level": "constant", "shares": {"constant": {"all": 0.21}}}
    return f, cal, model, rule


def test_quantiles_are_exact_inverse_of_positive_dollar_law():
    f, cal, model, rule = sample()
    for bp in (None, 0, 400):
        law = Law.make(f, cal, model, rule, bp, 0.6)
        y = np.arange(1, 15001)
        L = grid_probability(
            norm.ppf(P), np.full(len(y), np.log(2950.0)), np.full(len(y), 0.09), y
        )
        pmf = L @ law.weights[0] + ((y[:, None] == law.points[0]) * law.atom[0]).sum(
            axis=1
        )
        assert pmf.sum() == pytest.approx(1, abs=1e-12)
        ps = (0.01, 0.1, 0.15, 0.25, 0.33, 0.4, 0.5, 0.75, 0.8, 0.9, 0.95, 0.9999)
        truth = y[np.searchsorted(pmf.cumsum(), ps)]
        np.testing.assert_array_equal(law.quantiles(f, cal, "net", ps)[0], truth)
        np.testing.assert_allclose(law.pmf(np.array([2789.0]), L[[2788], :]), pmf[2788])


def test_style_and_rule_ignore_both_targets_and_unreleased_history():
    f, cal, model, rule = sample()
    different = f.assign(rent=2500, net=2600)
    np.testing.assert_array_equal(style_key(f), style_key(different))
    np.testing.assert_array_equal(copy_key(f, cal), copy_key(different, cal))
    base = Law.make(f, cal, model, rule)
    changed = Law.make(different, cal, model, rule)
    np.testing.assert_array_equal(base.atom, changed.atom)
    np.testing.assert_array_equal(base.weights, changed.weights)
    x = f.assign(sqft=np.nan, uid=14, beds=1, baths=1)
    previous = pd.DataFrame(
        dict(
            uid=[14],
            prior_day=pd.Timestamp("2025-09-01"),
            prior_end=pd.Timestamp("2026-08-25"),
            prior_bid=2,
            prior_beds=1,
            prior_baths=1,
            prior_sqft=820.0,
            prev_gross=2789.0,
            prior_marked=True,
        )
    )
    assert eligible(x, previous).prev_gross.isna().all()
    earlier = previous.assign(prior_end=pd.Timestamp("2026-08-24"))
    for key, val in (
        ("bid", 7),
        ("beds", 2),
        ("baths", 2),
        ("sqft", 500.0),
        ("uid", 16),
    ):
        assert eligible(x.assign(**{key: val}), earlier).prev_gross.isna().all()
    assert eligible(x, earlier).annual.all()
    d = f.assign(end_day=pd.Timestamp("2026-09-10"))
    assert panels(d, "2026-09-17")["net"].empty
    assert len(panels(d, "2026-09-18")["net"]) == 1


def test_optimizer_bound_and_analytic_copy_probability():
    matrix = np.array([[0.1, 1], [0.1, 1], [0.1, 0], [0.1, 0], [0.1, 0]])
    fitted, decision = pooling(matrix, np.array([0.1, 0.1]))
    assert decision["gap"] < 2e-8
    assert sum(fitted) == pytest.approx(1.0)

    def obj(w):
        return np.log(matrix @ np.array([1 - w, w])).sum() + 0.1 * np.log(w * (1 - w))

    k = np.linspace(0.001, 0.999, 10001)
    assert obj(fitted[1]) >= max(obj(w) for w in k) - 1e-8
