"""Test admission, early movement and full paired interventions including missing paths."""

import numpy as np
import pytest
from scipy.special import expit

from rent_scm.entry import Entry, design
from rent_scm.lifecycle import Lifecycle, inputs, shocks, verify_reconstruction
from rent_scm.tests.test_endpoint import DemoObservation
from rent_scm.tests.test_trajectory import SmallKernel, cohort


class ExampleEntry(Entry):
    def __init__(self):
        self.spec = DemoObservation().spec

    def prob(self, step, h):
        if step == "active":
            p = expit(0.5 - 10 * h.signal.to_numpy(dtype=float))
            return np.column_stack([1 - p, p])
        if step == "discount":
            p = 0.3 * (1 - h.entered.to_numpy())
            return np.column_stack([1 - p, p])
        return DemoObservation.prob(self, step, h)


def fake():
    return Lifecycle(ExampleEntry(), SmallKernel(), DemoObservation())


def sample():
    f = cohort()
    f["rent"] = [2900.0, 3000.0, 3200.0]
    f["gross"] = [3300.0, 2500.0, 2600.0]
    f["net"] = [2900.0, 2300.0, 2500.0]
    f.loc[1, ["p0", "p7", "p14", "p21", "p28"]] = np.nan
    return f


def test_admission_and_early_change_precede_weekly_shocks():
    f = sample()
    base = inputs(f, 600)
    opening = f.rent.to_numpy().repeat(600)
    x = design(base, opening)
    assert not set(x) & {"p0", "net", "gross", "rent", "exit7", "entered", "p28"}
    u = shocks(len(base), np.random.default_rng(14))
    m = fake()
    a = m.run(base, opening, u)
    b = m.run(base, opening, u, 0.05, 0.0)
    assert 0.3 < a["entered"].mean() < 0.9
    assert np.isnan(a["stopped"][~a["entered"]]).all()
    assert not a["entered_and_exited"][~a["entered"]].any()
    for k in ("entered", "entered_and_exited", "discount", "discounted"):
        np.testing.assert_array_equal(a[k], b[k])
    for k in ("opening", "first", "stopped", "gross", "net"):
        np.testing.assert_allclose(b[k], a[k] * 1.05)
    c = m.run(base, opening, u, 0.05, 1.0)
    assert np.any(a["entered"] != c["entered"])
    with pytest.raises(ValueError):
        m.run(base, opening, u, 0.3, 1.0)


def test_inverse_when_some_early_exits_or_clipping_occur():
    f = sample()
    result = verify_reconstruction(f, fake())
    assert (
        result["direct"] == 1
        and result["entered"] == 2
        and result["max_dollar_error"] < 1.0e-8
    )
    f["rent"] = [800.0, 6000.0, 4000.0]
    f.loc[1, "net"] = 1100.0
    result = verify_reconstruction(f, fake())
    assert result["revision_cap"] == 3 and result["discount_cap"] == 1
    early = f.iloc[[1]].copy()
    assert verify_reconstruction(early, fake())["direct"] == 1


def test_no_lookahead_when_only_opening_is_known():
    f = sample()
    m = fake()
    u = shocks(len(f), np.random.default_rng(158))
    a = m.run(f, f.rent.to_numpy(), u)
    b = m.run(inputs(f, 1), f.rent.to_numpy(), u)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    with pytest.raises(ValueError):
        m.run(f, np.zeros(len(f)), u)


def test_exact_opening_atom_integrates_every_weekly_exit():
    from rent_scm.atoms import observed, stationary

    m = fake()
    f = sample()
    exact = stationary(inputs(f, 1), f.rent.to_numpy(), m)
    k = 35000
    sim = m.run(
        inputs(f, k),
        f.rent.to_numpy().repeat(k),
        shocks(len(f) * k, np.random.default_rng(32)),
    )
    freq = (
        (np.abs(sim["net"] - sim["opening"]) < 1.0e-8).reshape(len(f), k).mean(axis=1)
    )
    np.testing.assert_allclose(freq, exact.net, atol=0.008)
    f.loc[2, "gross"] = f.loc[2, "net"] = f.loc[2, "rent"]
    a = observed(f)
    assert a.loc[2, "reversal"] and not a.loc[2, "net"]
