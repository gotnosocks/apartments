"""Invariants for the stopped path, latest recorded offers and their joint simulation."""

import numpy as np
import pandas as pd
import pytest

from rent_scm.incumbent import CAP
from rent_scm.projection import abduct, crps, forward, initial, innovations
from rent_scm.terminal import Observation, curves, facts
from rent_scm.tests.test_trajectory import SmallKernel, cohort
from rent_scm.transition import BINS


class DemoObservation(Observation):
    def __init__(self):
        q = curves(np.array([0.004, -0.08, 0.1]), np.array([True, False, True]))
        self.spec = dict(curves=dict(revision_size=q, discount_size=q))

    def prob(self, step, h):
        if step == "revision":
            return np.tile([0.14, 0.79, 0.07], (len(h), 1))
        if step == "discount":
            return np.tile([0.8, 0.2], (len(h), 1))
        return np.ones((len(h), len(BINS) - 1)) / (len(BINS) - 1)


def test_endpoints_are_descendants_only_and_use_paired_shocks():
    f = cohort()
    x = initial(f, 200)
    assert not set(x) & {"p7", "exit7", "net", "p28", "rent", "gross"}
    u = innovations(len(x), np.random.default_rng(5))
    a, b = SmallKernel(), DemoObservation()
    p = forward(x, a, b, u)
    q = forward(x, a, b, u, 0.05, 0.0)
    for k in ("first", "stopped", "gross", "net"):
        np.testing.assert_allclose(q[k], p[k] * 1.05)
    np.testing.assert_array_equal(q["last_exit"], p["last_exit"])
    np.testing.assert_allclose(q["discount"], p["discount"])
    assert (p["net"] <= p["gross"]).all() and (p["net"] < p["gross"]).any()
    assert (p["gross"] != p["stopped"]).any()


def test_abduction_recovers_a_recorded_correction_and_a_discount():
    f = cohort()
    f["gross"] = f.p28 * np.array([1.0, 1.02, 0.96])
    f["net"] = f.gross * np.array([0.92, 1.0, 0.90])
    u = innovations(len(f), np.random.default_rng(128))
    a, b = SmallKernel(), DemoObservation()
    abduct(f, a, b, u)
    result = forward(initial(f, 1), a, b, u)
    np.testing.assert_allclose(result["gross"], f.gross)
    np.testing.assert_allclose(result["net"], f.net)
    f["net"] = f.gross + 1
    with pytest.raises(ValueError, match="inconsistent"):
        facts(f)


def test_capped_endpoints_and_domain_errors():
    f = cohort()
    f["gross"] = 10 * f.p28
    f["net"] = f.p28
    _, y, count = facts(f)
    assert count["gross_cap"] == count["discount_cap"] == 3
    np.testing.assert_allclose(y, CAP)
    with pytest.raises(ValueError):
        DemoObservation().generate(pd.DataFrame({"x": [0.2]}), np.ones((1, 3)))


def test_fair_crps_matches_explicit_sum_including_ties():
    paths = np.array([[0, 1, 1, 4.0], [-0.1, 0, 0.2, 0.65]])
    actual = np.array([1.0, 0.5])
    expected = [
        np.mean(np.abs(x - t))
        - sum(abs(a - b) for a in x for b in x) / (2 * len(x) * (len(x) - 1))
        for x, t in zip(paths, actual, strict=True)
    ]
    np.testing.assert_allclose(crps(paths, actual), expected)
    with pytest.raises(ValueError):
        crps(paths[:, :1], actual)


def test_rank_replay_at_exact_reversal_across_a_tree_split():
    """Opposite moves can differ by one ulp after separate rank interpolation."""

    class SignKernel(SmallKernel):
        def prob(self, step, h):
            if step == "size":
                power = 1 + h.up.to_numpy()
                p = np.arange(1, len(BINS))[None, :] ** power[:, None]
                return p / p.sum(axis=1, keepdims=True)
            if step == "exit":
                p = np.where(h.cumulative.to_numpy() > 0, 0.95, 0.05)
                return np.column_stack([1 - p, p])
            return super().prob(step, h)

    model = SignKernel()
    f = cohort().iloc[np.zeros(300, dtype=int)].reset_index(drop=True)
    f["p7"] = 2700 + np.arange(len(f))
    for k in (14, 21, 28):
        f[f"p{k}"] = f.p0
        f[f"exit{k}"] = True if k >= 21 else False
    u = np.random.default_rng(3289).random((len(f), 4, 3))
    model.run(f, u, abduct=True)
    path, left = model.run(initial(f, 1), u)
    np.testing.assert_array_equal(left, f[["exit7", "exit14", "exit21", "exit28"]])
    np.testing.assert_allclose(path, f[["p7", "p14", "p21", "p28"]])
