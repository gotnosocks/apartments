"""Structural invariances that can be tested without individual treatment outcomes."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from rent_scm.incumbent import CAP
from rent_scm.trajectory import summaries, support
from rent_scm.transition import (
    BINS,
    STATIC,
    Kernel,
    knots,
    observed,
    rescale,
    transitions,
)


class SmallKernel(Kernel):
    def __init__(self):
        self.spec = {"pressure": True}
        self.curves = np.array(
            [[np.linspace(a, b, 101) for a, b in zip(BINS[:-1], BINS[1:], strict=True)]]
            * 2
        )

    def prob(self, step, h):
        if step == "size":
            return np.ones((len(h), len(BINS) - 1)) / (len(BINS) - 1)
        if step == "exit":
            p = expit(-1 - 8 * h.pressure.to_numpy(dtype=float))
        elif step == "move":
            p = 0.7 - 0.25 * h.exit.to_numpy(dtype=float)
        elif step == "up":
            p = expit(-0.6 - 5 * h.pressure.to_numpy(dtype=float))
        else:
            raise ValueError(step)
        return np.column_stack([1 - p, p])


def cohort():
    f = pd.DataFrame({k: np.ones(3) for k in STATIC})
    f["day"] = pd.Timestamp("2026-05-01")
    f["expected"] = np.log(3000)
    f["boro"] = "manhattan"
    f["p0"] = 3000
    for k, v, e in [
        (7, [3000, 3200, 2600], [False, True, False]),
        (14, [2900, 3200, 2600], [False, True, True]),
        (21, [2900, 3200, 2600], [False, True, True]),
        (28, [3100, 3200, 2600], [True, True, True]),
    ]:
        f[f"p{k}"] = v
        f[f"exit{k}"] = e
    return f


def test_posterior_noise_replays_observations_even_with_absorbing_exit():
    model = SmallKernel()
    f = cohort().iloc[np.arange(90) % 3].reset_index(drop=True)
    u = np.random.default_rng(380).random((len(f), 4, 3))
    prices, exits = model.run(f, u, abduct=True)
    p, e = model.run(f, u)
    np.testing.assert_allclose(prices, f[["p7", "p14", "p21", "p28"]])
    np.testing.assert_allclose(p, prices)
    np.testing.assert_array_equal(exits, e)
    a, b = model.run(f, u, shift=0.05, sensitivity=0)
    np.testing.assert_allclose(a, 1.05 * p)
    np.testing.assert_array_equal(e, b)
    with pytest.raises(ValueError):
        model.run(f, u, shift=0.5)


def test_prospective_rollout_ignores_realized_data_and_respects_support():
    model = SmallKernel()
    f = cohort()
    u = np.random.default_rng(45).random((3, 4, 3))
    result = model.run(f, u)
    no_outcomes = f.drop(
        columns=[
            c for c in f if (c[1:].isdigit() and c != "p0") or c.startswith("exit")
        ]
    )
    new = model.run(no_outcomes, u)
    for a, b in zip(result, new, strict=True):
        np.testing.assert_array_equal(a, b)
    p, e = new
    stats = summaries(p, e, f.p0.to_numpy(), 1)
    assert not np.any(np.diff(stats["exit"], axis=1) < 0)
    table = {"manhattan-1-1": {"range": [-0.04, 0.04]}}
    assert support(f, table, (-0.02, 0.02)).all()
    assert not support(f, table, (0.0, 0.05)).any()


def test_factorization_matches_simulated_joint_law():
    model = SmallKernel()
    f = cohort()
    features, target = transitions(f)
    assert len(target) == 7 and target.exit.sum() == 3
    h = features.iloc[[0]]
    probs = model.joint(h)[0]
    assert probs.sum() == pytest.approx(1)
    k = 50000
    noise = np.random.default_rng(32).random((k, 3))
    movement, e = model.step(h.iloc[np.zeros(k, dtype=int)], noise)
    classes = e.astype(int) * 3 + np.sign(movement).astype(int) + 1
    actual = np.bincount(classes, minlength=6) / k
    np.testing.assert_allclose(actual, probs, atol=0.007)
    q = np.array(knots(target))
    assert np.all(np.diff(q, axis=2) > 0)
    assert q[0, -1, -1] == CAP


def test_no_price_edit_is_observed_after_exit():
    f = cohort()
    f.loc[1, "p14"] = 5000
    with pytest.raises(ValueError):
        observed(f)


def test_temperature_calibration_and_class_offset():
    score = np.zeros((1000, 2))
    params = rescale(score, (np.arange(1000) < 250).astype(int))
    assert expit(params[1]) == pytest.approx(0.25, abs=0.005)


def test_reverse_time_check_never_skips_an_ineligible_ad():
    import duckdb

    from rent_scm.placebo import pairs

    db = duckdb.connect(config={"threads": 1})
    db.sql("""
        create view p as
        select i as listing_id, 9 as uid,5 as bid,'area' as area,'brooklyn' as boro,
        date '2023-01-01'+(200*i)::integer as day, 2 as beds,1 as baths,700 as sqft,
        false as regulated, false as reno, 3000 as p0,3000 as p7,3000 as p14,
        2900 as p21,2900 as p28,true as exit28
        from range(1,5) t(i)
    """)
    db.sql("""create view ref as select i as listing_id, ln(3000)+i*.01 as expected
               from range(1,5) t(i) where i<>2""")
    f = pairs(db)
    assert len(f) == 1 and (f.day - f.earlier).dt.days.iloc[0] == 200
    assert f.cut.iloc[0] == 1 and f.delta_cut.iloc[0] == 0
    assert f.difference.iloc[0] == pytest.approx(-0.01 / np.log(1.05))
