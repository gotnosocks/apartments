"""Exact, partial overlap and hidden-bias checks for the stochastic opening policies."""

import duckdb
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from rent_scm import pricing_policy as pp
from rent_scm.incremental import analyze, influence_ratio, policy, shifted


def test_conditional_ratio_includes_propensity_derivative_and_preserves_natural_policy():
    z = np.array([0.0, 0.0, 1.0, 1.0])
    p = np.array([0.0, 0.2, 0.6, 1.0])
    y = np.column_stack([z, z * 2 + 3])
    a = np.column_stack([z * 0, z * 0 + 3])
    b = a + np.array([1.0, 2.0])
    baseline = policy(z, p, y, a, b, 1.0)
    np.testing.assert_allclose(baseline.score, y)
    for d in (0.5, 2.0, 3.0):
        r = policy(z, p, y, a, b, d)
        assert r.probability[0] == 0 and r.probability[-1] == 1
        np.testing.assert_allclose(
            r.score[:, 0], shifted(d, p) + d * (z - p) / (1 + (d - 1) * p) ** 2
        )
        np.testing.assert_allclose(r.score[:, 1], 2 * r.score[:, 0] + 3)
        assert np.all(r.weight <= max(d, 1 / d))
    with pytest.raises(ValueError):
        policy(z, p, y, a, b, 0)
    with pytest.raises(ValueError):
        shifted(2.0, p + 1)
    with pytest.raises(ValueError):
        influence_ratio(z, p * 0)


def test_known_net_response_and_bias_tipping_point():
    # Binary hidden quality U shifts price and net by 4 log points. With
    # P(U=1|Z=1)-P(U=1|Z=0)=0.5 it accounts for exactly .02 of the contrast.
    rng = np.random.default_rng(521)
    n = 40000
    f = pd.DataFrame(dict(bid=np.arange(n) // 4, area=np.arange(n) % 80))
    p = expit(rng.normal(size=n))
    z = (rng.random(n) < p).astype(float)
    quality = (rng.random(n) < 0.25 + 0.5 * z).astype(float)
    change = 0.08
    for hidden in (0.0, 0.04):

        def potential(side, u):
            opening = change * (side - 0.5)
            gross = -0.15 * opening + u * hidden
            discount = -0.05 * opening - 0.012
            return np.column_stack(
                [side, opening, gross, discount, opening + gross + discount]
            )

        m0 = potential(np.zeros(n), np.full(n, 0.25))
        m1 = potential(np.ones(n), np.full(n, 0.75))
        y = pd.DataFrame(
            potential(z, quality),
            columns=["above", "opening", "gross_revision", "discount", "net"],
        )
        r, _ = analyze(f, z, p, y, m0, m1)
        e = r["estimates"]
        assert e["above"]["mean"] == pytest.approx(
            np.mean(shifted(2, p) - shifted(0.5, p)), abs=0.003
        )
        assert e["pass_through"]["mean"] == pytest.approx(
            0.8 + 0.5 * hidden / change, abs=0.012
        )
        assert e["bias_for_zero"]["mean"] == pytest.approx(
            0.8 * change + 0.5 * hidden, abs=0.001
        )
        for item in e["sensitivity"]:
            if np.isclose(item["bias"], 0.5 * hidden):
                assert item["ratio"]["mean"] == pytest.approx(0.8, abs=0.012)


def test_group_folds_never_share_buildings_and_crossfit_ignores_holdout_y(monkeypatch):
    n = 1000
    groups = pd.Series(np.repeat(np.arange(n // 10), 10))
    ids = pp.folds(groups)
    assert len(np.unique(ids)) == 5
    assert pd.Series(ids).groupby(groups).nunique().eq(1).all()
    x = pd.DataFrame(dict(feature=np.arange(n) % 8))
    y = pd.DataFrame(dict(above=np.arange(n) % 2, rate=np.arange(n, dtype=float)))
    monkeypatch.setattr(
        pp,
        "predict",
        lambda train, target, test, binary: np.full(len(test), target.mean()),
    )
    before = pp.crossfit(x, y, ids)
    y.loc[ids == 1, "rate"] = 10000
    after = pp.crossfit(x, y, ids)
    for a, b in zip(before, after, strict=True):
        np.testing.assert_array_equal(a[ids == 1], b[ids == 1])
    assert not np.array_equal(before[-1], after[-1])


def test_past_outcome_excludes_unreleased_closures_and_same_day_ads():
    columns = dict(
        listing_id=[10],
        day=pd.to_datetime(["2026-09-18"]),
        bid=[100],
        uid=[20],
        beds=[1],
        baths=[1],
        sqft=[700.0],
    )
    batch = pd.DataFrame(columns)
    past = pd.concat([batch] * 7, ignore_index=True)
    past["day"] = pd.to_datetime(
        [
            "2024-05-02",
            "2025-07-02",
            "2025-07-02",
            "2026-08-25",
            "2026-08-29",
            "2026-09-18",
            "2026-09-20",
        ]
    )
    past["listing_id"] = np.arange(7)
    past["end_day"] = past.day + pd.Timedelta(days=2)
    past.loc[3, "end_day"] = pd.Timestamp("2026-09-11")
    past.loc[4, "beds"] = 2
    past["rent"] = 3000.0
    past["net"] = 2999.0
    with duckdb.connect(config={"threads": 1}) as db:
        db.register("subjects", batch)
        db.register("source", past)
        db.sql(
            "create view panel as select * replace(day::date as day,end_day::date as end_day) from source"
        )
        info = pp.history(db)
        assert info.earlier.tolist() == [2]
        assert info.prior_days.iloc[0] == pytest.approx(np.log(3.0))
