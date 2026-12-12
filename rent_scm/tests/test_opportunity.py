"""Validate the return denominator, influence corrections and sensitivity signs."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from rent_scm.incumbent import CAP
from rent_scm.opportunity import cohort, estimate, folds, moments, observed


def test_return_matching_never_conditions_on_future_availability():
    db = duckdb.connect(config={"threads": 1})
    db.sql("""
        create table p as select m as listing_id, i as uid, i as bid,
            'area' as area, 'borough' as boro, 1 as bedrooms, 1 as beds,1 as baths,
            'rental' as kind,'none' as doorman,'none' as laundry,true as described,
            true as elevator,true as gym,false as pool,true as dish,true as private_out,
            false as ph,false as reno,false as regulated,2 as rooms, 70 as units,
            500 as sqft,5 as floor,15 as floors,2001 as built,500 as transit,40.75 as lat,-73.95 as lon,
            i=1 as no_fee,i<>1 as fee,
            case when j<4 then date '2022-01-01'+j::int
                 when j=4 then date '2024-08-01' else date '2025-08-01' end as day,
            2000. as rent, if(j<5,2000.,2100.) as net,2000. as gross
        from range(1,4) a(i) cross join range(6) b(j), lateral (select i*10+j as m)
        where not (i=2 and j=5)
    """)
    db.sql("update p set beds=2 where uid=3 and year(day)=2025")
    f = cohort(db, 2024, 2025).sort_values("bid")
    assert len(f) == 3 and f.returns.tolist() == [1, 0, 0]
    y = observed(f)
    np.testing.assert_allclose(y[0], [1, 1, np.log(1.05), np.log(1.05), 0])
    assert not y[1:].any()
    assert set(f.columns).isdisjoint({"no_fee", "fee", "fees"})


def test_fold_is_constant_per_building_and_independent_of_order():
    s = pd.Series(np.tile(np.arange(1000), 3))
    f = folds(s)
    assert (f[:1000] == f[1000:2000]).all()
    np.testing.assert_equal(f, folds(s[::-1])[::-1])
    assert len(np.unique(f)) == 5


def test_augmented_hurdle_and_bounds_reproduce_fully_observed_moments():
    f = pd.DataFrame({"area": np.repeat(np.arange(8), 4), "bid": np.arange(32)})
    z = np.tile([0.0, 0.0, 1.0, 1.0], 8)
    r = np.tile([1.0, 0.0, 0.0, 1.0], 8)
    y = np.stack([r, z * r, r * z * 0.08, r * z * 0.08, r * z * 0.015], axis=1)
    models = np.zeros((len(r), 2, 5))
    models[:, :, 0] = 0.5
    models[:, 1, 1:] = [1, 0.08, 0.08, 0.015]
    result = estimate(f, z, y, np.full(len(z), 0.5), models)["augmented"]
    assert result["at_least_5pct"]["gap"] == pytest.approx(0.5)
    assert result["below_5pct"]["gap"] == pytest.approx(-0.5)
    assert result["clipped"]["gap"] == pytest.approx(0.08)
    assert result["all_return"]["gap"] == pytest.approx(0.08)
    assert result["selection"]["symmetric_null"] == pytest.approx(-0.16)
    assert result["selection"]["capped_bounds"] == pytest.approx(
        [0.04 - CAP, 0.04 + CAP]
    )


def test_orthogonal_weights_and_no_imputed_observations():
    rng = np.random.default_rng(82)
    z = rng.binomial(1, 0.7, 300)
    e = rng.uniform(0.1, 0.9, len(z))
    y = rng.random((len(z), 5))
    models = rng.random((len(z), 2, 5))
    w, m, _ = moments(z, y, e, models)
    h = e * (1 - e) + (1 - 2 * e) * (z - e)
    np.testing.assert_allclose(w[:, 1], h)
    expected = h * models[:, 1, 0] + z * (1 - e) * (y[:, 0] - models[:, 1, 0])
    np.testing.assert_allclose(m[:, 1, 0], expected)
    _, b, _ = moments(z, y, e, models, augmented=False)
    assert not b[z == 0, 1].any()
    assert not b[z == 1, 0].any()


def test_logistic_overlap_uses_all_baselines_and_equalizes_means():
    from scipy.linalg import cho_factor
    from scipy.special import expit

    from rent_scm.balanced import logistic, ratio, standardized

    rng = np.random.default_rng(436)
    x = standardized(pd.DataFrame(rng.normal(size=(2000, 5))))
    z = rng.binomial(1, expit(x[:, 1] + x[:, 3] * 0.5))
    e, h, _ = logistic(x, z)
    y = x[:, 1] + x[:, 3] * 0.5 + z * 2
    a, s = ratio(y, np.ones(len(y)), z, x, e, cho_factor(h))
    assert a[1] - a[0] == pytest.approx(2.0, abs=0.01)
    np.testing.assert_allclose(s.mean(axis=1), 0.0, atol=1e-10)
    assert np.std(s[1] - s[0]) < 0.1


def test_support_restriction_counts_buildings_not_ads():
    from rent_scm.balanced import restrict

    f = pd.DataFrame(
        {
            "bid": [1, 2, 3, 4, 5, 6, 7, 7, 7, 8, 9, 10],
            "area": ["a"] * 6 + ["b"] * 6,
            "exposed": [0, 0, 0, 1, 1, 1] * 2,
        }
    )
    assert restrict(f).area.tolist() == ["a"] * 6
