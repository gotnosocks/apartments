"""Information boundaries, selection, and scoring for the conditional stay event."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from rent_scm.numerical import difference
from rent_scm.stay import estimate, predictors, select, stack


def test_stay_inputs_do_not_use_outcomes():
    first = np.array([2600.0, 2800.0, 3000.0])
    dynamic = np.array([0.6, 0.9, 0.3])
    f = pd.DataFrame(
        dict(
            rent=first,
            rent_mu=np.log(first),
            rent_scale=0.04,
            p_change=[0.14, 0.6, 0.15],
            net=first,
        )
    )
    x = predictors(f, first, dynamic)
    scrambled = f.assign(net=99, rent=70, gross=4, p0=300, end_day=pd.NaT)
    np.testing.assert_array_equal(x, predictors(scrambled, first, dynamic))
    np.testing.assert_allclose(x[:, 3:], 0)
    np.testing.assert_allclose(expit(x[:, 1]), dynamic)
    np.testing.assert_allclose(expit(x[:, 2]), 1 - f.p_change)
    np.testing.assert_array_equal(estimate(x, dynamic, None), dynamic)
    np.testing.assert_allclose(predictors(f, first * 7, dynamic)[:, 3:], 5)


def test_stay_model_selection_is_temporal_and_conditional():
    rng = np.random.default_rng(8)
    n = 5000
    x = rng.normal(size=(n, 5))
    x[:, 0] = 1
    x[:, 4] = np.abs(x[:, 3])
    p = expit(x[:, 1])
    labels = rng.random(n) < expit(x @ np.array([0.3, 0.5, 0.7, -0.45, -0.9]))
    f = pd.DataFrame(dict(rent=3500, net=np.where(labels, 3500, 3400)))
    train = np.arange(n) < 2500
    dev = (np.arange(n) >= 2500) & (np.arange(n) < 4000)
    fit = select(f, x, p, train, dev)
    assert fit["selected"] == "surprise"
    assert fit["chosen"][1] > 0 and fit["chosen"][2] > 0
    # Changing held-out observations cannot affect fitting or selection.
    f.loc[~(train | dev), "net"] = 3500
    assert fit == select(f, x, p, train, dev)
    with pytest.raises(ValueError):
        select(f, x, p, train, train)
    with pytest.raises(ValueError):
        stack(x, labels, 4)


def test_numerical_comparison_rejects_misalignment_or_a_missing_predictor():
    a = pd.DataFrame(dict(listing_id=[3, 5, 7], amount=[np.nan, 1.0, 2.0]))
    same = difference(a, a.copy(), ["amount"])
    assert same["unequal"] == 0 and same["rows_over_tolerance"] == 0
    b = a.assign(amount=[np.nan, 1.0000005, 2.01])
    changed = difference(a, b, ["amount"])
    assert changed["unequal"] == 2 and changed["rows_over_tolerance"] == 1
    with pytest.raises(ValueError):
        difference(a, b.iloc[::-1], ["amount"])
    with pytest.raises(ValueError):
        difference(a, b.fillna(3.0), ["amount"])
