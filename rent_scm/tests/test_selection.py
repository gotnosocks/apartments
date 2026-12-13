"""Linear programming and matching checks for predeclared empirical bounds."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

from rent_scm.selection import Sensitivity, Window, coordinated


def test_extrema_include_fractional_observations():
    for n in (1, 2, 5, 32, 102):
        v = np.random.default_rng(n).normal(size=n)
        envelope = Window.create(v)
        for gamma in (1.0, 2.0, 3.6, 10.0, 200.0):

            def extreme(direction):
                solution = linprog(
                    direction * v,
                    A_eq=np.ones((1, n)),
                    b_eq=np.array([n]),
                    bounds=(1 / gamma, gamma),
                )
                return direction * solution.fun / n

            np.testing.assert_allclose(
                envelope.limits(gamma), [extreme(1.0), extreme(-1.0)], atol=1e-10
            )
        np.testing.assert_allclose(envelope.limits(np.inf), [min(v), max(v)])
    with pytest.raises(ValueError):
        Window.create(v).limits(0.9)


def test_inverse_ratio_is_ordered_for_removal_and_respects_cell_weights():
    a = pd.DataFrame(dict(day=[0, 1, 1], gross_change=-0.01, amount=-0.05))
    b = pd.DataFrame(
        dict(day=[0, 0, 1, 1, 2], gross_change=[-0.1, 0.1, -0.05, 0.05, 1.0])
    )
    s = Sensitivity.make(a, b, ["day"])
    np.testing.assert_allclose(s.range(1.0)["ratio"], [0.2, 0.2])
    np.testing.assert_allclose(s.range(np.inf)["untreated"], [-0.2 / 3, 0.2 / 3])
    assert s.tipping(0.0) < s.tipping(1.0)
    assert s.range(s.tipping(1.0))["ratio"][1] == pytest.approx(1.0)


def test_leave_out_the_apartment_even_if_it_has_two_ads():
    d = pd.DataFrame(
        dict(
            bid=[1, 1, 1, 1, 2, 2, 2],
            uid=[1, 1, 2, 3, 4, 5, 6],
            first_date=2,
            from_date=1,
            obs=2,
            listing_id=range(7),
            prior_waiver=False,
            boro="brooklyn",
            area=list("aaaabbb"),
            kind=[
                "introduced",
                "introduced",
                "introduced",
                "stable",
                "stable",
                "stable",
                "stable",
            ],
        )
    )
    result = coordinated(d)
    assert result["n"] == 6
    assert result["exposed"] == 1
    assert result["additions"] == 0
