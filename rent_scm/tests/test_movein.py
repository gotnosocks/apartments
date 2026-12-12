"""Availability screens do not equate a historical capture with a lease."""

import numpy as np
import pandas as pd
import pytest

from rent_scm.movein import asof, components, window


def test_implausible_and_missing_availability_fall_back():
    d = pd.DataFrame(
        dict(
            day=pd.Timestamp("2024-09-01"),
            offered=pd.to_datetime(["2024-08-31", "2024-10-01", "2024-12-01", None]),
        )
    )
    g = asof(d)
    assert g.plausible.tolist() == [False, True, False, False]
    np.testing.assert_array_equal(g.starts.dt.month, [9, 10, 9, 9])


def test_only_switches_after_scheduled_day_and_with_support():
    d = pd.DataFrame(
        dict(
            day=pd.Timestamp("2024-09-01"),
            offered=pd.to_datetime(
                ["2024-09-10", "2024-09-21", "2024-10-01", "2024-11-01"]
            ),
            prev_gross=2400.0,
            rent=[2472.0, 2472.0, 2466.0, 2466.0],
        )
    )
    a = window(asof(d), (2024,), False)
    assert a.new.tolist() == [0, 0, 1, 1]
    point, res = components(a, "score")
    assert point == pytest.approx(1.0)
    np.testing.assert_array_equal(res, 0)
    assert components(a.iloc[:2], "score") is None
    assert window(asof(d), (2024,), True).empty


def test_weekly_pooling_computes_overlap_weights():
    d = pd.DataFrame(
        dict(week=[0, 0, 1, 1, 1], new=[0, 1, 0, 0, 1], score=[1, 3, 4, 6, 11])
    )
    point, res = components(d, "score")
    assert point == pytest.approx((0.5 * 2 + (2 / 3) * 6) / (0.5 + 2 / 3))
    assert res.sum() == pytest.approx(0.0)
