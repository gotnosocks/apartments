"""Earlier building endings use only strictly prior dates."""

import numpy as np
import pandas as pd
from scipy.special import softmax

from rent_scm.ending import counts
from rent_scm.owner import tilt


def test_day_and_building_isolation_and_staleness():
    now = pd.Timestamp("2026-12-12")
    history = pd.DataFrame(
        dict(
            bid=[1, 1, 1, 1, 2, 1],
            day=now - pd.to_timedelta([731, 730, 1, 0, 4, -1], unit="D"),
            rent=[2000, 3100, 2995, 3000, 5511, 1700],
        )
    )
    subjects = pd.DataFrame(
        dict(bid=[1, 1, 2, 3], day=now, rent=[3000.0, 6300.0, 3000.0, 7000.0])
    )
    past = counts(history, subjects)
    np.testing.assert_array_equal(past.sum(axis=1), [2, 2, 1, 0])
    np.testing.assert_array_equal(past.iloc[0], past.iloc[1])
    assert past.iloc[0].ending_3 == past.iloc[0].ending_7 == 1
    history.loc[history.day >= now, "rent"] = 3321
    pd.testing.assert_frame_equal(
        past, counts(history.sample(frac=1, random_state=9), subjects.assign(rent=4567))
    )


def test_variational_step_is_regularized_and_improves_alignment():
    x = np.repeat(np.eye(2), 150, axis=0)
    w = np.repeat([[0.5, 0.5]], len(x), axis=0)
    theta, diag = tilt(x, w, x)
    assert diag["gap_per_row"] < 1e-8 and diag["lower_bound_gain"] > 0.0
    after = softmax(np.log(w) + x @ theta, axis=1)
    assert np.min(after[x == 1]) > 0.8 and np.max(after) < 1.0
