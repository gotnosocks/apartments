"""Use controlled data and direct least squares as independent checks on the panel estimators."""

import numpy as np
import pandas as pd
import pytest

from rent_scm.effects import absorb
from rent_scm.transit import STOPS, distance


def test_absorption_matches_dense_design_and_cluster_scores():
    rng = np.random.default_rng(51)
    uid = np.repeat(np.arange(160), 3)
    b = uid // 4
    m = rng.integers(0, 8, len(uid))
    x = rng.normal(size=(len(uid), 2))
    y = (
        x @ np.array([0.03, -0.06])
        + rng.normal(size=len(uid)) * 0.1
        + np.cos(uid)
        + np.sin(m)
    )
    f = pd.DataFrame(dict(uid=uid, bid=b, m=m, y=y, a=x[:, 0], h=x[:, 1]))
    result = absorb(f, ["y"], ["a", "h"], ["uid", "m"], ["bid"])
    design = np.column_stack([x, np.eye(uid.max() + 1)[uid], np.eye(8)[m]])
    inverse = np.linalg.pinv(design)
    coefs = inverse @ y
    err = y - design @ coefs
    for i, k in enumerate(["a", "h"]):
        est = result["terms"][k]["outcomes"]["y"]
        assert est["beta"] == pytest.approx(coefs[i], abs=1e-10)
        scores = np.bincount(b, weights=inverse[i] * err)
        assert est["bid"]["se"] == pytest.approx(
            np.linalg.norm(scores) * np.sqrt(40 / 39)
        )


def test_repeated_asks_recover_effect_but_do_not_remove_hidden_trends():
    rng = np.random.default_rng(703)
    uid = np.repeat(np.arange(2400), 4)
    b = uid // 4
    quarter = np.arange(len(uid)) % 4
    exposure = rng.integers(0, 2, b.max() + 1)[b]
    shock = exposure * (quarter >= 2)
    noise = rng.normal(0, 0.06, len(uid))
    y = 7 + np.sin(uid) + 0.3 * exposure + 0.1 * quarter + 0.035 * shock + noise
    f = pd.DataFrame(
        dict(
            uid=uid,
            bid=b,
            quarter=quarter,
            shock=shock,
            y=y,
            confounded=y + 0.04 * shock,
        )
    )
    fit = absorb(f, ["y", "confounded"], ["shock"], ["uid", "quarter"], ["bid"])
    estimates = fit["terms"]["shock"]["outcomes"]
    assert abs(estimates["y"]["beta"] - 0.035) < 0.005
    assert estimates["confounded"]["beta"] - estimates["y"]["beta"] == pytest.approx(
        0.04
    )


def test_absorption_rejects_nonidentification():
    f = pd.DataFrame(
        dict(bid=[0, 0, 1, 1], uid=[0, 0, 1, 1], x=[1, 1, 0, 0], y=[1, 2, 3, 4])
    )
    with pytest.raises(ValueError, match="identifying"):
        absorb(f, ["y"], ["x"], ["uid"], ["bid"])


def test_station_geometry():
    d = distance(np.array([STOPS[k] for k in ("Q04", "626", "Q03")]))
    assert d.loc[0, "new"] == 0
    assert 350 < d.loc[0, "gain"] < 410
    assert d.loc[1, "gain"] == 0
    assert d.loc[2, "along"] < -1000
