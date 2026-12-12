"""Compare fixed-day state lookups with true sequential updates, including unseen combinations."""

import numpy as np
import pandas as pd
import pytest

from rent_scm.history import history
from rent_scm.nowcast import lookup, neighborhood
from rent_scm.peers import comparables
from rent_scm.snapshot import rolling, save_neighbors
from rent_scm.state import state_features


def cases():
    rng = np.random.default_rng(73)
    asof = pd.Timestamp("2026-12-12")
    n = 520
    d = asof - pd.to_timedelta(np.sort(rng.integers(1, 3000, n))[::-1], unit="D")
    uid = rng.integers(1, 49, n)
    bid = uid // 6 + 1
    f = pd.DataFrame(
        dict(
            day=d,
            uid=uid,
            bid=bid,
            beds=rng.integers(0, 3, n),
            boro="queens",
            area=np.where(bid > 4, "b", "a"),
            line=np.where(uid % 3 == 1, "a", ""),
            end_day=d + pd.to_timedelta(rng.integers(0, 300, n), unit="D"),
            rent=rng.integers(2000, 5100, n),
            net=rng.integers(2000, 5000, n),
            lat=np.where(bid == 2, np.nan, 40.72 + bid * 0.002),
            lon=-73.98 + bid * 0.001,
            baths=1.0,
            sqft=640.0,
            rooms=2.0,
            reno=False,
            regulated=True,
            dish=False,
            laundry="in_unit",
            floor=1.0,
        )
    )
    f.loc[f.index[-3:], "end_day"] = pd.NaT
    g = f.tail(9).copy().reset_index(drop=True)
    g["day"] = asof
    g["end_day"] = pd.NaT
    g.loc[0, ["uid", "bid", "area", "line"]] = [100, 50, "z", "unseen"]
    g.loc[1, ["uid", "beds", "area"]] = [101, 5, "a"]
    g.loc[2, ["bid", "beds", "area"]] = [2, 2, "a"]
    g.loc[3, ["uid", "line"]] = [102, "a"]
    g.loc[4, "lat"] = np.nan
    g.loc[5, "line"] = ""
    ref = rng.uniform(7.5, 8.3, n + len(g)).astype(np.float32)
    return f, g, ref


def test_snapshot_reproduces_every_temporal_feature_and_state(tmp_path):
    f, g, ref = cases()
    date = "2026-12-12"
    full = pd.concat([f, g], ignore_index=True)
    expected = history(full, ref)
    expected.update(state_features(full, expected))
    h, spec = rolling(f, ref[: len(f)], date, tmp_path)
    spec["date"] = date
    new = lookup(tmp_path, spec, g, ref[len(f) :])
    assert set(new) == set(expected)
    for name, y in expected.items():
        np.testing.assert_allclose(h[name], y[: len(f)], atol=2e-7, err_msg=name)
        np.testing.assert_allclose(new[name], y[len(f) :], atol=2e-7, err_msg=name)
    with pytest.raises(ValueError, match="indexed day"):
        lookup(tmp_path, spec, g.assign(day=pd.Timestamp("2026-12-13")), ref[len(f) :])
    with pytest.raises(ValueError, match="strictly prior"):
        rolling(full, ref, date, tmp_path)


def test_centered_neighbor_pool_is_forecast_equivalent(tmp_path):
    f, g, ref = cases()
    full = pd.concat([f, g], ignore_index=True)
    x = {k: full[k].to_numpy(dtype=np.float32) for k in ("lon", "lat", "beds", "baths")}
    x.update(reference=ref, anchor=ref + 0.25)
    for k, v in dict(RENTAL=1.0, lot_unit_area=750.0, built=1995.0, units=12.0).items():
        x[k] = np.full(len(ref), v, np.float32)
    prior = {k: v[: len(f)] for k, v in x.items()}
    current = {k: v[len(f) :] for k, v in x.items()}
    spec = {"neighbors": save_neighbors(f, prior, "2026-12-12", tmp_path)}
    z = neighborhood(g, current, tmp_path, spec)
    expected = comparables(full, x, workers=1)
    for name in expected:
        np.testing.assert_allclose(
            z[name], expected[name][len(f) :], atol=1e-8, err_msg=name
        )
