"""Opening and closure events must never leak same-day or future prices."""

import numpy as np
import pandas as pd

from rent_scm.history import Past, history


def test_compare_against_brute_force():
    rng = np.random.default_rng(6)
    n = 1200
    event = rng.integers(0, 61, n)
    query = rng.integers(0, 61, n)
    group = rng.integers(0, 15, n)
    value = rng.normal(size=n)
    h = Past.make(group, event, query)
    avg, count = h.means(value, (7,))[7]
    last = h.last()
    second = h.last(2)
    for i in range(n):
        target = (group == group[i]) & (event < query[i])
        valid = target & (event >= query[i] - 7)
        idx = np.flatnonzero(target)
        ids = idx[np.argsort(event[idx], kind="stable")]
        assert last[i] == (ids[-1] if len(ids) else -1)
        assert second[i] == (ids[-2] if len(ids) > 1 else -1)
        assert count[i] == valid.sum()
        if valid.any():
            assert np.isclose(avg[i], value[valid].mean())
        else:
            assert np.isnan(avg[i])


def test_counterfeit_unavailable_labels_do_not_change_any_feature():
    d = pd.to_datetime(
        ["2024-01-01", "2024-01-02", "2024-02-01", "2024-02-01", "2024-02-15"]
    )
    f = pd.DataFrame(
        dict(
            day=d,
            listing_id=range(5),
            uid=[1, 2, 1, 2, 1],
            end_day=pd.to_datetime(["2024-01-25", "2024-01-03", None, None, None]),
            line=["a", "b", "a", "b", "a"],
            area="x",
            boro="y",
            beds=1,
            floor=1,
            bid=7,
            rent=[2400, 2500, 2550, 2600, 2700],
            net=[2300, 2400, 2500, 2600, 2700],
        )
    )
    original = history(f, np.log(np.full(len(f), 2450.0)), False)
    assert np.isnan(original["last_net"][2])
    assert np.isclose(original["last_net"][3], np.log(2400))
    assert np.isclose(original["last_net"][4], np.log(2300))
    f.loc[2:, ["rent", "net"]] = 9000
    f.loc[0, "net"] = 7000
    altered = history(f, np.log(np.full(len(f), 2450.0)), False)
    for k in original:
        np.testing.assert_allclose(
            original[k][:4], altered[k][:4], equal_nan=True, err_msg=k
        )


def test_roundoff_does_not_propagate_across_groups_from_future_rows():
    # Keys sort by group then time. A global double-precision accumulator
    # would swallow this small squared premium once the first group gets big.
    n = 20000
    group = np.r_[0, 1, 1, np.zeros(n, dtype=int)]
    event = np.r_[1, 1, 2, np.full(n, 5, dtype=int)]
    vals = np.r_[0.75, 1.0e-14, 0.0, np.full(n, 0.50)]
    query = Past.make(group, event, event)
    a = query.means(vals, (50,))[50][0][2]
    vals[3:] = 0.0
    b = query.means(vals, (50,))[50][0][2]
    assert a == b == np.float32(1.0e-14)
