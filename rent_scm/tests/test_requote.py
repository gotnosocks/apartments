"""Offer comparisons use consecutive active captures and preserve the event mix."""

import numpy as np
import pandas as pd
import pytest

from rent_scm.requote import events, matched


def captures():
    date = pd.date_range("2026-12-01", periods=6)
    return pd.DataFrame(
        dict(
            listing_id=7,
            obs=np.arange(1, 7),
            first_seen=np.arange(1, 7) * 86400,
            seen_until=np.arange(1, 7) * 86400 + 1,
            first_date=date,
            last_date=date,
            status="ACTIVE",
            price=[3000.0, 3000.0, 3100.0, 3100.0, 3200.0, 3200.0],
            waiver=[None, 1.0, 1.0, 1.5, 1.0, None],
            term=12.0,
            displayed_net=[None, 2750.0, 2842.0, 2712.0, 2933.0, None],
            day=date[0],
            posted=date[0],
        )
    )


def test_log_changes_reconcile_and_missing_active_intervals_are_never_bridged():
    d = captures()
    out, _ = events(d)
    assert out.kind.tolist() == ["introduced", "stable", "larger", "smaller", "removed"]
    assert out.exact.all()
    assert out.iloc[0].amount == pytest.approx(np.log(12 / 11))
    np.testing.assert_allclose(
        out.effective_change, np.log(out.effective / out.old_effective), atol=1e-12
    )
    d.loc[2, "status"] = "IN_CONTRACT"
    out, _ = events(d)
    assert out.obs.tolist() == [2, 5, 6]
    assert np.isnan(out.iloc[1].previous)
    d = captures()
    d.loc[1, "seen_until"] = d.loc[2, "first_seen"] + 1000
    out, info = events(d)
    assert info["ambiguous"] == 2
    assert out.obs.tolist() == [5, 6]


def test_comparisons_have_treated_composition_with_zero_weight_on_unmatched_cells():
    a = pd.DataFrame(
        dict(
            area=["a", "b", "c", "d"],
            bid=[1, 2, 3, 4],
            cell=[0, 0, 1, 2],
            amount=[0.06, 0.06, 0.06, 0.06],
            gross_change=[0.03, 0.03, 0.06, 0.08],
        )
    )
    b = pd.DataFrame(
        dict(
            area=["a", "b", "b", "c"],
            bid=[5, 6, 7, 8],
            cell=[0, 1, 1, 3],
            amount=0.0,
            gross_change=[0.005, 0.03, 0.02, 1.0],
        )
    )
    result = matched(a, b, cells=["cell"])
    assert result["n"] == result["controls"] == 3
    assert result["change"]["mean"] == pytest.approx((0.025 + 0.025 + 0.035) / 3.0)
    assert result["ratio"]["mean"] == pytest.approx(0.085 / 0.18)
