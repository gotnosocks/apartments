"""A listing is flagged by a description of the offer, never by applicant details."""

import json

import duckdb
import numpy as np
import pandas as pd

from rent_scm.distribution import P, apply
from rent_scm.program import adjust, identify


def test_ceiling_is_distinct_from_minimum_and_stabilization():
    descriptions = [
        "income-restricted apartment in building",
        "rent stabilized",
        "monthly rent is based on income",
        "maximum annual household income requirements apply",
        "HPD special income requirements",
        "There are no income restrictions on this unit",
        "The minimum income is 40x rent.",
        "No maximum income",
        "project through NYC Housing Connect",
        "given all lawful income sources",
        "This apartment is NOT income restricted",
        "all applicants subject to income limits",
    ]
    records = [
        dict(
            listing_id=i,
            raw_listing_json=json.dumps({"description": d}),
            response_id=i,
            collected_at=0,
            listing_type="rental",
        )
        for i, d in enumerate(descriptions)
    ]
    records.append(dict(records[0], listing_id=1, collected_at=1))
    with duckdb.connect() as db:
        db.register("r", pd.DataFrame(records))
        assert identify(db).listing_id.tolist() == [0, 3, 4, 8, 11]


def test_correction_cannot_move_units_outside_the_marked_group():
    d = pd.DataFrame(
        dict(
            boro="queens",
            gap=np.nan,
            property_n3650=0,
            net_mu=8.0,
            net_scale=0.1,
            net=3000.0,
            program=[True, False],
        )
    )
    cal = {"queens_new": {"q": list(3 * (P - 0.4))}}
    spec = {"all": dict(offset=-0.5, factor=1.5)}
    changed = adjust(d, "net", cal, spec)
    a, b = apply(d, "net", cal), apply(changed, "net", cal)
    np.testing.assert_allclose(a.iloc[1], b.iloc[1])
    assert np.isclose(
        b.mid.iloc[0] / a.mid.iloc[0], np.sqrt(a.lo80.iloc[0] / a.hi80.iloc[0])
    )


def test_opening_alternative_is_separate_and_mapped_by_id(tmp_path):
    import pytest

    from rent_scm.program import alternative, indicators

    d = pd.DataFrame(
        dict(
            listing_id=[8, 4, 2],
            boro="queens",
            gap=[56.0, np.nan, np.nan],
            rent_mu=8.0,
            rent_scale=0.1,
            p_stay=0.4,
            rent_p50=3000.0,
            net_p50=2980.0,
        )
    )
    cal = {k: {"q": list(3 * (P - 0.5))} for k in ("queens_new", "queens_repeat")}
    plan = dict(new=dict(offset=-0.5, factor=1.2), repeat=dict(offset=-0.2, factor=1.0))
    src = tmp_path / "ads.parquet"
    ads = pd.DataFrame(
        dict(listing_id=[2, 8, 4], program=[False, True, True], rent=[1200, 2000, 3000])
    )
    ads.to_parquet(src, index=False)
    x = alternative(d, indicators(src), cal, plan)
    pd.testing.assert_frame_equal(x[d.columns], d)
    assert set(x) - set(d) == {f"rent_program_p{p}" for p in (10, 50, 90)}
    np.testing.assert_allclose(
        np.log(x.rent_program_p50), 8.0 + np.array([-0.2, -0.5, 0]) * 0.24
    )
    assert (x.rent_program_p90 > x.rent_program_p50).all()
    with pytest.raises(ValueError, match="match"):
        alternative(d, indicators(src).iloc[:-1], cal, plan)
    for bad in (
        ads.drop(columns="program"),
        ads.assign(program="False"),
        ads.assign(listing_id=4),
    ):
        bad.to_parquet(src, index=False)
        with pytest.raises(ValueError, match="boolean"):
            indicators(src)
