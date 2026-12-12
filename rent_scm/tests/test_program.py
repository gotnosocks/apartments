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
