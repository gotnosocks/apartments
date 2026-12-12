import duckdb
import numpy as np
import pandas as pd
import pytest

from rent_scm.guide_test import rotation, switching
from rent_scm.guidelines import RATES, markers, match


def data():
    y = np.repeat([2022, 2023, 2024], 30)
    marker = np.arange(len(y)) % 2 == 0
    prior = np.full(len(y), 3000)
    target = np.where(marker, prior * (1 + np.repeat(RATES, 30) / 10000), prior * 1.03)
    return pd.DataFrame(
        dict(
            cohort=y,
            bid=np.arange(len(y)) // 2,
            area=np.arange(len(y)) % 7,
            exposed=marker,
            prev_gross=prior,
            rent=target,
            net=target,
            gross=target,
            captured_prior=pd.NaT,
            day=pd.Timestamp("2025-12-01"),
        )
    )


def test_generic_three_percent_spike_cancels_in_the_changing_schedule():
    d = data()
    table = rotation(d, (2022, 2023, 2024))
    assert table["result"]["marked"]["mean"] == pytest.approx(1.0)
    assert table["result"]["comparison"]["mean"] == pytest.approx(0.0)
    assert table["rank"] == 1
    switch = switching(d[d.cohort < 2024], 325, 300)
    assert switch["switch"]["difference"]["mean"] == pytest.approx(1.0)
    assert switch["old_rate"]["difference"]["mean"] == pytest.approx(-1.0)


def test_description_flags_only_use_earliest_capture_and_mark_negation():
    with duckdb.connect(config={"threads": 1}) as db:
        db.sql("""create view records(listing_id,listing_type,collected_at,response_id,raw_listing_json) as select * from (values
             (1,'rental',1,1,'{"description":"A rent stabilized apartment"}'),
             (2,'rental',1,1,'{"description":"Not rent-stabilized"}'),
             (3,'rental',1,1,'{"description":"Bright unit"}'),
             (3,'rental',2,1,'{"description":"Rent Stabilization"}'),
             (4,'sale',1,1,'{"description":"Rent stabilized"}')
        )""")
        a = markers(db)
        assert a.listing_id.tolist() == [1, 2]
        assert a.negative.tolist() == [False, True]


def test_rounding_around_the_prior_gross_price():
    d = pd.DataFrame(
        dict(prev_gross=[1200.0, 1200.0, 1200.0], rent=[1232.0, 1236.0, 1239.0])
    )
    np.testing.assert_array_equal(match(d, 275), [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(sum(match(d, r) for r in RATES), np.ones(3))
