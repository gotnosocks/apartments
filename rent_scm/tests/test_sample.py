"""Exercise source selection, exposure timing and the overlap estimators on tiny fixtures."""

import re

import duckdb
import numpy as np
import pandas as pd
import pytest

from rent_scm.effects import pairs
from rent_scm.prepare import TEXT
from rent_scm.replicate import matches, overlap, selection, trimmed_mean


def test_broker_marker_avoids_generic_fees():
    assert not re.search(TEXT["fee"], "bike room fee applies")
    assert re.search(TEXT["fee"], "15% broker’s fee applies")
    assert re.search(TEXT["no_fee"], "no broker fee")


def test_exposure_is_locked_before_baseline_and_earliest_ad_wins():
    db = duckdb.connect()
    db.sql("""create table p as
      select 1 as uid,2 as bid,'x' as area,2 as beds,1 as baths,n as listing_id,
          dt::date as day, 3000+n as rent,3000+n as net, 3000+n as gross,
          true as described,n>4 as no_fee,n=4 as fee
      from (values (1,'2022-01-01'),(2,'2022-08-01'),(3,'2023-01-01'),(4,'2023-12-01'),
       (5,'2024-07-01'),(6,'2024-08-01'),(7,'2025-07-01')) tmp(n,dt)""")
    row = matches(db, 2024, 2025).iloc[0]
    assert row.exposed == row.fees == row.returns == 1
    assert row.net == pytest.approx(np.log(3007 / 3005))


def test_missing_laundry_breaks_a_pair():
    db = duckdb.connect()
    db.sql("""create table p as
      select 1 as uid,2 as bid,'x' as area,'queens' as boro,2 as beds,1 as baths,
        n as listing_id,make_date(2020+n,1,1) as day, 3000 as rent,3000 as net,3000 as gross,
        false as reno, false as dish,false as washer,false as private_out,null::float as sqft,
        laundry from (values (1,'in_building'), (2,null),(3,'in_unit'),(4,'in_unit')) tmp(n,laundry)""")
    assert pairs(db, "2024-01-01").empty
    assert len(pairs(db)) == 1


def test_balanced_returns_collapse_the_trimming_range():
    f = pd.DataFrame(
        dict(
            area=["a", "a", "b", "b"],
            beds=2,
            bid=range(4),
            uid=range(4),
            exposed=[0, 1, 0, 1],
            net=[0, 0.01, 0.02, 0.05],
            returns=1,
        )
    )
    assert selection(f) == pytest.approx({"lo": 0.02, "hi": 0.02})
    assert overlap(f, ["net"])["terms"]["exposed"]["outcomes"]["net"][
        "beta"
    ] == pytest.approx(0.02)
    assert trimmed_mean(np.array([1, 2, 3]), 0.5) == pytest.approx(4 / 3)
