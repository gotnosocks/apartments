"""Additional physical features and test stream respect input and date boundaries."""

import json

import duckdb
import numpy as np
import pandas as pd

from rent_scm.challenge import stream
from rent_scm.interior import enrich
from rent_scm.parcel import address
from rent_scm.peers import comparables


def test_fold_excision_before_all_histories(tmp_path):
    db = duckdb.connect(config={"threads": 1})
    db.sql("""select i*10+j as listing_id,i as bid,day,false as fee,false as no_fee,false as washer,'x' as class
              from range(1,501) t(i) cross join
               (values (1,date '2017-01-01'),(2,date '2026-05-01'),(3,date '2026-07-01'),
               (4,date '2026-07-01'),(5,date '2026-07-02'),(6,date '2026-12-01')) w(j,day)
           """).write_parquet(str(tmp_path / "panel.parquet"))
    tables = []
    for stage in ["fit", "test"]:
        dest = tmp_path / f"{stage}.parquet"
        stream(tmp_path, dest, "state", stage)
        t = db.sql(f"select *,hash(bid)%10 as fold from '{dest}'").df()
        tables.append(t)
    dev, test = tables
    assert not dev.fold.eq(9).any() and not test.fold.eq(8).any()
    assert dev[dev.fold == 8].day.eq(pd.Timestamp("2026-05-01")).all()
    assert test[test.fold == 9].groupby("bid").size().eq(2).all()
    assert test[test.fold == 9].day.eq(pd.Timestamp("2026-07-01")).all()
    assert len(set(test[test.fold == 9].bid) & set(dev.bid)) == 0
    assert test.day.max() == pd.Timestamp("2026-07-02")


def test_address_keys_and_nonmonetary_text(tmp_path):
    a = address(pd.Series(["11-17 23rd Street", "1117 23 Street", "11-17 23 STREET"]))
    assert a.iloc[0] == a.iloc[2] != a.iloc[1]
    db = duckdb.connect(config={"threads": 1})
    source = pd.DataFrame(
        [
            dict(
                listing_id=i,
                listing_type="rental",
                collected_at=t,
                response_id=t,
                raw_listing_json=json.dumps(
                    {"description": desc, "pricing": {"price": amount}}
                ),
            )
            for i, t, amount, desc in [
                (1, 1, 1200, "Full floor, 1,200 sq ft in a private home"),
                (1, 2, 7500, "Asking $7,500 with bonus room"),
                (2, 3, 2650, "Asking $2,650 sf, new fee"),
                (3, 4, 7900, "Asking $7,900 sf, new fee"),
            ]
        ]
    )
    db.register("r", source)
    enrich(db, tmp_path / "f.parquet")
    x = pd.read_parquet(tmp_path / "f.parquet").set_index("listing_id")
    assert x.loc[1, "space_floor_through"] and x.loc[1, "space_house"]
    assert x.loc[1, "space_area"] == 1200
    assert np.isnan(x.loc[2, "space_area"])
    pd.testing.assert_series_equal(x.loc[2], x.loc[3], check_names=False)


def test_neighbor_exclusion_and_information_clock():
    f = pd.DataFrame(
        dict(
            bid=[10, 20, 30, 40, 10],
            rent=[6000, 3000, 3000, 4000, 2900],
            net=[7000, 2800, 2400, 4000, 2400],
            day=pd.to_datetime(
                ["2021-01-02", "2021-01-03", "2021-01-04", "2021-02-01", "2021-02-06"]
            ),
            end_day=pd.to_datetime(
                ["2021-01-14", "2021-01-20", "2021-01-25", "2021-03-01", "2021-03-12"]
            ),
        )
    )
    x = {
        k: np.full(5, v, dtype=float)
        for k, v in dict(
            lon=-74,
            lat=40.75,
            beds=1,
            baths=1,
            units=10,
            built=1990,
            lot_unit_area=800,
            reference=np.log(3000),
            anchor=np.log(3000),
            RENTAL=1,
        ).items()
    }
    out = comparables(f, x)
    assert np.isclose(out["peer_premium"][-1], 0, atol=1e-6)
    assert np.isclose(out["peer_net"][-1], np.log(2800 / 3000), atol=1e-6)
    f.loc[[0, 3, 4], ["rent", "net"]] = 50000
    f.loc[2, "net"] = 20000
    check = comparables(f, x)
    for key in out:
        np.testing.assert_allclose(out[key][-1], check[key][-1])


def test_no_archived_details_for_external_ad(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from rent_scm.attach import enrich

    pq.write_table(
        pa.table({"bid": [7], "lot_area": [70.0]}), tmp_path / "parcel.parquet"
    )
    pq.write_table(
        pa.table(
            {
                "listing_id": [1, 2],
                "space_brick": [False, True],
                "space_open": [False, True],
            }
        ),
        tmp_path / "interior.parquet",
    )
    pq.write_table(
        pa.table({"bid": [7, 7, 8], "listing_id": [1, 2, 3]}),
        tmp_path / "stream.parquet",
    )
    external = tmp_path / "batch.parquet"
    pq.write_table(
        pa.table(
            {
                "bid": [7, 8],
                "listing_id": [2, 3],
                "space_open": [False, True],
                "net": [10000, 2000],
            }
        ),
        external,
    )
    enrich(
        tmp_path,
        tmp_path / "stream.parquet",
        tmp_path / "out.parquet",
        "peers",
        external,
    )
    data = pq.read_table(tmp_path / "out.parquet").to_pydict()
    assert "net" not in data
    assert data["lot_area"] == [70.0, 70.0, None]
    assert data["space_brick"] == [False, None, None]
    assert data["space_open"] == [False, False, True]


def test_cold_calibration_changes_only_the_unseen_and_both_margins_agree():
    from rent_scm.cold import adjust
    from rent_scm.distribution import P, apply
    from rent_scm.joint import bounds

    n = 100
    f = pd.DataFrame(
        dict(
            boro="manhattan",
            gap=np.nan,
            property_n3650=0,
            rent_mu=8.0,
            rent_scale=0.1,
            rent=np.exp(np.linspace(7.6, 8.4, n)),
        )
    )
    orig = {"manhattan_new": {"q": list(4 * (P - 0.5))}}
    new = adjust(f, "rent", orig)
    assert new["manhattan_cold"]["width"] > 1.0
    f.loc[0, "property_n3650"] = 1
    a = apply(f, "rent", orig)
    b = apply(f, "rent", new)
    np.testing.assert_allclose(a.iloc[0], b.iloc[0])
    assert b.hi80.iloc[1] > a.hi80.iloc[1]
    knots = bounds(f, {"rent": new}, "rent")
    assert knots[0, -1] < knots[1, -1]
