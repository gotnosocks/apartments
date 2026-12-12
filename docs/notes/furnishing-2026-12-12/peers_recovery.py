"""Check building price choices when extra training peers are available."""

import sys
from pathlib import Path
import duckdb
from project import BASE, OUT

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "peer-integrity-2026-12-12")
)
from replay import inputs, DB
from guard import endpoint


def verify(c):
    inputs(c)
    c.sql(
        f"""update kept set included=listing_id in (select listing_id from '{BASE}/rows.parquet')"""
    )
    endpoint(c, "reduced", "replication", mode="training")
    c.sql(f"""create temp table extra as
            select listing_id from read_csv('{OUT}/eligible.csv',all_varchar=true)""")
    n = c.sql("select count(*) from extra").fetchone()[0]
    assert c.sql(
        "select count(*) from kept semi join extra using(listing_id)"
    ).fetchone() == (0,)
    c.sql(f"""insert into kept by name select listing_id,first_ask,bedrooms,building,neighbourhood,
                true as included,false as replication,false as original
         from '/data1/apartments/pipeline/datasets/ads-096b2a43d57b2fac.parquet'
         semi join extra using(listing_id)""")
    assert c.sql(
        "select count(*) from kept semi join extra using(listing_id)"
    ).fetchone() == (n,)
    endpoint(c, "enhanced", "replication", mode="training")
    fields = ("chosen_before_page", "route_before_page", "latest_ask", "how")
    condition = " or ".join(f"a.{k} is distinct from b.{k}" for k in fields)
    report = c.sql(f"""select k.replication,count(*),countif({condition}),
                  countif(b.latest_ask is distinct from k.latest_ask),countif(b.how is distinct from k.latest_ask_how)
        from kept k join reduced a using(listing_id) join enhanced b using(listing_id)
        where k.included group by k.replication order by 1""").fetchall()
    print(report)
    assert report == [(False, 5029, 0, 0, 0), (True, 352, 0, 0, 0)]


if __name__ == "__main__":
    with duckdb.connect(config=DB) as db:
        verify(db)
