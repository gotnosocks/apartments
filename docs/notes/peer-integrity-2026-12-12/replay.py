"""Reconstruct every possible gross price peer decision for the frozen model snapshot."""

import csv
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
from rentfrontier.latest_ask import record_latest

STORE = Path("/data1/apartments")
FIRST = (
    STORE
    / "frontier/runs/drift-building-phase-unitkn-ablate-b0-onefit-bc41e4b1-mbq-frac-1211b"
)
DATA = STORE / "pipeline/datasets"
ADS = DATA / "ads-096b2a43d57b2fac.parquet"
RECORDS = DATA / "records-70586b3678ef518d.parquet"
CARRIED = (
    Path(
        "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-repeat-control-1212"
    )
    / "rows.parquet"
)
OUT = Path("output/peer")
DB = dict(threads=2, memory_limit="1900MB", preserve_insertion_order=False)


def changes(c):
    # The large ratio test needs a change beyond [0.5,2]. A possible
    # slipped digit versus a within-band price must also be outside the band.
    c.sql("""create temp table suspect as
        select p.listing_id::bigint lid,p.response_id,p.price_at::date::varchar as day,
               p.price_at,p.first_ask
        from 'output/prices/fit.parquet' p semi join model m using(listing_id)
        where list_max(prices)>2*first_ask or list_min(prices)<first_ask/2
             or raw_price>2*first_ask or raw_price<first_ask/2""")
    source = c.sql(f"""select s.lid,s.day,s.first_ask,to_timestamp(greatest(collected_at,last_collected_at))>s.price_at,
        r.raw_listing_json from '{RECORDS}' r join suspect s
        on r.listing_id=s.lid and r.response_id=s.response_id""")
    data = []
    for lid, day, first, after, raw in source.fetchall():
        rec = record_latest(raw)
        events = rec["changes"]
        live = events[-1][1] if events and (after or events[-1][0] >= day) else None
        near = next(
            (
                p
                for d, p in reversed(events)
                if d >= day and first / 2 <= p <= first * 2
            ),
            None,
        )
        data.append(
            {
                "listing_id": str(lid),
                "last": after,
                "live": live,
                "near_first": near,
                "page_price": rec["page_price"],
                "digit_page": rec["digit_page"],
            }
        )
    assert len(data) == c.sql("select count(*) from suspect").fetchone()[0]
    c.register("timeline", pa.Table.from_pylist(data))
    c.sql("create schema analysis")
    c.sql("create temp table hits as select * from timeline")
    c.sql("create view analysis.latest_change as select * from hits")


def inputs(c):
    c.sql("set timezone='UTC'")
    with np.load(FIRST / "pred_scores.npz") as z:
        c.register("onefit", dict(listing_id=z["listing"]))
    c.sql(f"""create temp table model as select d.listing_id,d.price_at,d.open,
        d.carried_heldout as replication, d.latest_ask_how, f.listing_id is not null as original
        from '{CARRIED}' d left join onefit f using(listing_id)""")
    assert c.sql(
        "select count(*),countif(original),countif(replication) from model"
    ).fetchone() == (2719218, 226320, 226320)
    changes(c)
    c.sql(f"""create temp table kept as
       select a.listing_id,a.first_ask,a.bedrooms,a.building,a.neighbourhood,a.latest_ask,
         m.* exclude(listing_id), m.listing_id is not null as included from '{ADS}' a left join model m using(listing_id)
       where a.fate='kept'""")
    missing = c.sql("""select count(*) from model m anti join hits using(listing_id)
        where contains(latest_ask_how,'nearer building') or latest_ask_how='page price, digit'""").fetchone()
    assert missing == (0,), missing


def choices(c, name, condition, perturb="p.first_ask"):
    # Same chooser as the regular pipeline. A direct median over eligible
    # neighbors is independent of the indexed leave-one-out implementation.
    sql = Path("pipeline/models/analysis/latest_ask.sql").read_text()
    suffix = sql[sql.index("s1 AS (") :]
    c.sql(f"""create temp table {name} as with peer as (
       select t.listing_id,t.price_at,t.first_ask as first,
              median(ln({perturb})) as peer
       from kept t semi join hits using(listing_id)
       left join kept p on t.listing_id<>p.listing_id and t.building=p.building and t.bedrooms=p.bedrooms
         and ({condition})
       group by t.listing_id,t.price_at,t.first_ask), {suffix}""")


def review(c):
    inputs(c)
    choices(c, "unrestricted", "true")
    err = c.sql("""select count(*),countif(a.latest_ask<>b.latest_ask),
                      countif(a.how<>b.latest_ask_how)
          from unrestricted a join kept b using(listing_id)""").fetchone()
    print("reconstructed, gross differences, path differences", err, flush=True)
    assert err[1:] == (0, 0), err
    results = []
    for split in ("original", "replication"):
        for pool, clause in (
            ("exclude_test", f"not coalesce(p.{split},false)"),
            ("training", f"p.included and not p.{split}"),
        ):
            choices(c, "protected", clause)
            choices(
                c,
                "perturbed",
                clause,
                f"case when p.{split} then p.first_ask*50 else p.first_ask end",
            )
            assert (
                c.sql("""select count(*) from protected p full join perturbed q using(listing_id)
                where p.latest_ask is distinct from q.latest_ask or p.how is distinct from q.how""").fetchone()
                == (0,)
            )
            diff = c.sql(f"""select k.listing_id,k.{split} as held,k.open,k.building,
                  k.latest_ask<>s.latest_ask as different,k.latest_ask_how<>s.how as path_changed,
                  k.latest_ask<>p.latest_gross as override,coalesce(p.factor>0,false) as terms
                from protected s join kept k using(listing_id)
                join 'output/prices/fit.parquet' p using(listing_id)""").to_arrow_table()
            c.register("outcomes", diff)
            rows = c.sql("""select case when open then 'open' when held then 'closed' else 'train' end as cohort,
                 count(*) as potential, countif(different) as different,countif(path_changed) as path_changed,
                 count(distinct building) filter(where different) as buildings, countif(different and override) as overridden,
                 countif(different and terms) as discounted from outcomes group by all order by 1""")
            keys = rows.columns
            results.extend(
                dict(split=split, pool=pool, **dict(zip(keys, row, strict=True)))
                for row in rows.fetchall()
            )
            c.sql(f"""copy (select listing_id,held,open,different,path_changed,override,terms
                         from outcomes where different or path_changed order by listing_id)
                 to '{OUT}/{split}-{pool}.csv' (header)""")
            c.sql("drop table protected")
            c.sql("drop table perturbed")
    with (OUT / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(config=DB) as db:
        review(db)
