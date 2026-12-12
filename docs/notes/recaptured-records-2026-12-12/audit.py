"""Compare records selected by first and last fetch across the entire export."""

import csv
import sys
from collections import Counter
from pathlib import Path

import duckdb

from rentfrontier.listing_codes import LISTS, COUNTS, parse_codes
from rentfrontier.market import OPEN

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "identity-quality-2026-12-11"))
from snapshot import DATA, FILES

CODES = (
    "/data1/apartments/external/listing-codes/20261205-46c28a7/listing-codes.parquet"
)


def features(raw):
    lists, counts, source = parse_codes(raw)
    values = {k: frozenset(v) for k, v in zip(LISTS, lists, strict=True)}
    values.update(zip(COUNTS, counts, strict=True))
    values["source_type"] = source
    return values


def compare(db, name):
    _, ads, records = FILES[name]
    path = DATA / f"records-{records}.parquet"
    db.sql(f"""create or replace temp view captures as
       select *, greatest(collected_at,last_collected_at) as seen
       from '{path}'""")
    db.sql("""create or replace temp table choice as
       select listing_id, count(*) versions,
          count(distinct collected_at) as first_times,
          count(distinct seen) as last_times,
          max(collected_at) as first_max, max(seen) as last_max,
          arg_max(response_id, collected_at) as original,
          arg_max(response_id, seen) as revised
       from captures group by listing_id""")
    summary = (
        db.sql("""select count(*) listings, sum(versions) records,
       countif(versions>1) multiple, countif(versions<>first_times) first_ties,
       countif(versions<>last_times) last_ties,
       countif(first_max<>last_max) timestamp_changed,
       countif(original<>revised) different
       from choice""")
        .df()
        .iloc[0]
        .astype(int)
        .to_dict()
    )
    assert not summary["first_ties"] and not summary["last_ties"]
    db.sql("""create or replace temp table changed as
        select * from choice where original<>revised""")
    db.sql(f"""create or replace temp table paired as
        select c.listing_id, c.first_max,c.last_max, a.in_rows, a.status,
           any_value(r.raw_listing_json) filter(r.response_id=c.original) as older,
           any_value(r.raw_listing_json) filter(r.response_id=c.revised) as newer
        from changed c join captures r using(listing_id)
        left join '{DATA}/ads-{ads}.parquet' a on c.listing_id::varchar=a.listing_id
        where r.response_id in (c.original,c.revised) group by all""")
    rows = db.sql("from paired order by listing_id").fetchall()
    assert len(rows) == summary["different"]
    if name == "fit":
        delivered = db.sql(f"""select count(*),countif(c.first_max<>f.collected_at)
            from choice c join '{CODES}' f on c.listing_id::varchar=f.listing_id""").fetchone()
        assert delivered == (summary["listings"], 0), delivered
    stats = Counter()
    for lid, before, after, eligible, status, older, newer in rows:
        assert after > before
        a, b = features(older), features(newer)
        diff = [k for k in a if a[k] != b[k]]
        stats["eligible"] += bool(eligible)
        stats["open_eligible"] += bool(eligible and status in OPEN)
        stats["features_changed"] += bool(diff)
        stats["eligible_changed"] += bool(eligible and diff)
        stats["open_eligible_changed"] += bool(eligible and status in OPEN and diff)
        stats.update(diff)
    return {
        "snapshot": name,
        **summary,
        **stats,
        **{k: stats[k] for k in (*LISTS, *COUNTS, "source_type")},
    }


if __name__ == "__main__":
    with duckdb.connect(
        config={
            "memory_limit": "1300MB",
            "threads": 2,
            "preserve_insertion_order": False,
        }
    ) as db:
        db.sql("set temp_directory='output/recapture/spill'")
        report = [compare(db, s) for s in ("fit", "archive")]
    print(report)
    with (HERE / "audit.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=report[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(report)
