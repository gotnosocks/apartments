"""Audit new historical links using actual ACTIVE intervals. No rent columns."""

import csv
import json
from pathlib import Path
import sys
import tempfile

import duckdb

from build import HERE, OLD, digest

sys.path.insert(0, str(HERE.parent / "exit-prices-2026-12-12"))
from timing import PIPE, source

SAMPLE = Path("output/protected/sample/sample.parquet")


def write(name, data):
    with (HERE / name).open("w") as out:
        w = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def study(db, queue=True):
    meta = json.loads((HERE / "verified.json").read_text())
    assert digest(SAMPLE) == meta["sha256"] and digest(OLD) == meta["inputs"]["old"]
    source(db)
    audit_links(
        db, SAMPLE, meta, HERE, SAMPLE.parent.parent / "review.csv" if queue else None
    )


def audit_links(db, sample, meta, destination, review):
    """Use the eligible rows and event views pinned by the caller."""
    db.read_parquet(str(sample)).create_view("study")
    db.sql(
        """create temp table added as select listing_id,building from study anti join eligible using(listing_id)"""
    )
    db.sql("""create temp table ads as
       select s.listing_id, s.building,s.split_unit,s.page,s.bedrooms,s.full_baths,s.half_baths,
              s.advertised_floor,s.price_at,a.listing_id is not null extra
       from study s semi join added using(building) left join added a using(listing_id)""")
    # Each change takes effect at its timestamp. The interval ends at
    # the next state or last successful fetch, whichever is earlier.
    db.sql("""create temp table states as
       with raw as (
          select e.listing_id,e.kind,e."at" ts,e.list_index,r.fetched,
            min(e.kind) over(partition by e.listing_id,e."at")<>
            max(e.kind) over(partition by e.listing_id,e."at") has_conflict
          from v_answer_events e join v_latest_record r using(listing_id)
          semi join ads using(listing_id)
          where e.source='status' and e.last_seen=r.fetched
       ), distinct_states as (
          select *,bool_or(has_conflict) over(partition by listing_id) tied,
          lag(kind) over(partition by listing_id order by ts,list_index) previous from raw
       )
       select listing_id,kind,tied,(ts at time zone 'America/New_York')::date d0,
         (least(fetched,lead(ts) over(partition by listing_id order by ts,list_index))
           at time zone 'America/New_York')::date d1
       from distinct_states where previous is distinct from kind""")
    db.sql("""create temp table spans as
          select listing_id,d0,d1 from states where not tied and kind='ACTIVE' and d1>=d0""")
    db.sql("""create temp table pairs as
        select a.listing_id id1,b.listing_id id2,a.building,a.split_unit,
         case when a.extra and b.extra then 'both' when a.extra or b.extra then 'one' else 'neither' end recovered,
         a.page<>b.page cross_page,
         greatest(a.price_at,b.price_at)<=least(a.price_at,b.price_at)+interval 2 year within_two,
         a.bedrooms<>b.bedrooms beds,
         coalesce(a.full_baths<>b.full_baths or a.half_baths<>b.half_baths,false) baths,
         a.advertised_floor is not null and b.advertised_floor is not null known_floors,
         coalesce(a.advertised_floor<>b.advertised_floor,false) floors
         from ads a join ads b using(building,split_unit) where a.listing_id<b.listing_id""")
    db.sql("""create temp table evidence as
        with shared as (
          select id1,id2,max(least(s.d1,t.d1)-greatest(s.d0,t.d0)) days_together
          from pairs p join spans s on s.listing_id=p.id1 join spans t on t.listing_id=p.id2
          group by 1,2)
        select p.*,days_together is not null known_time,coalesce(days_together>=7,false) overlaps_week
        from pairs p left join shared using(id1,id2)""")
    assert db.sql("""select countif(recovered='one'),countif(recovered='both'),
          count(distinct (id1,id2))=count(*),countif(beds is null or cross_page is null)
          from evidence""").fetchone() == (
        meta["mixed_pairs"],
        meta["new_pairs"],
        True,
        0,
    )
    keys = "recovered,cross_page,within_two"
    result = (
        db.sql(f"""select {keys}, count(*) pairs,count(distinct building) buildings,
         count(distinct (building,split_unit)) histories,countif(beds) beds,countif(baths) baths,
         countif(known_floors) floors_compared,countif(floors) floors,
         countif(known_time) times_compared,countif(overlaps_week) overlap,
         countif(beds or baths or floors or overlaps_week) flags
         from evidence group by all order by 1,2,3""")
        .to_arrow_table()
        .to_pylist()
    )
    write(destination / "links.csv", result)
    db.sql("""create temp table histories as
      select building,split_unit,recovered<>'neither' new_link,count(*) pairs,
        bool_or(cross_page) cross_page,bool_or(beds) beds,bool_or(baths) baths,
        bool_or(floors) floors,bool_or(overlaps_week) overlaps_week,
        bool_or(not known_time) unresolved_time
        from evidence group by all""")
    write(
        destination / "histories.csv",
        db.sql("""select new_link,count(*) histories,sum(pairs)::bigint pairs,
      countif(cross_page) cross_page,countif(beds) beds,countif(baths) baths,countif(floors) floors,
      countif(overlaps_week) overlap,countif(unresolved_time) unresolved_time,
      countif(beds or baths or floors or overlaps_week) flags
      from histories group by all order by 1""")
        .to_arrow_table()
        .to_pylist(),
    )
    # A separate review list for whole affected histories, including
    # additional ads without a direct conflict of their own.
    if review is None:
        return
    out = db.sql("""select a.listing_id,a.extra,h.cross_page,h.beds,h.baths,h.floors,h.overlaps_week,h.unresolved_time
      from ads a join histories h using(building,split_unit) where h.new_link
      and (h.cross_page or h.beds or h.baths or h.floors or h.overlaps_week or h.unresolved_time)
      order by a.listing_id""")
    with review.open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(out.columns)
        w.writerows(out.fetchall())


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            str(PIPE / "state/pipeline.duckdb"),
            read_only=True,
            config={
                "memory_limit": "650MB",
                "threads": 1,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            },
        ) as db,
    ):
        study(db)
