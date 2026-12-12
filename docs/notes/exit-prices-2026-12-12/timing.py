"""Compare final retained gross price events with the end of the active spell."""

import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile

import duckdb

HERE = Path(__file__).resolve().parent
PIPE = Path("/data1/apartments/pipeline")
HASH = "909cb2223723d2e6d1d84b4f6cde0cffe32bf89452c53cbc19d05dc314a19ca2"


def source(db):
    folder = PIPE / "datasets"
    entries = (
        json.loads(r) for r in (folder / "catalog.ndjson").read_text().splitlines()
    )
    m = next(r for r in entries if r["rows"]["sha256"] == HASH)
    assert m["stale_days"] == 7 and m["rows"]["rows"] == 2867342
    rows = folder / m["rows"]["path"]
    with rows.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == HASH
    db.sql(f"create temp view eligible as from '{rows}'")
    for name in ["market", "latest_record", "kept_changes", "answer_events", "answers"]:
        table = m["models"]["ads." + name]["table"]
        assert re.fullmatch(rf"pipeline\.sqlmesh__ads\.ads__{name}__\d+", table)
        db.sql(f"create temp view v_{name} as select * from {table}")


def extract(db):
    # Rank every nonzero event before joining to the retained ordinal. Joining
    # by day and price would conflate a reversal and an earlier price.
    db.sql("""create temp table events as
        select e.listing_id::bigint id,e.source,e.kind,e.day,e."at" ts,e.price,e.list_index
        from v_answer_events e join v_latest_record r using(listing_id)
        where e.source in ('status','price') and e.last_seen=r.fetched""")
    db.sql("""create temp table exits as
        with states as (
          select *,lag(kind) over(partition by id order by ts,list_index) previous,
            min(kind) over(partition by id,ts)<>max(kind) over(partition by id,ts) has_conflict
          from events where source='status'
        )
        select id, max(ts) filter(previous in ('ACTIVE','IN_CONTRACT')
            and kind not in ('ACTIVE','IN_CONTRACT')) closed_at,
            bool_or(has_conflict) status_tie
        from states group by id""")
    db.sql("""create temp table prices as
        with p as (
          select id,ts,day,price,row_number() over(partition by id order by ts,list_index) n,
              count(*) over(partition by id,ts)>1 price_tie
          from events where source='price' and price<>0
        ), ranked as (
          select k.listing_id::bigint id,k.n,k.price,p.ts,p.price_tie,
            k.price is distinct from p.price or k.day::date is distinct from p.day mismatch,
            lag(k.price) over(partition by k.listing_id order by k.n) previous_price
          from v_kept_changes k left join p on p.id=k.listing_id::bigint and p.n=k.n
        )
        select * from ranked qualify row_number() over(partition by id order by n desc)=1""")
    db.sql("""create temp table timing as
        select a.listing_id, a.latest_gross, a.latest_ask, m.status, m.rented_price,
            p.price,p.previous_price,p.ts,x.closed_at,
            (p.ts at time zone 'America/New_York')::date price_day,
            (x.closed_at at time zone 'America/New_York')::date exit_day,
            case when m.ending is null or m.ending is distinct from m.status then 'other_status'
             when m.active_spans<>1 then 'other_span'
             when x.closed_at is null or exit_day is distinct from m.off_day then 'uncertain_exit'
             when x.status_tie then 'status_tie'
             when p.ts is null then 'missing_price'
             when p.mismatch then 'event_mismatch'
             when p.price_tie then 'price_tie'
             when p.price is distinct from a.latest_gross then 'other_gross'
             when price_day<exit_day then 'prior_day'
             when price_day>exit_day then 'later_day'
             when p.ts<x.closed_at then 'earlier_same_day'
             when p.ts=x.closed_at then 'at_exit'
             else 'later_same_day' end timing,
            case when p.previous_price is null then 'first' when p.price=p.previous_price then 'same'
                 when p.price>p.previous_price then 'raise' else 'cut' end revision
        from eligible a left join v_market m using(listing_id)
        left join exits x on x.id=a.listing_id::bigint
        left join prices p on p.id=a.listing_id::bigint""")
    assert db.sql("""select count(*),count(distinct listing_id),countif(timing='event_mismatch')
        from timing""").fetchone() == (2867342, 2867342, 0)


def report(db):
    return (
        db.sql("""select timing, revision, count(*) ads,
        countif(status='RENTED') rented,countif(rented_price>0) stated,
        countif(rented_price>0 and rented_price=price) equals_last,
        countif(rented_price>0 and rented_price=previous_price) equals_prior,
        round(median(price-previous_price),2) median_gross_delta,
        countif(price_day>exit_day+7) beyond_week
        from timing group by all order by 1,2""")
        .to_arrow_table()
        .to_pylist()
    )


def write(name, rows):
    with (HERE / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            str(PIPE / "state/pipeline.duckdb"),
            read_only=True,
            config={
                "memory_limit": "750MB",
                "threads": 1,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            },
        ) as db,
    ):
        source(db)
        extract(db)
        write("archive.csv", report(db))
