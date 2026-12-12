"""Audit revisions near closure. Never join this outcome information to predictors.

    python ops/pipeline/exit_revisions.py STATE.duckdb rows-HASH.parquet [--queue NEW.csv]

The export and all event tables must come from the same catalog entry.
Print counts for the whole archive. Optionally write a private review queue
of terminal ads whose gross changed at or within 60 seconds before exit.
The queue is evidence of timing only. It does not assert the revised price
was unavailable or replace the existing target.
"""

import argparse
import csv
import json
import re
import tempfile
from pathlib import Path

import duckdb
from row_changes import attach, resolve


def bind(db, m):
    for name in ["market", "latest_record", "kept_changes", "answer_events", "answers"]:
        table = m["models"]["ads." + name]["table"]
        if not re.fullmatch(rf"pipeline\.sqlmesh__ads\.ads__{name}__\d+", table):
            raise ValueError(f"unexpected {name} table")
        if (
            db.sql(f"select count(*) from {table}").fetchone()[0]
            != m["models"]["ads." + name]["rows"]
        ):
            raise ValueError(f"unexpected {name} count")
        db.sql(f"create temp view v_{name} as select * from {table}")


def extract(db):
    """Link the last retained event to its own timestamp and the last exit."""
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
            lag(p.price_tie) over(partition by k.listing_id order by k.n) previous_tie,
            k.price is distinct from p.price or k.day::date is distinct from p.day mismatch,
            lag(k.price) over(partition by k.listing_id order by k.n) previous_price
          from v_kept_changes k left join p on p.id=k.listing_id::bigint and p.n=k.n
        )
        select * from ranked qualify row_number() over(partition by id order by n desc)=1""")
    db.sql("""create temp table timing as
        select a.listing_id, a.latest_gross, a.latest_ask, m.status, m.rented_price,
            p.price,p.previous_price,p.ts,x.closed_at,p.previous_tie,
            (p.ts at time zone 'America/New_York')::date price_day,
            (x.closed_at at time zone 'America/New_York')::date exit_day,
            case when m.listing_id is null then 'missing_market'
             when m.ending is null or m.ending is distinct from m.status then 'other_status'
             when m.active_spans<>1 then 'other_span'
             when x.closed_at is null or exit_day is distinct from m.off_day then 'uncertain_exit'
             when x.status_tie then 'status_tie'
             when p.n is null then 'missing_price'
             when p.ts is null or p.mismatch then 'event_mismatch'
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
    if db.sql("""select count(*) from timing where timing in
         ('event_mismatch','missing_market')""").fetchone()[0]:
        raise ValueError("event history is inconsistent with the export")


def audit(db, rows, queue=None, ads=None):
    build = resolve(rows, ads)
    selected = attach(db, "snap", build)
    m = build[2]
    bind(db, m)
    if db.sql("""select count(*) from snap_ads a left join v_latest_record r using(listing_id)
           where a.in_rows and (a.response_id,a.fetched) is distinct from (r.response_id,r.fetched)""").fetchone()[
        0
    ]:
        raise ValueError("latest answer differs from ads file")
    db.sql("create temp view eligible as from snap_rows")
    extract(db)
    # A tie at the preceding price can make the direction ambiguous.
    # Allow the exact exit instant. Use elapsed seconds, even across midnight.
    db.sql("""create temp table revisions as
        select t.listing_id,a.response_id,t.status,t.timing,t.revision,
          (epoch_us(t.closed_at)-epoch_us(t.ts))/1000000 seconds_to_exit
        from timing t join snap_ads a using(listing_id)
        where timing in ('prior_day','earlier_same_day','at_exit')
          and epoch_us(t.closed_at)-epoch_us(t.ts) between 0 and 60000000
          and revision in ('raise','cut') and not previous_tie
          and t.price>0 and t.previous_price>0 and t.closed_at<=a.fetched""")
    result = db.sql("""select t.timing,t.revision,count(*) ads,count(r.listing_id) queued
        from timing t left join revisions r using(listing_id) group by all order by 1,2""")
    groups = [dict(zip(result.columns, row, strict=True)) for row in result.fetchall()]
    if sum(g["ads"] for g in groups) != m["rows"]["rows"]:
        raise ValueError("listing count changed during event join")
    if queue:
        rows_out = db.sql("select * from revisions order by listing_id")
        with queue.open("x") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(rows_out.columns)
            writer.writerows(rows_out.fetchall())
    return dict(**selected, groups=groups, queued=sum(g["queued"] for g in groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("rows", type=Path)
    parser.add_argument(
        "--ads", help="ads filename if the rows hash has multiple exports"
    )
    parser.add_argument("--queue", type=Path)
    args = parser.parse_args()
    with (
        tempfile.TemporaryDirectory() as temp,
        duckdb.connect(
            config={
                "memory_limit": "950MB",
                "threads": 1,
                "preserve_insertion_order": False,
                "temp_directory": temp,
            }
        ) as db,
    ):
        state = str(args.state).replace("'", "''")
        db.execute(f"attach '{state}' as pipeline (read_only)")
        print(json.dumps(audit(db, args.rows, args.queue, args.ads), indent=2))


if __name__ == "__main__":
    main()
