"""Count actual observations after the first observed exit following ACTIVE.

    python ops/pipeline/closure_followup.py STATE.duckdb ads-HASH.parquet [--queue NEW.csv]

Count each listing once, using successful capture times across the entire
answer archive. Reappearing ads may have started a new episode. Missing
or absent follow-up leaves the outcome unconfirmed. The optional private
review queue records the witnesses for every return and the latest span
count. Membership uses later observations. Never use it as a predictor.
"""

import argparse
import csv
import json
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import duckdb
from missing_answers import resolve


def write_queue(db, ads, entry, path):
    market = entry["models"]["ads.market"]
    table = market["table"]
    if not re.fullmatch(r"pipeline\.sqlmesh__ads\.ads__market__\d+", table):
        raise ValueError("invalid market table name")
    if db.sql(f"select count(*) from {table}").fetchone()[0] != market["rows"]:
        raise ValueError("market count differs from catalog")
    db.read_parquet(str(ads)).create_view("exported")
    db.sql(f"""create temp table witnesses as
        with events as (
          select r.*, c.closed from replies r join cohort c using(listing_id)
          semi join (from followup where evidence='active_again') using(listing_id)
          where outcome='record'
        ), paths as (
          select listing_id,count(*)<>count(distinct fetched) tied,
            arg_max(response_id,fetched) filter(status='ACTIVE' and fetched<closed) prior_id,
            max(response_id) filter(fetched=closed) exit_id,
            arg_min(response_id,fetched) filter(status='ACTIVE' and fetched>closed) back_id,
            arg_max(response_id,fetched) latest_id,max(fetched) last_seen,
            max(status) filter(fetched=closed) first_closure,
            arg_max_null(status,fetched) latest_status
          from events group by 1
        )
        select p.*, m.active_spans, a.in_rows,
            (p.latest_id,p.latest_status,p.last_seen) is distinct from
                (a.response_id,a.status,a.fetched) or m.status is distinct from p.latest_status mismatch
        from paths p left join exported a on p.listing_id::varchar=a.listing_id
        left join {table} m on p.listing_id::varchar=m.listing_id""")
    n, unique, expected, bad = db.sql("""select count(*),count(distinct listing_id),
        (select count(*) from followup where evidence='active_again'),
        countif(tied or mismatch or in_rows is null or active_spans is null
             or prior_id is null or exit_id is null or back_id is null
             or prior_id=exit_id or exit_id=back_id or prior_id=back_id)
        from witnesses""").fetchone()
    if n != unique or n != expected or bad:
        raise ValueError("ambiguous return or inconsistent latest capture")
    rows = db.sql("""select listing_id,prior_id,exit_id,back_id,latest_id,
        first_closure,latest_status,active_spans,in_rows from witnesses order by listing_id""")
    with path.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(rows.columns)
        writer.writerows(rows.fetchall())


def audit(db, ads, queue=None):
    entry = resolve(ads)
    source = entry["models"]["ads.answers"]
    db.sql(f"""create temp view replies as select listing_id, response_id, fetched,
            outcome, status, record_sha256 from {source["table"]}""")
    if db.sql("select fetched from replies").types[0] != duckdb.sqltype("TIMESTAMPTZ"):
        raise ValueError("expected absolute capture times")
    total, horizon, errors = db.sql("""select count(*), max(epoch_us(fetched)),
        countif(listing_id is null or response_id is null or fetched is null or
             outcome is null or outcome not in ('missing','record') or
             (outcome='record' and record_sha256 is null))
        from replies""").fetchone()
    if errors or total != source["rows"] or horizon is None:
        raise ValueError("invalid answer archive")
    # The first active reply need not be the listing's first episode.
    # A timestamp tie cannot establish an order even if the IDs differ.
    db.sql("""create temp table cohort as
        with live as (
          select listing_id,min(fetched) opened from replies
          where outcome='record' and status='ACTIVE' group by 1
        ), first_exit as (
          select listing_id,min(fetched) closed from replies join live using(listing_id)
          where outcome='record' and status in ('RENTED','DELISTED','NO_LONGER_AVAILABLE')
             and fetched>opened group by 1
        )
        select listing_id,closed,
          countif(outcome='record')>1 tied,
          max(status) filter(outcome='record') as terminal,
          max(record_sha256) filter(outcome='record') as fingerprint
        from first_exit join replies using(listing_id) where fetched=closed
        group by 1,2""")
    db.execute(
        """create temp table followup as
        with later as (
           select c.listing_id,c.closed,c.terminal,c.tied,
             count(r.response_id) replies,
             countif(r.outcome='record') records,
             countif(r.outcome='record' and r.record_sha256<>c.fingerprint) changed,
             min(r.fetched) filter(r.status='ACTIVE' and r.outcome='record') active_again
           from cohort c left join replies r on c.listing_id=r.listing_id and r.fetched>c.closed
           group by 1,2,3,4
        )
        select listing_id, if(tied,'ambiguous',terminal) as terminal,
          case when tied then 'tied_exit'
            when active_again is not null then 'active_again'
            when changed>0 then 'other_record'
            when records>0 then 'repeat_only'
            when replies>0 then 'missing_only'
            else 'no_followup' end as evidence,
          -- Subtract UTC microseconds. Zoned timestamp subtraction can
          -- include a daylight saving change in elapsed hours.
          (? - epoch_us(closed)) // 86400000000 days_available,
          (epoch_us(active_again)-epoch_us(closed))/86400000000 days_to_active
        from later""",
        [horizon],
    )
    n, ids, bad = db.sql("""select count(*),count(distinct listing_id),
        countif(days_available<0 or days_to_active<=0) from followup""").fetchone()
    if n != ids or bad:
        raise ValueError("invalid follow-up chronology")
    if queue is not None:
        write_queue(db, ads, entry, queue)
    groups = db.sql("""select terminal, evidence,
             case when days_available>=14 then '14+' when days_available>=7 then '7-13'
                  else '0-6' end as elapsed_days, count(*) ads,
             countif(evidence='active_again' and days_to_active<=7) active_by_week,
             round(median(days_to_active) filter(evidence='active_again'),2) median_days
         from followup group by all order by 1,2,3""")
    return dict(
        ads_sha256=entry["ads_file"]["sha256"],
        table=source["table"],
        last_capture=datetime.fromtimestamp(horizon / 1e6, UTC).isoformat(),
        listings=n,
        groups=[dict(zip(groups.columns, r, strict=True)) for r in groups.fetchall()],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", type=Path)
    p.add_argument("ads", type=Path)
    p.add_argument("--queue", type=Path)
    args = p.parse_args()
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(threads=1, memory_limit="950MB", temp_directory=tmp)
        ) as db,
    ):
        db.sql("set timezone='UTC'")
        state = str(args.state).replace("'", "''")
        db.sql(f"attach '{state}' as pipeline (read_only)")
        print(json.dumps(audit(db, args.ads, args.queue), sort_keys=True, indent=2))
