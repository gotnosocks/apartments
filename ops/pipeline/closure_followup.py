"""Count actual observations after the first observed exit following ACTIVE.

    python ops/pipeline/closure_followup.py STATE.duckdb ads-HASH.parquet

Count each listing once, using successful capture times across the entire
answer archive. Reappearing ads may have started a new episode. Missing
or absent follow-up leaves the outcome unconfirmed.
"""

import argparse
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import duckdb
from missing_answers import resolve


def audit(db, ads):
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
        print(json.dumps(audit(db, args.ads), sort_keys=True, indent=2))
