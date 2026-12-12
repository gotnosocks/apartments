"""Audit free-rent fields over consecutive successful captures, including old pairs.

    python ops/pipeline/offer_history.py STATE.duckdb ads-HASH.parquet

A returned ACTIVE ad can contribute several transitions. Match closing ads
to same-building offers on both dates, excluding self matches. Restrict
to captured fields for the primary check. "eligible" additionally uses
the final export for a retrospective sensitivity check. Aggregate only.
"""

import argparse
import json
import tempfile
from pathlib import Path

import duckdb
import offer_changes


def summarize(db, eligible):
    condition = "and in_rows" if eligible else ""
    counts = db.sql(f"""select closed,count(*) pairs,count(distinct listing_id) listings,
           count(*) filter(ambiguous) tied_times,
           count(*) filter(not ambiguous and not same_unit) identity_unconfirmed
       from adjacent where true {condition} group by closed order by closed""")
    base = {
        r[0]: dict(zip(counts.columns[1:], r[1:], strict=True))
        for r in counts.fetchall()
    }
    # The two sides can each have several controls. Group by response to count
    # the same transition once even when its match is reused.
    result = db.sql(f"""with candidates as (
          select * from adjacent where same_unit and not ambiguous {condition}
       ), matched as (
          select c.listing_id closing_ad,c.later_id closing_id,
                 a.listing_id live_ad,a.later_id live_id, a.latest and c.latest both_latest
          from candidates c join candidates a
            using(building_id,earlier_day,later_day,months_free,lease_term)
          where c.closed and not a.closed and c.listing_id<>a.listing_id
       ), membership as (
          select closing_ad listing_id,closing_id later_id,bool_or(both_latest) retained
            from matched group by 1,2
          union all
          select live_ad,live_id,bool_or(both_latest) from matched group by 1,2
       )
       select closed,count(*) as transitions,count(distinct listing_id) ads,
          count(*) filter(lost) losses, count(*) filter(latest) latest_pairs,
          count(*) filter(retained is not null) matched_pairs,
          count(distinct listing_id) filter(retained is not null) matched_ads,
          count(distinct building_id) filter(retained is not null) buildings,
          count(*) filter(retained is not null and lost) matched_losses,
          count(*) filter(retained) matched_latest,
          count(*) filter(retained and lost) matched_latest_losses
       from candidates left join membership using(listing_id,later_id)
       group by closed order by closed""")
    for closed in (False, True):
        base.setdefault(closed, dict.fromkeys(counts.columns[1:], 0)).update(
            dict.fromkeys(result.columns[1:], 0)
        )
    for row in result.fetchall():
        base[row[0]].update(zip(result.columns[1:], row[1:], strict=True))
    return {
        "terminal" if closed else "active": values for closed, values in base.items()
    }


def audit(db, ads):
    audit_latest = offer_changes.audit(db, ads)
    table = audit_latest["table"]
    if db.sql("select fetched from ordered").types[0] != duckdb.sqltype("TIMESTAMPTZ"):
        raise ValueError("capture timestamps must be instants")
    bad = db.sql("""select count(*)-count(distinct (listing_id,response_id))
                      + count(*) filter(fetched is null or response_id is null or listing_id is null)
                      from ordered""").fetchone()[0]
    if bad:
        raise ValueError("ambiguous capture references")
    # Order ALL successful statuses before filtering. A pause cannot be
    # skipped. A tie at either endpoint disqualifies that transition.
    db.sql(f"""create temp table adjacent as
         with records as (
           select o.*,x.unit_slug,x.building_id,
               count(*) over(partition by o.listing_id,o.fetched)>1 tied,
               (o.fetched at time zone 'America/New_York')::date as capture_day
             from ordered o join {table} x using(listing_id,response_id)
         ), transitions as (
           select a.listing_id,a.response_id earlier_id,b.response_id later_id,
             b.status<>'ACTIVE' closed, b.pos=1 latest, a.tied or b.tied ambiguous,
             a.building_id,a.capture_day earlier_day,b.capture_day later_day,a.lease_term,a.months_free,
             coalesce(trim(a.building_id)<>'' and trim(a.unit_slug)<>''
                 and a.building_id=b.building_id and a.unit_slug=b.unit_slug,false) same_unit,
             {offer_changes.OFFER_FIELDS}
           from records a join records b on a.listing_id=b.listing_id and a.pos=b.pos+1
           where a.status='ACTIVE' and b.status in ('RENTED','DELISTED','NO_LONGER_AVAILABLE','ACTIVE')
               and b.capture_day-a.capture_day between 0 and 1
         )
         select t.*,e.in_rows from transitions t left join exported e
           on e.listing_id=t.listing_id::varchar where supported""")
    if db.sql("""select count(*)-count(distinct (listing_id,later_id))
             + count(*) filter(in_rows is null) from adjacent""").fetchone()[0]:
        raise ValueError("missing export or duplicate transition")
    # A cross-check against the original last-answer monitor, before
    # additional guards on tied times and unstable apartment identifiers.
    if db.sql("""select count(*) from
       (select listing_id,earlier_id,later_id,lost,in_rows from adjacent where latest) h
       full join (select listing_id,earlier_id,later_id,lost,in_rows from pairs
             where consecutive and gap_days<=1 and supported
             and status in ('ACTIVE','DELISTED','NO_LONGER_AVAILABLE','RENTED')) p
       using(listing_id,earlier_id,later_id,lost,in_rows)
       where h.listing_id is null or p.listing_id is null""").fetchone()[0]:
        raise ValueError("last-answer count or evidence mismatch")
    return dict(
        table=table,
        ads_sha256=audit_latest["ads_sha256"],
        all_records=summarize(db, False),
        eligible=summarize(db, True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("ads", type=Path)
    args = parser.parse_args()
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config=dict(
                threads=1,
                memory_limit="1050MB",
                temp_directory=tmp,
                preserve_insertion_order=False,
            )
        ) as db,
    ):
        state = str(args.state).replace("'", "''")
        db.sql(f"attach '{state}' as pipeline (read_only)")
        print(json.dumps(audit(db, args.ads), sort_keys=True, indent=2))
