"""Report runs of unanswered listing requests after a successful record.

    python ops/pipeline/missing_answers.py STATE.duckdb ads-HASH.parquet [--queue NEW.csv]

Uses the matching export catalog and SQLMesh answer table, read only.
The optional local queue pairs the listing ID with the response that must
still be its last record. Missing replies alone never establish closure.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path

import duckdb


def resolve(ads):
    with ads.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with (ads.parent / "catalog.ndjson").open() as f:
        entries = [json.loads(s) for s in f if s.endswith("\n") and s.strip()]
    # Two builds can have identical ads but different trailing missing replies.
    matches = {}
    for entry in entries:
        if entry.get("ads_file", {}).get("sha256") != digest:
            continue
        spec = entry["models"]["ads.answers"]
        matches[spec["table"]] = entry
    if len(matches) != 1:
        raise ValueError(f"expected one matching answer table, got {len(matches)}")
    name, entry = next(iter(matches.items()))
    if not re.fullmatch(r"pipeline\.sqlmesh__ads\.ads__answers__[0-9]+", name):
        raise ValueError("invalid answer table name")
    return entry


def audit(db, ads, entry, queue=None):
    db.execute("set timezone='UTC'")
    table = entry["models"]["ads.answers"]
    db.read_parquet(str(ads)).create_view("exported")
    db.sql(
        f"""create temp view answers as select listing_id,fetched,response_id,status,outcome from {table["table"]}"""
    )
    n, missing, invalid = db.sql("""select count(*),countif(outcome='missing'),
          countif(outcome not in ('missing','record') or outcome is null or fetched is null
                or response_id is null or listing_id is null) from answers""").fetchone()
    if n != table["rows"] or invalid:
        raise ValueError("unexpected source count or invalid answer")
    if (
        db.sql("select count(*) from exported").fetchone()[0]
        != entry["ads_file"]["rows"]
    ):
        raise ValueError("ads count differs from catalog")
    # Restrict the window sort to IDs ever receiving a missing reply.
    db.sql("""create temp table runs as
        with ordered as (
          select *, countif(outcome='record') over(partition by listing_id
              order by fetched,response_id rows unbounded preceding) seq
          from answers semi join (select listing_id from answers where outcome='missing') using(listing_id)
        ), g as (
          select listing_id,seq,any_value(status) filter(outcome='record') status,
             max(fetched) filter(outcome='record') last_record,
             max(response_id) filter(outcome='record') response_id,
             countif(outcome='missing') misses,
             count(distinct fetched::date) filter(outcome='missing') missing_days,
             max(fetched) filter(outcome='missing') last_miss
          from ordered group by listing_id,seq
        )
        select *,date_diff('day',last_record::date,last_miss::date) age,
          coalesce(missing_days>=2 and age>=7,false) review,
          seq<max(seq) over(partition by listing_id) recovered
        from g""")
    db.sql("""create temp table pending as select r.*,a.in_rows,
             a.response_id actual_id,a.fetched actual_time,a.status actual_status
        from runs r left join exported a on r.listing_id::varchar=a.listing_id
        where not recovered and misses>0 and seq>0""")
    if db.sql("""select count(*)-count(distinct listing_id) + countif(
        (response_id,last_record,status) is distinct from (actual_id,actual_time,actual_status)
        or in_rows is null) from pending""").fetchone()[0]:
        raise ValueError("last record differs from the ads export")
    if queue is not None:
        with queue.open("x") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "listing_id",
                    "response_id",
                    "status",
                    "in_rows",
                    "last_record_day",
                    "last_missing_day",
                    "missing_days",
                    "age_at_last_miss",
                    "review",
                ]
            )
            writer.writerows(
                db.sql("""select listing_id,response_id,status,in_rows,last_record::date,
                last_miss::date,missing_days,age,review from pending order by listing_id""").fetchall()
            )

    def records(sql):
        result = db.sql(sql)
        return [
            dict(zip(result.columns, row, strict=True)) for row in result.fetchall()
        ]

    return dict(
        ads_sha256=entry["ads_file"]["sha256"],
        table=table["table"],
        answers=n,
        missing=missing,
        no_prior=records("""select count(*) ids,countif(recovered) later_record,coalesce(sum(misses),0) replies
            from runs where seq=0""")[0],
        gaps=records("""select status,count(*) gaps,countif(recovered) returned,
            countif(review) repeated,countif(review and recovered) repeated_returned
            from runs where seq>0 and misses>0 group by status order by status"""),
        pending=records("""select status,in_rows,count(*) ads,countif(review) repeated,
            sum(misses) replies,max(age) longest_days from pending group by all order by status,in_rows"""),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("state", type=Path)
    p.add_argument("ads", type=Path)
    p.add_argument("--queue", type=Path)
    args = p.parse_args()
    entry = resolve(args.ads)
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config={"memory_limit": "1GB", "threads": 2, "temp_directory": tmp}
        ) as db,
    ):
        state = str(args.state).replace("'", "''")
        db.execute(f"attach '{state}' as pipeline (read_only)")
        print(
            json.dumps(audit(db, args.ads, entry, args.queue), sort_keys=True, indent=2)
        )


if __name__ == "__main__":
    main()
