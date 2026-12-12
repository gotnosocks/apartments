"""Audit lost rent incentives without re-pricing ads or generating predictors.

    python ops/pipeline/offer_changes.py STATE.duckdb ads-HASH.parquet [--queue NEW.csv]

Keep one comparison per listing. Match the last successful answer to its most
recent preceding ACTIVE record. The optional private queue names both responses
for review. Its membership depends on later outcomes, never use it as a feature.
"""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import duckdb
from missing_answers import resolve

# Shared with the all-captures monitor. a is the earlier ACTIVE record, b the later record.
OFFER_FIELDS = """a.fetched<b.fetched and a.page_price>0 and a.page_price=b.page_price
            and a.months_free>0 and a.months_free<a.lease_term
            and abs(a.page_price*(a.lease_term-a.months_free)/a.lease_term-a.net_effective_rent)<=1 supported,
          b.months_free is null and b.lease_term is null and b.net_effective_rent is null lost"""


def audit(db, ads, queue=None):
    entry = resolve(ads)
    spec = entry["models"]["ads.answers"]
    db.read_parquet(str(ads)).create_view("exported")
    db.sql(f"""create temp view answers as select listing_id, response_id,fetched,status,
        outcome, page_price,months_free,lease_term,net_effective_rent from {spec["table"]}""")
    if (
        db.sql("select count(*) from answers").fetchone()[0] != spec["rows"]
        or db.sql("select count(*) from exported").fetchone()[0]
        != entry["ads_file"]["rows"]
    ):
        raise ValueError("snapshot counts do not match catalog")
    # Only IDs with more than one record can contribute. Repeated identical
    # payloads do count as answers, unlike rows in the compact records export.
    db.sql("""create temp table ordered as
        select *,row_number() over(partition by listing_id order by fetched desc,response_id desc) pos
        from answers semi join (select listing_id from answers where outcome='record'
             group by 1 having count(*)>1 and countif(status='ACTIVE')>0) using(listing_id)
        where outcome='record'""")
    db.sql(f"""create temp table pairs as
        with prior as (select * from ordered where pos>1 and status='ACTIVE'
            qualify row_number() over(partition by listing_id order by pos)=1)
        select a.listing_id, a.response_id earlier_id,b.response_id later_id,b.status,
          e.in_rows, (b.response_id,b.status,b.fetched) is distinct from (e.response_id,e.status,e.fetched) mismatch,
          a.pos=2 consecutive,
          date_diff('day',(a.fetched at time zone 'America/New_York')::date,
                  (b.fetched at time zone 'America/New_York')::date) gap_days,
          {OFFER_FIELDS}
        from prior a join ordered b using(listing_id)
        left join exported e on b.listing_id::varchar=e.listing_id where b.pos=1""")
    n, unique, bad = db.sql("""select count(*),count(distinct listing_id),
           countif(mismatch or in_rows is null or earlier_id is null or later_id is null)
           from pairs""").fetchone()
    if bad or unique != n:
        raise ValueError("last successful reply differs from exported ad")
    if queue:
        rows = db.sql("""select listing_id,earlier_id,later_id,status,gap_days,consecutive
            from pairs where supported and lost and in_rows order by listing_id""")
        with queue.open("x") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(rows.columns)
            writer.writerows(rows.fetchall())
    result = db.sql("""select status,in_rows,consecutive,
            case when gap_days<=1 then '0-1' when gap_days<=7 then '2-7' else '8+' end elapsed_days,
            count(*) ads,count(*) filter(supported) stable_offers,count(*) filter(supported and lost) lost_offers
            from pairs group by all order by 1,2,3,4""")
    return dict(
        ads_sha256=entry["ads_file"]["sha256"],
        table=spec["table"],
        pairs=n,
        groups=[dict(zip(result.columns, r, strict=True)) for r in result.fetchall()],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("ads", type=Path)
    parser.add_argument("--queue", type=Path)
    args = parser.parse_args()
    with (
        tempfile.TemporaryDirectory() as temp,
        duckdb.connect(
            config={"memory_limit": "1400MB", "threads": 2, "temp_directory": temp}
        ) as db,
    ):
        state = str(args.state).replace("'", "''")
        db.execute(f"attach '{state}' as pipeline (read_only)")
        print(json.dumps(audit(db, args.ads, args.queue), indent=2))


if __name__ == "__main__":
    main()
