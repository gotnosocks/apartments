"""Recover successive active quotations without imputing when the owner changed a term."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .ending import provenance
from .evaluate import dump
from .prepare import ROOT, SNAPSHOT, WORK, manifest, verify


def extract(work: Path, root: Path) -> dict:
    provenance(work)
    src = manifest(root, SNAPSHOT)["records"]
    verify(root / src["path"], src["sha256"])
    dest = work / "quotes.parquet"
    with (
        TemporaryDirectory(dir=work) as tmp,
        duckdb.connect(
            config={
                "threads": 1,
                "memory_limit": "880MB",
                "temp_directory": tmp,
                "preserve_insertion_order": False,
                "TimeZone": "UTC",
            }
        ) as db,
    ):
        db.read_parquet(str(root / src["path"])).create_view("raw")
        db.read_parquet(str(work / "panel.parquet")).create_view("p")
        db.sql("""create temp table repeated as select listing_id from raw where listing_type='rental'
             group by 1 having count(*)>1""")
        db.sql("""create temp table capture as
           with src as (
             select listing_id::bigint listing_id, collected_at as first_seen,
              last_collected_at as seen_until,response_id,
              json_extract_string(raw_listing_json,['$.status','$.pricing.price','$.pricing.monthsFree',
                  '$.pricing.leaseTermMonths','$.pricing.netEffectiveRent','$.onMarketAt']) as fields
             from raw semi join repeated using(listing_id) where listing_type='rental'
           )
           select listing_id,first_seen,seen_until,response_id,fields[1] as status,
              try_cast(fields[2] as double) as price,try_cast(fields[3] as double) as waiver,
              try_cast(fields[4] as double) as term,try_cast(fields[5] as double) as displayed_net,
              try_cast(fields[6] as date) as posted
           from src""")
        db.execute(
            """copy (
             select p.listing_id,p.bid,p.uid,p.area,p.boro,p.beds,p.day,
             first_seen, seen_until, timezone('America/New_York',to_timestamp(first_seen))::date as first_date,
             timezone('America/New_York',to_timestamp(seen_until))::date as last_date,
             c.status,c.price,c.waiver,c.term,c.displayed_net,c.posted,
             row_number() over(partition by p.listing_id order by first_seen,response_id) as obs
             from p join capture c using(listing_id) order by listing_id,obs
           ) to ? (format parquet, compression zstd)""",
            [str(dest)],
        )
        db.read_parquet(str(dest)).create_view("x")
        n, records, begin, end, invalid = (
            db.sql("""select count(distinct listing_id),count(*),min(first_date),max(last_date),
          countif(seen_until<first_seen or seen_until is null or first_seen is null) from x""").fetchone()
        )
        if not n or invalid:
            raise ValueError("Invalid capture calendar")
        result = dict(
            all_repeats=int(db.sql("select count(*) from repeated").fetchone()[0]),
            ads=n,
            records=records,
            status=dict(
                db.sql(
                    "select coalesce(status,'missing'),count(*) from x group by 1 order by 1"
                ).fetchall()
            ),
            first=str(begin),
            last=str(end),
            sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        )
    dump(work / "captures.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(extract(args.work, args.root))
