"""Compare responses across the complete collection of local pipeline catalogs."""

import csv
import hashlib
import json
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
DATA = Path("/data1/apartments/pipeline/datasets")


def audit(db, root):
    prev_day = None
    seen = set()
    db.sql("create temp table preceding(listing_id varchar,response_id bigint)")
    for line in (root / "catalog.ndjson").read_text().splitlines():
        m = json.loads(line)
        ads = m.get("ads_file")
        if not ads or ads["sha256"] in seen:
            continue
        seen.add(ads["sha256"])
        path = root / ads["path"]
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == ads["sha256"]
        db.read_parquet(str(path)).create_view("ads", replace=True)
        total, day = db.sql(
            """select count(*),cast(max(fetched) at time zone 'America/New_York' as date) from ads"""
        ).fetchone()
        assert total == ads["rows"]
        db.sql(f"""create or replace temp table selected as
               select listing_id,response_id,status,in_rows,
                    date '{day}' - cast(fetched at time zone 'America/New_York' as date) as days
               from ads where status in ('ACTIVE','TEMPORARILY_OFF_MARKET')""")
        assert db.sql(
            "select count(*)=count(distinct listing_id) from selected"
        ).fetchone()[0]
        rows = (
            db.sql("""select status,in_rows,count(*) as ads,countif(days<=1) as recent,
               countif(days>=7) as week_old,countif(days is null) as missing,
               countif(p.listing_id is not null) as previously_active,
               countif(s.response_id=p.response_id) as retained_response
               from selected s left join preceding p using(listing_id)
               group by all order by 1,2""")
            .to_arrow_table()
            .to_pylist()
        )
        prev, updated, same, missing = db.sql("""select count(*),
                countif(p.response_id<>a.response_id),countif(p.response_id=a.response_id),
                countif(a.listing_id is null) from preceding p left join ads a using(listing_id)""").fetchone()
        assert (updated or 0) + (same or 0) + (missing or 0) == prev
        print(day, ads["path"][:11], total, prev, updated, same, flush=True)
        for row in rows:
            yield dict(
                hash=ads["sha256"][:16],
                built=m["built"],
                day=day,
                advanced=bool(prev_day and day > prev_day),
                previous_eligible_active=prev,
                fresh_response=updated or 0,
                same_response=same or 0,
                absent=missing or 0,
                **{k: 0 if v is None else v for k, v in row.items()},
            )
        db.sql(
            "create or replace temp table preceding as select listing_id,response_id from selected where in_rows and status='ACTIVE'"
        )
        prev_day = day


if __name__ == "__main__":
    with duckdb.connect(config={"memory_limit": "600MB", "threads": 1}) as db:
        rows = list(audit(db, DATA))
    with (HERE / "exports.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
