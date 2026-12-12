"""Compare final retained gross price events with the end of the active spell."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import duckdb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "ops/pipeline"))
from exit_revisions import bind, extract as events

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
    bind(db, m)


def extract(db):
    events(db)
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
