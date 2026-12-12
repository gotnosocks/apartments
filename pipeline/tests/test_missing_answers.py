"""Availability is separate from the status on an ad's last successful fetch."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import duckdb
import pytest

spec = importlib.util.spec_from_file_location(
    "missing_answers", Path(__file__).parents[2] / "ops/pipeline/missing_answers.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.fixture
def snapshot(tmp_path):
    with duckdb.connect() as db:
        db.execute("attach ':memory:' as pipeline")
        db.execute("create schema pipeline.sqlmesh__ads")
        table = "pipeline.sqlmesh__ads.ads__answers__17"
        db.execute(f"""create table {table} as
            select listing_id,response_id, timestamptz '2026-01-01 00:00:00+00' + d*interval 1 day fetched,
            if(status is null,'missing','record') outcome,status
            from (values
              (1,10,0,'ACTIVE'),(1,11,1,null),(1,12,7,null),
              (1,13,7,'ACTIVE'),(1,14,7,null),(1,15,13,null),
              (2,20,0,'ACTIVE'),(2,21,7,null),(2,22,7,null),
              (3,30,0,'RENTED'),(3,31,2,null),(3,32,7,null),
              (4,40,1,null),(4,41,2,'ACTIVE'),(5,50,1,null),
              (6,60,0,'ACTIVE')) t(listing_id,response_id,d,status)""")
        ads = tmp_path / "ads.parquet"
        db.execute(f"""copy (select listing_id::varchar listing_id,response_id,fetched,status,listing_id<>3 in_rows
                from {table} where outcome='record'
                qualify row_number() over(partition by listing_id order by fetched desc,response_id desc)=1)
                to '{ads}' (format parquet)""")
        entry = {
            "models": {"ads.answers": {"table": table, "rows": 16}},
            "ads_file": {
                "rows": 5,
                "sha256": hashlib.sha256(ads.read_bytes()).hexdigest(),
            },
        }
        (tmp_path / "catalog.ndjson").write_text(json.dumps(entry) + "\n")
        yield db, ads, entry


def test_recovery_resets_gap_and_same_day_misses_count_once(snapshot, tmp_path):
    db, ads, entry = snapshot
    q = tmp_path / "review.csv"
    assert audit.resolve(ads) == entry
    out = audit.audit(db, ads, entry, q)
    assert out["no_prior"] == {"ids": 2, "later_record": 1, "replies": 2}
    assert out["gaps"] == [
        {
            "status": "ACTIVE",
            "gaps": 3,
            "returned": 1,
            "repeated": 1,
            "repeated_returned": 1,
        },
        {
            "status": "RENTED",
            "gaps": 1,
            "returned": 0,
            "repeated": 1,
            "repeated_returned": 0,
        },
    ]
    with q.open() as f:
        rows = list(csv.DictReader(f))
    assert [
        (r["listing_id"], r["response_id"], r["missing_days"], r["review"])
        for r in rows
    ] == [
        ("1", "13", "2", "False"),
        ("2", "20", "1", "False"),
        ("3", "30", "2", "True"),
    ]
    assert rows[0]["age_at_last_miss"] == "6"
    assert rows[-1]["in_rows"] == "False"


def test_rejects_wrong_last_record(snapshot):
    db, ads, entry = snapshot
    db.execute(
        "update pipeline.sqlmesh__ads.ads__answers__17 set response_id=500 where response_id=20"
    )
    with pytest.raises(ValueError, match="last record"):
        audit.audit(db, ads, entry)


def test_rejects_ambiguous_or_changed_export(snapshot):
    _, ads, entry = snapshot
    entry["models"]["ads.answers"]["table"] += "9"
    with (ads.parent / "catalog.ndjson").open("a") as f:
        f.write(json.dumps(entry) + "\n")
    with pytest.raises(ValueError, match="got 2"):
        audit.resolve(ads)
    ads.write_bytes(b"changed")
    with pytest.raises(ValueError, match="got 0"):
        audit.resolve(ads)
