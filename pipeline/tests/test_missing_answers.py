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


def test_offer_changes_use_distinct_replies_without_repricing(
    snapshot, tmp_path, monkeypatch
):
    # The offer monitor and missing-reply audit resolve the same frozen catalog.
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "ops/pipeline"))
    import offer_changes

    db, ads, entry = snapshot
    table = entry["models"]["ads.answers"]["table"]
    for field in ("page_price", "months_free", "lease_term", "net_effective_rent"):
        db.execute(f"alter table {table} add column {field} double")
    db.execute(f"update {table} set page_price=2400")
    db.execute(
        f"update {table} set months_free=1,lease_term=12,net_effective_rent=2200 where response_id=10"
    )
    # Ignore the later missing reply. Repeated responses with the same ad
    # status and price are still independent evidence of the latest terms.
    q = tmp_path / "offers.csv"
    result = offer_changes.audit(db, ads, q)
    assert result["pairs"] == 1
    assert result["groups"] == [
        dict(
            status="ACTIVE",
            in_rows=True,
            consecutive=True,
            elapsed_days="2-7",
            ads=1,
            stable_offers=1,
            lost_offers=1,
        )
    ]
    assert list(csv.DictReader(q.open())) == [
        dict(
            listing_id="1",
            earlier_id="10",
            later_id="13",
            status="ACTIVE",
            gap_days="7",
            consecutive="True",
        )
    ]


@pytest.mark.parametrize(
    ("update", "offers"),
    [
        ("page_price=2399 where response_id=13", 0),
        ("months_free=12 where response_id=10", 0),
        ("net_effective_rent=2220 where response_id=10", 0),
        ("lease_term=12 where response_id=13", 1),
    ],
)
def test_offer_audit_abstains_on_unmatched_terms(
    snapshot, tmp_path, monkeypatch, update, offers
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "ops/pipeline"))
    import offer_changes

    db, ads, entry = snapshot
    table = entry["models"]["ads.answers"]["table"]
    db.execute(f"""create or replace table {table} as select *,
        2400 page_price,if(response_id=10,1,null) months_free,
        if(response_id=10,12,null) lease_term,if(response_id=10,2200,null) net_effective_rent from {table}""")
    db.execute(f"update {table} set {update}")
    q = tmp_path / "offers.csv"
    result = offer_changes.audit(db, ads, q)
    assert result["groups"][0]["stable_offers"] == offers
    assert result["groups"][0]["lost_offers"] == 0
    assert list(csv.DictReader(q.open())) == []
