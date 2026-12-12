"""Exit observation accounting must distinguish censoring from recapture."""

import csv
import hashlib
import json
from pathlib import Path

import duckdb
import pytest


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "ops/pipeline"))
    import closure_followup

    ads = tmp_path / "ads.parquet"
    table = "pipeline.sqlmesh__ads.ads__answers__123"
    with duckdb.connect() as db:
        db.sql("attach ':memory:' as pipeline")
        db.sql("create schema pipeline.sqlmesh__ads")
        db.sql(f"""create table {table} as
            select listing_id, row_number() over() response_id,
               timestamptz '2026-03-01 12:00:00+00'+ hours * interval 1 hour fetched,
               if(status is null,'missing','record') outcome,status,hash(status,revision) record_sha256
            from (values
              (1,0,'ACTIVE',1),(1,1,'RENTED',2),(1,2,null,3),(1,3,'ACTIVE',1),(1,4,'RENTED',4),
              (2,0,'RENTED',1),(2,1,'ACTIVE',2),(2,2,'DELISTED',3),(2,8,null,4),
              (3,0,'ACTIVE',1),(3,1,'NO_LONGER_AVAILABLE',2),(3,4,'NO_LONGER_AVAILABLE',2),
              (4,0,'ACTIVE',1),(4,1,'RENTED',2),(4,1,'ACTIVE',1),
              (5,0,'ACTIVE',1),(5,0,'RENTED',2),
              (6,0,'ACTIVE',1),(6,1,'DELISTED',2),(6,4,'DELISTED',3),
              (7,0,'ACTIVE',1),(7,216,'RENTED',2),
              (8,0,'ACTIVE',1),(8,24,'RENTED',2),(8,192,'ACTIVE',3),
              (9,0,'ACTIVE',1),(9,192,'RENTED',2),(9,361,'ACTIVE',3),
              (10,0,'ACTIVE',1),(10,1,'TEMPORARILY_OFF_MARKET',2),
              (11,0,'RENTED',1),(12,0,null,1))
               t(listing_id,hours,status,revision)""")
        db.sql(f"""copy (select listing_id::varchar listing_id,response_id,status,fetched,
           listing_id<>9 in_rows from {table} where outcome='record'
           qualify row_number() over(partition by listing_id order by fetched desc,response_id desc)=1)
           to '{ads}' (format parquet)""")
        market = "pipeline.sqlmesh__ads.ads__market__123"
        db.sql(f"""create table {market} as select listing_id,status,
             if(listing_id='8',1,2) active_spans from '{ads}'""")
        n = db.sql(f"select count(*) from {table}").fetchone()[0]
        entry = dict(
            ads_file=dict(sha256=hashlib.sha256(ads.read_bytes()).hexdigest()),
            models={
                "ads.answers": dict(table=table, rows=n),
                "ads.market": dict(table=market, rows=11),
            },
        )
        (tmp_path / "catalog.ndjson").write_text(json.dumps(entry) + "\n")
        yield db, ads, table, closure_followup.audit


def test_first_terminal_after_active_and_strict_time(source):
    db, ads, _, audit = source
    stats = audit(db, ads)
    assert stats["listings"] == sum(r["ads"] for r in stats["groups"]) == 8
    assert db.sql("select listing_id,evidence from followup order by 1").fetchall() == [
        (1, "active_again"),
        (2, "missing_only"),
        (3, "repeat_only"),
        (4, "tied_exit"),
        (6, "other_record"),
        (7, "no_followup"),
        (8, "active_again"),
        (9, "active_again"),
    ]
    assert sum(g["active_by_week"] for g in stats["groups"]) == 2
    assert {g["elapsed_days"] for g in stats["groups"]} == {"0-6", "7-13", "14+"}


def test_missing_record_digest_aborts(source):
    db, ads, table, audit = source
    db.sql(f"update {table} set record_sha256=null where listing_id=2")
    with pytest.raises(ValueError, match="invalid answer archive"):
        audit(db, ads)


def test_private_queue_keeps_witnesses_even_after_later_exit(source, tmp_path):
    db, ads, table, audit = source
    queue = tmp_path / "returns.csv"
    audit(db, ads, queue)
    with queue.open() as f:
        rows = list(csv.DictReader(f))
    assert [
        (r["listing_id"], r["latest_status"], r["active_spans"], r["in_rows"])
        for r in rows
    ] == [
        ("1", "RENTED", "2", "True"),
        ("8", "ACTIVE", "1", "True"),
        ("9", "ACTIVE", "2", "False"),
    ]
    for row in rows:
        assert all("price" not in k and "rent" not in k for k in row)
        expected = [row[k] for k in ("prior_id", "exit_id", "back_id")]
        actual = db.execute(
            f"""select response_id::varchar,status from {table}
            where listing_id=? and outcome='record' order by fetched limit 3""",
            [row["listing_id"]],
        ).fetchall()
        assert actual == list(
            zip(expected, ["ACTIVE", "RENTED", "ACTIVE"], strict=True)
        )


@pytest.mark.parametrize(
    "change",
    [
        "update pipeline.sqlmesh__ads.ads__market__123 set status='X' where listing_id='1'",
        "update pipeline.sqlmesh__ads.ads__answers__123 set response_id=999 where listing_id=8 and status='ACTIVE' and fetched > timestamptz '2026-03-02 12:00:00+00'",
        "update pipeline.sqlmesh__ads.ads__answers__123 set fetched=fetched-interval 1 hour where listing_id=1 and record_sha256=hash('RENTED',4)",
        "delete from pipeline.sqlmesh__ads.ads__market__123 where listing_id='1'",
    ],
)
def test_witness_ambiguity_stops_before_writing_queue(source, tmp_path, change):
    db, ads, _, audit = source
    db.sql(change)
    queue = tmp_path / "returns.csv"
    with pytest.raises(ValueError, match="ambiguous return|market count"):
        audit(db, ads, queue)
    assert not queue.exists()
