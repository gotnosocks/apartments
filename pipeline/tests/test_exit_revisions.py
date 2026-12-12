"""A near-exit price is review evidence only if the retained event is unambiguous."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import duckdb
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "ops/pipeline"))
import exit_revisions as revisions


@pytest.fixture
def data(tmp_path, request):
    # By default the exit is 00:00:30 in New York. A 60-second edit is on the preceding date.
    exit_time = getattr(request, "param", "2026-01-11 05:00:30+00")
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("attach ':memory:' as pipeline")
        db.execute("create schema pipeline.sqlmesh__ads")
        db.execute(f"""create table src as select i::varchar listing_id,
           timestamptz '{exit_time}' closed,
           closed-lag_s*interval 1 second edit,
           closed+interval 1 day fetched, i response_id, 'RENTED' status
           from (values (1,60),(2,61),(3,0),(4,-1),(5,5),(6,10),(7,3),(8,4),(9,2),(10,1)) t(i,lag_s)""")
        rows = tmp_path / "rows.parquet"
        ads = tmp_path / "ads.parquet"
        db.sql(f"""copy (select listing_id,if(response_id=6,2700,3000) latest_gross,3000 latest_ask from src)
                 to '{rows}' (format parquet)""")
        db.sql(f"""copy (select listing_id, response_id, fetched,status,true in_rows from src)
                 to '{ads}' (format parquet)""")

        def info(path):
            return dict(
                path=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                rows=10,
            )

        m = dict(models={}, rows=info(rows), ads_file=info(ads))

        def table(name, query):
            t = f"pipeline.sqlmesh__ads.ads__{name}__17"
            db.sql(f"create table {t} as {query}")
            m["models"]["ads." + name] = dict(
                table=t, rows=db.sql(f"select count(*) from {t}").fetchone()[0]
            )

        table("latest_record", "select listing_id,fetched,response_id from src")
        table("answers", "from src")
        table(
            "market",
            """select listing_id,status,status ending,(closed at time zone 'America/New_York')::date off_day,
            if(response_id=5,2,1) active_spans,null::double rented_price from src""",
        )
        table(
            "answer_events",
            """select listing_id,fetched last_seen,source,kind,t as "at",
            (t at time zone 'America/New_York')::date as day,price,idx list_index
            from src, lateral (values
            ('status','ACTIVE',closed-interval 5 day,null,1),
            ('status','RENTED',closed,null,2),
            ('status','DELISTED',closed,null,3),
            ('price','PRICE',closed-interval 4 day,if(response_id=3,3100,2500),1),
            ('price','PRICE',closed-interval 2 day,0,2),
            ('price','PRICE',closed-interval 1 day,10000,3),
            ('price','PRICE',edit,3000,4),
            ('price','PRICE',edit,3200,5),
            ('price','PRICE',closed-interval 4 day,2400,6)
            ) t(source,kind,t,price,idx)
            where (kind<>'DELISTED' or response_id=7)
              and (idx<>5 or response_id=8) and (idx<>6 or response_id=9)""",
        )
        table(
            "kept_changes",
            """select listing_id,
            row_number() over(partition by listing_id order by "at",list_index) n,day,price
            from pipeline.sqlmesh__ads.ads__answer_events__17 where source='price' and price<>0
            qualify price not in (10000,3200,2400) and (listing_id<>'10' or n=1)""",
        )
        (tmp_path / "catalog.ndjson").write_text(json.dumps(m) + "\n")
        yield db, rows


def test_timing_does_not_depend_on_server_zone_or_filtering(data, tmp_path):
    db, rows = data
    db.execute("set timezone='Asia/Tokyo'")
    queue = tmp_path / "queue.csv"
    summary = revisions.audit(db, rows, queue)
    assert sum(x["ads"] for x in summary["groups"]) == 10
    assert summary["queued"] == 2
    with queue.open() as f:
        result = list(csv.DictReader(f))
    assert [(r["listing_id"], r["timing"], r["revision"]) for r in result] == [
        ("1", "prior_day", "raise"),
        ("3", "at_exit", "cut"),
    ]
    assert all("price" not in k for k in result[0])


@pytest.mark.parametrize(
    "sql,reason",
    [
        ("delete from pipeline.sqlmesh__ads.ads__market__17", "count"),
        (
            "update pipeline.sqlmesh__ads.ads__latest_record__17 set response_id=-1",
            "latest answer",
        ),
        (
            "update pipeline.sqlmesh__ads.ads__kept_changes__17 set n=100 where n=3",
            "event history",
        ),
    ],
)
def test_source_drift_aborts_before_queue(data, tmp_path, sql, reason):
    db, rows = data
    db.sql(sql)
    queue = tmp_path / "queue.csv"
    with pytest.raises(ValueError, match=reason):
        revisions.audit(db, rows, queue)
    assert not queue.exists()


@pytest.mark.parametrize(
    "data", ["2026-03-08 07:00:30+00", "2026-11-01 06:00:30+00"], indirect=True
)
def test_exit_minute_across_clock_change(data, tmp_path):
    db, rows = data
    db.sql("set timezone='America/New_York'")
    queue = tmp_path / "queue.csv"
    revisions.audit(db, rows, queue)
    with queue.open() as f:
        queued = {r["listing_id"]: r for r in csv.DictReader(f)}
    assert float(queued["1"]["seconds_to_exit"]) == 60
    assert "2" not in queued
