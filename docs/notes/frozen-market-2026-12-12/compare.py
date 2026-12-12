"""Compare the shipped calendar rule with six historical market snapshots."""

import csv
from datetime import date
import json
from pathlib import Path
import sys
import tempfile

import duckdb

from rentfrontier.b0data import sha256

HERE = Path(__file__).resolve().parent
HISTORY = Path("/data1/apartments/frontier/datasets")
SNAPSHOTS = ("ddd2fe8", "c1761f1", "4f487ef", "6187fa6", "dc38d9c", "46c28a7")


def earlier(prefix):
    (src,) = HISTORY.glob(f"b0-{prefix}*-alldata-dense-nyc-market")
    return src


def read(db, path, name, backtest):
    m = json.loads((path / "manifest.json").read_text())
    rows = path / "rows.parquet"
    assert m["market"]["backtest"] is backtest and m["rows_sha256"] == sha256(rows)
    db.read_parquet(str(rows)).create_view(name, replace=True)
    n, ids, opened = db.sql(
        f"select count(*),count(distinct listing_id),countif(open) from {name}"
    ).fetchone()
    assert n == ids == m["rows"] and opened == m["market"]["open"]
    return m["market"]


def compare(db, base, prefix, later):
    m = read(db, earlier(prefix), "prior", False)
    day = date.fromisoformat(m["scoring_day"])
    b = read(db, base / day.isoformat(), "replay", True)
    assert (
        b["scoring_day"] == str(day)
        and b["ads_sha256"] == later["ads_sha256"]
        and b["source_rows_sha256"] == later["source_rows_sha256"]
    )
    db.sql(f"""create or replace temp table changes as
        select coalesce(p.listing_id,r.listing_id) listing_id,
        case when p.listing_id is null then 'absent' when p.open then 'open' else 'train' end frozen,
        case when r.listing_id is null then 'aside_or_absent' when r.open then 'open' else 'train' end reconstructed,
        p.status old_status, r.status new_status,
        (p.building,p.bedrooms,p.full_baths,p.half_baths) is distinct from
        (r.building,r.bedrooms,r.full_baths,r.half_baths) as layout,
        p.latest_ask != r.latest_ask as ask,
        date '{day}' - greatest(r.off_day,r.final_day) as lag_days
        from prior p full join replay r using(listing_id)""")
    total = db.sql("""select frozen,reconstructed,count(*) ads,
        countif(ask) ask_changes,
        countif(layout and frozen!='absent' and reconstructed!='aside_or_absent') layout_or_building_changes,
        countif(lag_days>1) proxy_older_than_day_before
        from changes group by all order by 1,2""")
    records = [dict(day=day, **row) for row in total.to_arrow_table().to_pylist()]
    assert sum(x["ads"] for x in records if x["frozen"] == "open") == m["open"]
    assert sum(x["ads"] for x in records if x["reconstructed"] == "open") == b["open"]
    db.sql(
        "create or replace temp table focus as select * from changes where frozen='open' or reconstructed='open'"
    )
    q = db.sql("""select frozen,reconstructed,old_status,coalesce(new_status,l.status) follow_status,
        count(*) ads,countif(f.ask) ask_changes,
        countif(lag_days>1) proxy_older_than_day_before
        from focus f left join later l using(listing_id)
        group by all order by 1,2,3,4""")
    statuses = [dict(day=day, **row) for row in q.to_arrow_table().to_pylist()]
    print(
        day,
        m["open"],
        b["open"],
        [r["ads"] for r in records if r["frozen"] == "open"],
        flush=True,
    )
    return records, statuses


def run(base):
    counts, statuses = [], []
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config={
                "memory_limit": "1800MB",
                "threads": 2,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            }
        ) as db,
    ):
        later = read(db, base / "market", "later", False)
        for prefix in SNAPSHOTS:
            a, b = compare(db, base, prefix, later)
            counts.extend(a)
            statuses.extend(b)
    for name, rows in [("membership", counts), ("status", statuses)]:
        with (HERE / f"{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
