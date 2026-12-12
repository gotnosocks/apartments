"""Audit market membership from the original pipeline export to the private candidate."""

import json
from pathlib import Path
import sys
import tempfile

import duckdb
import pyarrow.compute as pc
import pyarrow.parquet as pq

from rentfrontier.b0data import sha256

HERE = Path(__file__).resolve().parent
HASH = "4ad79c2e62a429b2"


def check_claims(parent, final):
    changed = 0
    opened = 0
    x, y = [pq.ParquetFile(p / "rows.parquet") for p in (parent, final)]
    assert x.schema_arrow.equals(y.schema_arrow)
    cols = ["bed_text", "bed_text_fewer"]
    for a, b in zip(x.iter_batches(), y.iter_batches(), strict=True):
        assert a.drop_columns(cols).equals(b.drop_columns(cols))
        mask = pc.not_equal(a["bed_text_fewer"], b["bed_text_fewer"])
        assert mask.null_count == 0
        outside = pc.invert(mask)
        assert a["bed_text"].filter(outside).equals(b["bed_text"].filter(outside))
        before = a.filter(mask)
        after = b.filter(mask)
        assert before["bed_text"].null_count == len(before)
        assert after["bed_text"].equals(pc.subtract(after["bedrooms"], 0.5))
        if len(after):
            assert pc.all(after["bed_text_fewer"]).as_py()
            assert not pc.any(after["bed_text_more"]).as_py()
            assert not pc.any(after["bed_flex_at"]).as_py()
            opened += pc.sum(after["open"]).as_py()
            changed += len(after)
    return changed, opened


def check(db, root):
    src = root / "frontier/datasets" / f"b0-{HASH}-alldata"
    path = src
    report = {}
    parent = None
    for stage, suffix in [
        ("all", ""),
        ("trim", "-dense"),
        ("region", "-nyc"),
        ("market", "-market"),
        ("bedtext", "-bedtext"),
        ("textflags", "-textflags"),
        ("mbq_filter", "-mbq"),
        ("fractional_beds", "-fractional"),
    ]:
        path = Path(str(path) + suffix)
        m = json.loads((path / "manifest.json").read_text())
        rows = path / "rows.parquet"
        assert m["rows_sha256"] == sha256(rows)
        assert m["rows"] == pq.ParquetFile(rows).metadata.num_rows
        report[stage] = dict(rows=m["rows"], sha256=m["rows_sha256"])
        if parent:
            step = m[stage]
            assert Path(step["source"]).resolve() == parent.resolve()
            assert (
                step.get("source_rows_sha256", step.get("source_rows"))
                == previous["rows_sha256"]
            )
        if "market" in m:
            assert (
                json.loads((path / "inputs.json").read_text()) == m["market"]["inputs"]
            )
        if stage == "fractional_beds":
            n, opened = check_claims(parent, path)
            assert n == step["ads"]
            report[stage].update(changed=n, changed_open=opened)
        parent, previous = path, m
    cat = json.loads((root / "pipeline/datasets/catalog.ndjson").read_text())
    assert len(m["price_tables"]) == 3
    for k, v in m["price_tables"].items():
        assert v == cat["models"][k]["table"]
    for k, key in (("rows", "rows"), ("ads", "ads_file"), ("records", "records")):
        d = m["build"][k]
        assert sha256(Path(d["path"])) == d["sha256"] == cat[key]["sha256"]
    for name, p in {
        "original": m["build"]["rows"]["path"],
        "ads": m["build"]["ads"]["path"],
        "base": src / "rows.parquet",
        "final": path / "rows.parquet",
        "registry": m["mbq_filter"]["registry"],
    }.items():
        db.read_parquet(str(p)).create_view(name)
    # Verify the baseline before any calendar, geography or eligibility masks.
    assert (
        db.sql("""select count(*) from original a full join base b using(listing_id)
        where a.listing_id is null or b.listing_id is null or
        (a.building,a.split_unit,a.price_at,a.latest_ask,a.bedrooms,a.full_baths,a.half_baths)
        is distinct from (b.building,b.unit_id,b.price_at,b.latest_ask,b.bedrooms,b.full_baths,b.half_baths)""").fetchone()[
            0
        ]
        == 0
    )
    start = m["trim"]["dense_start"]
    # Independently derive membership from the calendar, NYC lot and ad status.
    db.sql(f"""create temp table expected as select b.listing_id, a.status, b.latest_day,
       a.status in ('ACTIVE','TEMPORARILY_OFF_MARKET') as is_open
       from base b join registry r using(building) join ads a using(listing_id)
       where b.latest_day >= date '{start}' and substr(r.bbl,1,1) in ('1','3','4') and a.status<>'DRAFT'""")
    day = m["market"]["scoring_day"]
    assert (
        db.sql(f"""select count(*) from expected e full join final f using(listing_id)
       where e.listing_id is null or f.listing_id is null
       or (e.status,e.is_open,e.latest_day,if(e.is_open,date '{day}',e.latest_day)) is distinct from
          (f.status,f.open,f.final_day,f.latest_day)""").fetchone()[0]
        == 0
    )
    assert (
        db.sql("select count(distinct listing_id) from final").fetchone()[0]
        == m["rows"]
    )
    statuses = dict(
        db.sql("select status,count(*) from final group by status").fetchall()
    )
    assert statuses == m["market"]["status"]
    assert (
        sum(statuses[k] for k in ("ACTIVE", "TEMPORARILY_OFF_MARKET"))
        == m["market"]["open"]
    )
    report["sample"] = dict(
        statuses=statuses, open=m["market"]["open"], day=day, start=start
    )
    return report


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config={
                "memory_limit": "2300MB",
                "threads": 2,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
                "TimeZone": "UTC",
            }
        ) as db,
    ):
        report = check(db, Path(sys.argv[1]))
        print(json.dumps(report, indent=2, sort_keys=True))
