"""Rebuild B0 for the direct restorations and existing controls from the same sites."""

import argparse
import json
import os
from pathlib import Path

import duckdb
from rentfrontier import b0data, b0bedtext, b0fractional, b0textflags, market
from census import DATA, FILES, OUT

BASE = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-clock-split-1212"
)
PIN = "2d2eb47afcfa22e018da2af202d908569cc0211667b5cfa998ee9fece641db32"
DB = dict(threads=2, memory_limit="2000MB", preserve_insertion_order=False)
STATE = "state/pipeline.duckdb"
KEYS = ("page", "unit_id", "relist_unit", "label_unit", "split_unit")


def subset(c, work, dest):
    # Restrict the catalog to the study sites before the expensive description
    # projection. The state still contains all buildings and their full histories.
    root = work / "datasets"
    original = json.loads((BASE / "manifest.json").read_text())
    assert b0data.sha256(BASE / "rows.parquet") == PIN == original["rows_sha256"]
    line = b0data.pick_build(root)
    assert line["records"]["sha256"] == original["build"]["records"]["sha256"]
    assert original["build"]["rows"]["path"] == str(
        DATA / f"rows-{FILES['fit'][0]}.parquet"
    )
    dest.mkdir()
    c.sql("set timezone='UTC'")
    c.sql(f"set temp_directory='{work}/project-spill'")
    c.sql(f"attach '{work / STATE}' as pipeline (read_only)")
    c.sql(f"""create temp table study as select r.listing_id, r.building from
        '{root / line["rows"]["path"]}' r semi join '{OUT}/undo-fit-*.parquet' using(listing_id)
        semi join (select listing_id from '{OUT}/changes-fit.parquet' where kind='added') using(listing_id)
        semi join (select distinct building from '{BASE}/rows.parquet') using(building)""")
    # Keep a reproducible control in each building and up to four more to
    # check the text projection, status and dating paths against December 5.
    c.sql(f"""create temp table checks as select listing_id from '{BASE}/rows.parquet'
        semi join study using(building) anti join '{OUT}/changes-fit.parquet' using(listing_id)
        where not open qualify row_number() over(partition by building order by md5(listing_id))<=5""")
    c.sql(
        """create temp table selected as select listing_id from study union all select listing_id from checks"""
    )
    c.sql(f"""copy (select s.listing_id, s.building, coalesce(l.live / k.asking_rent between 0.5 and 2,true)
              and coalesce(l.digit_page / k.asking_rent between 0.5 and 2,true) as simple
            from study s join pipeline.analysis.latest_change l using(listing_id)
            join pipeline.analysis.kept k using(listing_id) order by s.listing_id)
            to '{dest}/study.parquet' (format parquet)""")
    print(
        "study, controls",
        c.sql("select count(*),(select count(*) from checks) from study").fetchone(),
        flush=True,
    )
    for kind, key in b0data.KINDS.items():
        source = root / line[key]["path"]
        path = dest / f"{kind}.parquet"
        # Preserve original record order for ties of capture timestamps.
        c.sql("set preserve_insertion_order=true")
        c.sql(f"""copy (select * from '{source}' where listing_id::varchar in
                (select listing_id from selected)) to '{path}' (format parquet,compression zstd)""")
        count = c.sql(f"select count(*) from '{path}'").fetchone()[0]
        print(kind, count, flush=True)
        line[key] = dict(path=path.name, rows=count, sha256=b0data.sha256(path))
    (dest / "catalog.ndjson").write_text(json.dumps(line) + "\n")


def project(work, dest):
    os.environ["FRONTIER_TEXT_CACHE_DIR"] = "off"
    os.environ["B0DATA_MEMORY"] = "2500MB"
    os.environ["TMPDIR"] = str(work / "tmp")
    dest.mkdir()
    source = dest / "subset"
    with duckdb.connect(config=DB) as c:
        subset(c, work, source)
    b0data.build(dest / "all", work / STATE, catalog=source)
    market.with_status(dest / "all", dest / "market", source / "ads.parquet")
    b0bedtext.bedtext(dest / "market", dest / "beds")
    b0textflags.textflags(dest / "beds", dest / "flags")
    b0fractional.build(dest / "flags", dest / "model")
    verify(dest)


def verify(dest):
    source = dest / "subset"
    with duckdb.connect(config=DB) as c:
        c.sql("set timezone='UTC'")
        query = f"""with projected as (
                select x.* from '{dest}/model/rows.parquet' x
                anti join '{source}/study.parquet' using(listing_id)),
             control as (select y.* exclude (carried_heldout) from '{BASE}/rows.parquet' y
                semi join '{source}/rows.parquet' using(listing_id))
          select count(*),countif(p is distinct from b)
            from projected p full join control b using(listing_id)"""
        n, changed = c.sql(query).fetchone()
        print("controls", n, "differences", changed, flush=True)
        assert n >= 1000 and changed == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    project(args.work.resolve(), args.dest.resolve())
