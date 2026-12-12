"""Produce a local membership experiment. Never write an export catalog entry."""

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import sys
import tempfile

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "ops/pipeline"))
from row_changes import resolve, attach, digest

OLD = Path("/data1/apartments/pipeline/datasets/rows-909cb2223723d2e6.parquet")
NEW = Path("output/quality-candidate/rows-4ad79c2e62a429b2.parquet")
DECISIONS = Path("output/guard/verified.ndjson")
KEYS = ("page", "unit_id", "relist_unit", "label_unit", "split_unit")


def inputs(db, old=OLD, new=NEW):
    before, after = map(resolve, (old, new))
    for side, build in zip(("old", "new"), (before, after)):
        attach(db, side, build)
    assert before[2]["records"]["sha256"] == after[2]["records"]["sha256"]
    assert before[2]["city"]["files"] == after[2]["city"]["files"]
    for field in ("ads", "buildings", "label_rule", "stale_days"):
        assert before[2][field] == after[2][field], field
    pin = digest(DECISIONS)
    assert pin == "81592f44d8bfc90a618a62cecda61a1edc31409b68f1f560b451c3c2a165d725"
    entries = [json.loads(s) for s in DECISIONS.read_text().splitlines()]
    drop = {r["listing_id"] for r in entries if r["change"] == "exclude"}
    assert len(entries) == len(drop) == 325
    db.register("removed", pa.table({"listing_id": sorted(drop)}))
    assert (
        db.sql("""select count(*),countif(b.listing_id is not null)
        from removed join old_rows a using(listing_id) left join new_rows b using(listing_id)""").fetchone()
        == (325, 0)
    )
    return drop, dict(
        old=before[2]["rows"]["sha256"], new=after[2]["rows"]["sha256"], exclusions=pin
    )


def component_screen(db, *, original=True):
    # Union each changed listing's old and new keys. Propagation must
    # include unchanged rows which can bridge two different key types.
    db.sql("""create temp table additions as
       select n.listing_id,n.building,b.status,
          coalesce(a.furnished and not coalesce(b.furnished,false)
            and a.exclusion_reasons=['excluded_furnished'] and len(a.identity_reasons)=0
            and a.response_id=b.response_id and a.building=b.building,false) direct
       from (from new_rows anti join old_rows using(listing_id)) n
       join old_ads a using(listing_id) join new_ads b using(listing_id)""")
    total, direct = db.sql("select count(*),countif(direct) from additions").fetchone()
    if original:
        assert (total, direct) == (8485, 8484)
    keys = ",".join(KEYS)
    for side in ["old", "new"]:
        db.sql(f"""create temp table {side}_links as select listing_id,building,{keys}
                from {side}_rows semi join additions using(building)""")
        assert not db.sql(f"""select count(*) from {side}_links
               where {" or ".join(f"{k} is null or {k}=''" for k in KEYS)}""").fetchone()[
            0
        ]
    db.sql(f"""create temp table blocked as
         select a.listing_id from old_links a left join new_links b using(listing_id)
          where b.listing_id is null or a.building is distinct from b.building or
            {" or ".join(f"a.{k} is distinct from b.{k}" for k in KEYS)}
         union select listing_id from additions where not direct""")
    db.sql(f"""create temp table links as
        select listing_id,building,unnest([{keys}]) as ident,unnest([1,2,3,4,5]) as field
        from (from old_links union from new_links)""")
    counts = []
    while True:
        count = db.execute("""insert into blocked
           select distinct listing_id from links semi join
             (select building,field,ident from links semi join blocked using(listing_id))
               using(building,field,ident) anti join blocked using(listing_id)""").fetchone()[
            0
        ]
        if not count:
            break
        counts.append(count)
    db.sql(
        """create temp table admitted as from additions anti join blocked using(listing_id)"""
    )
    added = (
        db.sql("select listing_id from admitted order by 1")
        .fetchnumpy()["listing_id"]
        .tolist()
    )
    assert len(added) == len(set(added)) > 0
    return added, dict(
        closure_steps=counts,
        direct_deferred=direct - len(added),
        added=len(added),
        buildings=db.sql("select count(distinct building) from admitted").fetchone()[0],
        statuses=dict(
            db.sql("select status,count(*) from admitted group by 1").fetchall()
        ),
    )


def merge(db, dest, drop, added, old=OLD):
    file = pq.ParquetFile(old, pre_buffer=False)
    extra = (
        db.sql("""select * from new_rows semi join admitted using(listing_id)
             order by listing_id""")
        .to_arrow_table()
        .cast(file.schema_arrow)
    )
    assert extra["listing_id"].to_pylist() == added
    excluded = pa.array(sorted(drop))
    pos = 0
    # Match DuckDB exports. Embedded Arrow metadata makes the PyArrow 24
    # schema helper decode the JSON columns differently from the original.
    with pq.ParquetWriter(
        dest, file.schema_arrow, compression="zstd", store_schema=False
    ) as w:
        for b in file.iter_batches(batch_size=32768, use_threads=False):
            end = bisect_right(added, b["listing_id"][-1].as_py(), lo=pos)
            part = pa.Table.from_batches([b]).filter(
                pc.invert(pc.is_in(b["listing_id"], value_set=excluded))
            )
            if end > pos:
                part = pa.concat_tables([part, extra.slice(pos, end - pos)]).sort_by(
                    "listing_id"
                )
            pos = end
            w.write_table(part)
        if pos < len(extra):
            w.write_table(extra.slice(pos))


def build(db, directory, old=OLD, new=NEW):
    drop, pins = inputs(db, old, new)
    added, detail = component_screen(db, original=old == OLD)
    path = directory / "sample.parquet"
    merge(db, path, drop, added, old)
    result = dict(
        inputs=pins,
        **detail,
        removed=len(drop),
        rows=pq.ParquetFile(path).metadata.num_rows,
        sha256=digest(path),
    )
    assert result["rows"] == pq.ParquetFile(old).metadata.num_rows - len(drop) + len(
        added
    )
    (directory / "study.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    out = p.parse_args().destination
    if out.exists():
        raise FileExistsError(out)
    with (
        tempfile.TemporaryDirectory(dir=out.parent) as tmp,
        duckdb.connect(
            config={
                "memory_limit": "850MB",
                "threads": 1,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            }
        ) as db,
    ):
        directory = Path(tmp) / "study"
        directory.mkdir()
        build(db, directory)
        directory.rename(out)
