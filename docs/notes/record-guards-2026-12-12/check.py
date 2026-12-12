"""Check every surviving field and the history partition after an isolated rebuild."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

PIN = "81592f44d8bfc90a618a62cecda61a1edc31409b68f1f560b451c3c2a165d725"


def info(path):
    metadata = json.loads((path / "catalog.ndjson").read_text().splitlines()[-1])
    rows = metadata["rows"]
    filename = path / rows["path"]
    with filename.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == rows["sha256"]
    return metadata, filename


def compare(base, trial, pins):
    assert hashlib.sha256(pins.read_bytes()).hexdigest() == PIN
    ids = {json.loads(s)["listing_id"] for s in pins.read_text().splitlines()}
    assert len(ids) == 325
    before, f0 = info(base)
    after, f1 = info(trial)
    assert f0.name == "rows-522cf2d1506abb27.parquet"
    assert before["records"]["sha256"] == after["records"]["sha256"]
    for k in ("ads", "buildings", "city"):
        assert before[k] == after[k], k
    statuses = before["ledger"]["entries"]
    statuses["live"]["exclude"] += len(ids)
    assert statuses == after["ledger"]["entries"]
    print(
        "guarded",
        len(ids),
        "removed",
        before["rows"]["rows"] - after["rows"]["rows"],
        flush=True,
    )
    a, b = map(pq.ParquetFile, (f0, f1))
    assert a.schema_arrow == b.schema_arrow
    # Files are sorted. Buffer at most two new batches to match the filtered old one.
    wanted = pa.array(sorted(ids))
    cols = [col for col in a.schema_arrow.names if col != "split_unit"]
    pending = pa.Table.from_batches([], schema=b.schema_arrow)
    stream = b.iter_batches(batch_size=32768)
    removed = Counter()
    n = 0
    for x in a.iter_batches(batch_size=32768):
        mask = pc.is_in(x["listing_id"], value_set=wanted)
        removed.update(x["listing_id"].filter(mask).to_pylist())
        kept = pa.Table.from_batches([x.filter(pc.invert(mask))])
        while len(pending) < len(kept):
            pending = pa.concat_tables([pending, pa.Table.from_batches([next(stream)])])
        assert kept.select(cols).equals(pending.slice(0, len(kept)).select(cols)), n
        pending = pending.slice(len(kept))
        n += len(kept)
    assert not len(pending) and next(stream, None) is None
    assert removed == Counter(ids)
    with duckdb.connect(config={"threads": 2, "memory_limit": "1350MB"}) as c:
        c.sql(f"""create temp table mapping as
           select a.building,a.split_unit old_id,b.split_unit new_id,count(*) n
           from '{f0}' a join '{f1}' b using(listing_id)
           group by all""")
        assert c.sql(
            "select sum(n),countif(old_id is null or new_id is null) from mapping"
        ).fetchone() == (n, 0)
        for col in ["old_id", "new_id"]:
            assert not c.sql(
                f"select building,{col} from mapping group by all having count(*)>1 limit 1"
            ).fetchall()
        print(
            "verified",
            n,
            "renumbered",
            c.sql("select sum(n) from mapping where old_id<>new_id").fetchone()[0],
        )
        print("surviving partition unchanged", f1.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["base", "trial", "pins"]:
        p.add_argument(k, type=Path)
    args = p.parse_args()
    compare(args.base, args.trial, args.pins)
