"""Re-derive the protected membership one building at a time and compare all fields."""

import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import tempfile

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from build import OLD, NEW, KEYS, HERE, digest, inputs


def stream(rows):
    while batch := rows.fetchmany(8192):
        yield from batch


def independent(db, expected=8484):
    db.sql("""create temp table appended as
        select n.listing_id,n.building,coalesce(a.furnished and not coalesce(b.furnished,false)
          and a.exclusion_reasons=['excluded_furnished'] and len(a.identity_reasons)=0
          and a.response_id=b.response_id and a.building=b.building,false) direct
        from old_ads a join new_ads b using(listing_id)
        join new_rows n using(listing_id) where not a.in_rows and b.in_rows""")
    direct = set(
        db.sql("select listing_id from appended where direct").fetchnumpy()[
            "listing_id"
        ]
    )
    assert len(direct) == expected
    q = " union all ".join(
        f"""select building,listing_id,{i} src,{",".join(KEYS)}
         from {name}_rows semi join appended using(building)"""
        for i, name in enumerate(("old", "new"))
    )
    admitted = set()
    for _, group in groupby(
        stream(db.execute(q + " order by 1,2,3")), key=lambda r: r[0]
    ):
        neighbors = defaultdict(set)
        ids = defaultdict(dict)
        for _, item, src, *keys in group:
            ids[item][src] = keys
            for j, key in enumerate(keys):
                neighbors[j, key].add(item)
        while ids:
            item, record = ids.popitem()
            pending = [(item, record)]
            stable = True
            additions = set()
            while pending:
                item, record = pending.pop()
                if item in direct:
                    assert record.keys() == {1}
                    additions.add(item)
                elif len(record) != 2 or record[0] != record[1]:
                    stable = False
                for keys in record.values():
                    for j, key in enumerate(keys):
                        for other in neighbors.pop((j, key), ()):
                            if other in ids:
                                pending.append((other, ids.pop(other)))
            if stable:
                admitted.update(additions)
    return admitted


def selected(path, ids, keep):
    for b in pq.ParquetFile(path, pre_buffer=False).iter_batches(
        batch_size=32768, use_threads=False
    ):
        mask = pc.is_in(b["listing_id"], value_set=ids)
        chunk = b.filter(mask if keep else pc.invert(mask))
        if len(chunk):
            yield pa.Table.from_batches([chunk])


def identical(left, right):
    n = 0
    pending = None
    for t in left:
        while pending is None or len(pending) < len(t):
            more = next(right)
            pending = more if pending is None else pa.concat_tables([pending, more])
        assert pending.slice(0, len(t)).equals(t), n
        pending = pending.slice(len(t))
        n += len(t)
    assert pending is not None and not len(pending) and next(right, None) is None
    return n


def verify(db, folder, old=OLD, new=NEW):
    path = folder / "sample.parquet"
    meta = json.loads((folder / "study.json").read_text())
    assert digest(path) == meta["sha256"]
    removed, pins = inputs(db, old, new)
    assert pins == meta["inputs"]
    for reader in (pq.read_schema, lambda p: pq.ParquetFile(p).schema_arrow):
        assert reader(path) == reader(old) == reader(new)
    added = independent(db, meta["direct_deferred"] + meta["added"])
    assert len(added) == meta["added"] and not (added & removed)
    db.read_parquet(str(path)).create_view("study")
    assert (
        db.sql("""select count(*),count(distinct listing_id),count(distinct (unit_id,period))
          from study""").fetchone()
        == (meta["rows"],) * 3
    )
    ids = pa.array(sorted(added))
    excluded = pa.array(sorted(removed))
    base = identical(selected(old, excluded, False), selected(path, ids, False))
    delta = identical(selected(new, ids, True), selected(path, ids, True))
    assert base == pq.ParquetFile(old).metadata.num_rows - len(
        removed
    ) and delta == len(added)
    db.register("additions", pa.table({"listing_id": ids}))
    pairs = db.sql("""with groups as (
        select building,split_unit,count(*) filter(a.listing_id is null) n,count(a.listing_id) k
        from study left join additions a using(listing_id) group by all)
        select sum(n*(n-1)//2),sum(n*k),sum(k*(k-1)//2) from groups""").fetchone()
    result = dict(
        **meta,
        unchanged=base,
        incumbent_pairs=pairs[0],
        mixed_pairs=pairs[1],
        new_pairs=pairs[2],
    )
    print(result, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample", type=Path)
    args = p.parse_args()
    with (
        tempfile.TemporaryDirectory() as tmp,
        duckdb.connect(
            config={
                "memory_limit": "850MB",
                "threads": 1,
                "temp_directory": tmp,
                "preserve_insertion_order": False,
            }
        ) as db,
    ):
        result = verify(db, args.sample)
        assert result["added"] + result["direct_deferred"] == 8484
        assert result["unchanged"] == 2867342 - 325
        (HERE / "verified.json").write_text(
            json.dumps(result, sort_keys=True, indent=2) + "\n"
        )
