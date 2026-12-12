"""Replace late same-unit training asks by the earlier dated opening ask.

    python -m rentfrontier.b0early SRC OUT

Start from the unfiltered carried split used by b0availability. Leave out
late predecessors with concession terms. An opening ask is a historical
claim, even when the archive first collected the record much later.
"""

import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc

from . import b0availability
from .b0data import sha256


def eligible(src, pipeline, late):
    """Cross-check each opening event against its pinned pipeline row."""
    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as db:
        db.sql("set timezone='UTC'")
        db.register("ids", pa.table({"listing_id": late}))
        db.read_parquet(str(src / "rows.parquet")).create_view("observations")
        db.read_parquet(str(pipeline)).create_view("raw")
        events = db.sql("""
            select o.listing_id, r.months_free is null and r.lease_term is null as eligible,
                   o.first_day = o.price_at::date and o.price_at = r.price_at
                   and o.first_ask = r.asking_rent and isfinite(o.first_ask)
                   and o.first_ask > 0 and not o.open and not o.carried_heldout as valid
            from ids join observations o using(listing_id)
            left join raw r on r.listing_id::varchar=o.listing_id
            order by o.listing_id
        """).to_arrow_table()
    if len(events) != len(late) or any(
        v is not True for v in events["valid"].to_pylist()
    ):
        raise ValueError("missing, duplicate or invalid opening ask or date")
    return (
        events.filter(events["eligible"])["listing_id"].combine_chunks().cast(late.type)
    )


def replace_asks(batch, restore):
    mask = pc.is_in(batch.column("listing_id"), value_set=restore)
    if not pc.any(mask).as_py():
        return batch
    if pc.any(pc.and_(mask, batch.column("carried_heldout"))).as_py():
        raise ValueError("cannot replace a test ask")
    columns = list(batch.columns)
    for name, value in {
        "latest_ask": batch.column("first_ask"),
        "latest_day": batch.column("first_day"),
        "final_day": batch.column("first_day"),
        "latest_day_how": "first, before test",
        "latest_ask_how": "first, before test",
    }.items():
        index = batch.schema.get_field_index(name)
        if index < 0:
            raise ValueError(f"missing target column {name}")
        t = columns[index].type
        new = pa.scalar(value, type=t) if isinstance(value, str) else value.cast(t)
        columns[index] = pc.if_else(mask, new, columns[index])
    return pa.RecordBatch.from_arrays(columns, schema=batch.schema)


def build(src: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    manifest, info, late = b0availability.audit(src, allow_empty=True)
    raw = manifest["build"]["rows"]
    pipeline = Path(raw["path"])
    if sha256(pipeline) != raw["sha256"]:
        raise ValueError("pipeline rows differ from manifest")
    restore = eligible(src, pipeline, late)
    omit = late.filter(pc.invert(pc.is_in(late, value_set=restore)))

    def digest(ids):
        return hashlib.sha256("\n".join(map(str, ids.to_pylist())).encode()).hexdigest()

    info.update(
        late=len(late),
        late_ids_sha256=info["excluded_ids_sha256"],
        restored=len(restore),
        restored_ids_sha256=digest(restore),
        excluded=len(omit),
        excluded_ids_sha256=digest(omit),
        training=info["training"] + len(restore),
        opening_code=sha256(Path(__file__)),
    )
    return b0availability.write_filtered(
        src, out, manifest, info, omit, lambda batch: replace_asks(batch, restore)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.src, args.out)["availability"], indent=2))
