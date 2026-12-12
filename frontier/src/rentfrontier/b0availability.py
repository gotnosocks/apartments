"""Audit whether same-unit training asks were available at test posting time.

    python -m rentfrontier.b0availability SRC [OUT]

SRC must carry a frozen boolean carried_heldout mask. Without OUT, only
report counts. With OUT, omit the late training rows in a new dataset
for --split carried. This is a same-unit sensitivity test. Other units
may still inform the market model after the test listing date.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .b0data import sha256


def audit(src: Path, *, allow_empty=False):
    """Use all predecessors, no prices. Compare dates at UTC day resolution."""
    raw = src / "rows.parquet"
    manifest = json.loads((src / "manifest.json").read_text())
    if "availability" in manifest:
        raise ValueError("already checked for same-unit availability")
    if sha256(raw) != manifest["rows_sha256"]:
        raise ValueError("input rows differ from manifest")
    schema = pq.read_schema(raw)
    columns = (
        "listing_id",
        "building",
        "unit_id",
        "price_at",
        "latest_day",
        "carried_heldout",
    )
    if not set(columns).issubset(schema.names) or not pa.types.is_boolean(
        schema.field("carried_heldout").type
    ):
        raise ValueError(
            "need history IDs, dated asks and a boolean carried_heldout mask"
        )
    if not pa.types.is_timestamp(schema.field("price_at").type) or not pa.types.is_date(
        schema.field("latest_day").type
    ):
        raise ValueError("price_at must be a timestamp and latest_day a date")
    with duckdb.connect(config={"threads": 2, "memory_limit": "1800MB"}) as c:
        c.sql("set timezone='UTC'")
        c.read_parquet(str(raw)).create_view("source_rows")
        c.sql("""create temp table history as
            select listing_id, building, unit_id, price_at::date as posted, latest_day,
                   carried_heldout as held from source_rows""")
        count, distinct, missing, held = (
            c.sql("""select count(*),count(distinct listing_id),
               countif(building is null or unit_id is null or posted is null or latest_day is null
                    or held is null or trim(building)='' or trim(unit_id)='' or trim(listing_id)=''),
               countif(held) from history""").fetchone()
        )
        if distinct != count or missing or not held or held == count:
            raise ValueError(
                "need unique complete listings, dated histories and a nontrivial test mask"
            )
        # An overlap is meaningful only if the ad was actually posted earlier.
        # Reject a non-latest mask rather than silently changing its estimand.
        c.sql("""create temp table prior as
            select t.listing_id, t.posted, t.latest_day, h.listing_id as test_id, h.posted as cutoff
            from history h join history t using(building,unit_id) where h.held and not t.held""")
        if c.sql("select count(*) from prior where posted>=cutoff").fetchone()[0]:
            raise ValueError(
                "training posting is not earlier than its same-unit test posting"
            )
        c.sql(
            "create view late as select listing_id,test_id from prior where latest_day>=cutoff"
        )
        remove = (
            c.sql("select distinct listing_id from late order by listing_id")
            .to_arrow_table()["listing_id"]
            .combine_chunks()
        )
        affected = c.sql("select count(distinct test_id) from late").fetchone()[0]
    if len(remove) >= count - held and not allow_empty:
        raise ValueError("no training observations would remain")
    info = dict(
        source=str(src.resolve()),
        source_rows=manifest["rows_sha256"],
        code=sha256(Path(__file__)),
        source_count=count,
        heldout=held,
        excluded=len(remove),
        affected=affected,
        training=count - held - len(remove),
        excluded_ids_sha256=hashlib.sha256(
            "\n".join(remove.to_pylist()).encode()
        ).hexdigest(),
    )
    return manifest, info, remove.cast(schema.field("listing_id").type)


def build(src: Path, out: Path) -> dict:
    """Stream the retained rows in source order and update their audit trail."""
    if out.exists():
        raise FileExistsError(out)
    manifest, info, remove = audit(src)
    return write_filtered(src, out, manifest, info, remove)


def write_filtered(src, out, manifest, info, remove, transform=None):
    """Write one audited split, optionally transforming retained training rows."""
    if info["training"] <= 0:
        raise ValueError("no training observations would remain")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / "data"
        dest.mkdir()
        file = pq.ParquetFile(src / "rows.parquet")
        path = dest / "rows.parquet"
        held = 0
        with pq.ParquetWriter(path, file.schema_arrow, compression="zstd") as writer:
            for batch in file.iter_batches():
                keep = pc.invert(pc.is_in(batch.column("listing_id"), value_set=remove))
                if pc.any(
                    pc.and_(pc.invert(keep), batch.column("carried_heldout"))
                ).as_py():
                    raise ValueError("refusing to drop a test ad")
                retained = batch.filter(keep)
                held += pc.sum(retained.column("carried_heldout")).as_py() or 0
                if transform is not None:
                    retained = transform(retained)
                writer.write_batch(retained)
        n = pq.ParquetFile(path).metadata.num_rows
        if held != info["heldout"] or n != info["training"] + held:
            raise ValueError("filtered counts disagree with audit")
        manifest.update(rows=n, availability=info, rows_sha256=sha256(path))
        for flag in manifest.get("flags", {}):
            manifest["flags"][flag] = int(
                pc.sum(pq.read_table(path, columns=[flag])[flag]).as_py() or 0
            )
        if "latest_day_how" in manifest:
            freq = pc.value_counts(
                pq.read_table(path, columns=["latest_day_how"])["latest_day_how"]
            )
            manifest["latest_day_how"] = {
                v["values"]: v["counts"]
                for v in freq.to_pylist()
                if v["values"] is not None
            }
        if (src / "inputs.json").is_file():
            shutil.copyfile(src / "inputs.json", dest / "inputs.json")
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dest.rename(out)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    args = p.parse_args()
    result = (
        build(args.src, args.out)["availability"] if args.out else audit(args.src)[1]
    )
    print(json.dumps(result, indent=2))
