"""Add supported fractional-bedroom claims to an existing bedtext dataset.

    python -m rentfrontier.b0fractional SRC OUT

This optional step follows b0bedtext and can run after b0textflags. The
source and destination are different directories. Preserve all source
values except for missing bed_text and its smaller-layout indicator.
No prices, outcomes, history or audit labels enter the decision.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import fractional_beds
from .b0data import sha256

# The coarse prefilter is part of the registered screen. HTML entities and some
# hyphens can be read by stated_half but do not pass this raw-string prefilter.
PREFILTER = r"(?i)\b[0-5]\s*(?:\.5|1/2|½)\s*[- ]?(?:bed|br|bd)"


def select_candidates(db, path, rows, archive):
    db.read_parquet(str(path)).create_view("records")
    db.read_parquet(str(rows)).create_view("source_rows")
    db.sql("""create temp table latest as select listing_id,
        arg_max(response_id,struct_pack(t:=greatest(collected_at,last_collected_at),id:=response_id)) as chosen
        from records where greatest(collected_at,last_collected_at) is not null group by listing_id""")
    extra = (
        "year(price_at) yr"
        if archive
        else "bed_text,bed_flex_at,bed_text_fewer,bed_text_more"
    )
    db.sql(f"""create temp table candidates as with selected as (
        select listing_id::varchar as listing_id,json_extract_string(raw_listing_json,'$.description') txt
        from records r semi join latest l on l.listing_id=r.listing_id and r.response_id=l.chosen)
        select listing_id,txt,bedrooms,{extra},md5_number_lower(building)%2 as fold
        from selected join source_rows using(listing_id) where regexp_matches(txt,'{PREFILTER}')""")
    n, distinct = db.sql(
        "select count(*),count(distinct listing_id) from candidates"
    ).fetchone()
    if n != distinct:
        raise ValueError("duplicate listing in latest records or source rows")


def patch(src, dst, values):
    source = pq.ParquetFile(src)
    schema = source.schema_arrow
    ids = pa.array(list(values), type=schema.field("listing_id").type)
    seen = set()
    with pq.ParquetWriter(dst, schema, compression="zstd") as writer:
        for batch in source.iter_batches():
            matched = pc.is_in(batch.column("listing_id"), value_set=ids)
            if pc.any(matched).as_py():
                for i in pc.indices_nonzero(matched).to_pylist():
                    k = batch.column("listing_id")[i].as_py()
                    if (
                        k in seen
                        or batch.column("bedrooms")[i].as_py() != values[k] + 0.5
                    ):
                        raise ValueError(f"inconsistent match for {k}")
                    if batch.column("bed_text")[i].as_py() is not None or any(
                        batch.column(col)[i].as_py()
                        for col in ("bed_flex_at", "bed_text_fewer", "bed_text_more")
                    ):
                        raise ValueError(f"already coded {k}")
                    seen.add(k)
                text = pc.if_else(
                    matched,
                    pc.subtract(batch.column("bedrooms"), 0.5),
                    batch.column("bed_text"),
                )
                smaller = pc.if_else(matched, True, batch.column("bed_text_fewer"))
                for name, col in [("bed_text", text), ("bed_text_fewer", smaller)]:
                    batch = batch.set_column(
                        schema.get_field_index(name), schema.field(name), col
                    )
            writer.write_batch(batch)
    if seen != set(values):
        raise ValueError("unmatched ads")


def build(src: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((src / "manifest.json").read_text())
    records = manifest["build"]["records"]
    path = Path(records["path"])
    rows = src / "rows.parquet"
    if "fractional_beds" in manifest:
        raise ValueError("fractional bedrooms already processed")
    if sha256(rows) != manifest["rows_sha256"] or sha256(path) != records["sha256"]:
        raise ValueError("source rows or records differ from manifest")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "dataset"
        dest.mkdir()
        with duckdb.connect(
            config={
                "threads": 3,
                "memory_limit": "2GB",
                "temp_directory": str(Path(tmp) / "spill"),
            }
        ) as db:
            select_candidates(db, path, rows, False)
            candidates = db.sql("""select listing_id,txt,bedrooms from candidates
                where bed_text is null and not coalesce(bed_flex_at,false)
                and not coalesce(bed_text_fewer,false) and not coalesce(bed_text_more,false)
                order by listing_id""").fetchall()
        values = {}
        for k, text, beds in candidates:
            claim = fractional_beds.stated_half(text, beds)
            if claim is not None:
                values[k] = claim
        patch(rows, dest / "rows.parquet", values)
        for f in src.iterdir():
            if f.is_file() and f.name not in ("rows.parquet", "manifest.json"):
                shutil.copyfile(f, dest / f.name)
        manifest["fractional_beds"] = dict(
            source=str(src.resolve()),
            source_rows=manifest["rows_sha256"],
            parser=sha256(Path(fractional_beds.__file__)),
            builder=sha256(Path(__file__)),
            ads=len(values),
        )
        manifest["rows_sha256"] = sha256(dest / "rows.parquet")
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dest.rename(out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.src, args.out)["fractional_beds"], indent=2))
