"""Add only explicit apartment-floor descriptions to B0 rows with no usable label.

    python -m rentfrontier.b0floorclaims SRC OUT

The source rows, fitted history, masks and building heights are immutable.
No other listing contributes an ordinal. As with other B0 text flags, this
uses the last captured description, not necessarily the initial ad copy.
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

from . import floor_claims
from .b0data import sha256

# Keep the raw-text screen fixed, including its exclusions of some Unicode dashes
# and HTML. A more permissive screen would need separate evidence.
WORD = "(?:" + "|".join(floor_claims.ORDINALS) + ")"
FLOOR = rf"\b(?:[1-9][0-9]?(?:st|nd|rd|th)?|{WORD})[- ]*(?:floor|fl\b)|\bfloor[ :#]+[1-9][0-9]?\b"


def extract(db, records, ads, rows):
    db.read_parquet(str(records)).create_view("records")
    db.read_parquet(str(ads)).create_view("ads")
    db.read_parquet(str(rows)).create_view("observations")
    db.sql("""create temp table missing as
        select listing_id, page, building_floor_count as cap
        from ads semi join observations using (listing_id)
        where listed_floor is null and building_floor_count>=1
          and floor_status='unresolved_or_conflicting_capture_labels'""")
    db.sql("""create temp table latest as
        select r.listing_id, arg_max(response_id, struct_pack(
          t:=greatest(collected_at,last_collected_at),id:=response_id)) as chosen
        from records r semi join missing m on r.listing_id=m.listing_id::bigint
        where greatest(collected_at,last_collected_at) is not null group by r.listing_id""")
    cur = db.execute(f"""with selected as (
        select r.listing_id::varchar as listing_id,
               json_extract_string(raw_listing_json,'$.description') txt
        from records r semi join latest l on r.listing_id=l.listing_id and r.response_id=l.chosen)
        select listing_id,page,cap,txt from selected join missing using(listing_id)
        where regexp_matches(lower(regexp_replace(txt,'[[:space:]]+',' ','g')),'{FLOOR}')""")
    values = {}
    seen = set()
    while batch := cur.fetchmany(1000):
        for k, page, cap, text in batch:
            if k in seen:
                raise ValueError("duplicate source match")
            seen.add(k)
            if floor_claims.eligible_label(page):
                level = floor_claims.direct_floor(text)
                if level is not None and level <= cap:
                    values[k] = level
    return values


def append_column(src, dst, values):
    source = pq.ParquetFile(src)
    schema = source.schema_arrow
    if "text_floor" in schema.names:
        raise ValueError("floor claims already present")
    ids = pa.array(list(values), type=schema.field("listing_id").type)
    levels = pa.array(list(values.values()), type=pa.int16())
    new = schema.append(pa.field("text_floor", levels.type))
    seen = set()
    with pq.ParquetWriter(dst, new, compression="zstd") as writer:
        for batch in source.iter_batches():
            index = pc.index_in(batch.column("listing_id"), value_set=ids)
            found = pc.drop_null(index).to_pylist()
            before = len(seen)
            seen.update(found)
            if len(seen) != before + len(found):
                raise ValueError("duplicate observation")
            writer.write_batch(
                batch.append_column("text_floor", pc.take(levels, index))
            )
    if len(seen) != len(values):
        raise ValueError("unmatched floor claims")


def build(src: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((src / "manifest.json").read_text())
    rows = src / "rows.parquet"
    if "floor_claims" in manifest:
        raise ValueError("floor claims already processed")
    if sha256(rows) != manifest["rows_sha256"]:
        raise ValueError("source observations differ from manifest")
    for key in ("rows", "records"):
        item = manifest["build"][key]
        if sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"source {key} differ from manifest")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "dataset"
        dest.mkdir()
        with duckdb.connect(
            config={
                "threads": 2,
                "memory_limit": "1400MB",
                "preserve_insertion_order": False,
                "temp_directory": str(Path(tmp) / "spill"),
            }
        ) as db:
            values = extract(
                db,
                manifest["build"]["records"]["path"],
                manifest["build"]["rows"]["path"],
                rows,
            )
        append_column(rows, dest / "rows.parquet", values)
        for f in src.iterdir():
            if f.is_file() and f.name not in ("rows.parquet", "manifest.json"):
                shutil.copyfile(f, dest / f.name)
        manifest["floor_claims"] = dict(
            source=str(src.resolve()),
            source_rows=manifest["rows_sha256"],
            parser=sha256(Path(floor_claims.__file__)),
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
    print(json.dumps(build(args.src, args.out)["floor_claims"], indent=2))
