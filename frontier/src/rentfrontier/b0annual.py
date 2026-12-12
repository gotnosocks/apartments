"""Build an isolated dataset with explicit annual-lease incentives from ad copy.

    python -m rentfrontier.b0annual SRC OUT

All original fields, including targets, remain intact. Values in the new
column are marketing claims only and may not be used to discount rents.
Read only the listing's latest captured description, even when its old
record contains a more attractive offer.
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

from . import b0freetext, net_months
from .b0data import sha256

COLUMN = "annual_offer_months"


def claims(c, observations, rows, records):
    for name, path in [
        ("observations", observations),
        ("source_rows", rows),
        ("records", records),
    ]:
        c.read_parquet(str(path)).create_view(name)
    c.sql("""create temp table needed as
        select listing_id::bigint listing_id from observations join source_rows using(listing_id)
        where months_free is null and lease_term is null""")
    c.sql("""create temp table latest as select listing_id,
        arg_max(response_id,struct_pack(t:=greatest(collected_at,last_collected_at),id:=response_id)) as response_id
        from records semi join needed using(listing_id)
        where greatest(collected_at,last_collected_at) is not null group by listing_id""")
    c.sql(f"""create temp table shortlist as
      with chosen as (select r.listing_id::varchar listing_id,
        json_extract_string(raw_listing_json,'$.description') txt
        from records r semi join latest using(listing_id,response_id))
      select listing_id,txt from chosen where regexp_matches(txt,'{net_months.PREFILTER}')
         and regexp_matches(txt,'{net_months.OFFER}')""")
    n, unique = c.sql(
        "select count(*),count(distinct listing_id) from shortlist"
    ).fetchone()
    if n != unique:
        raise ValueError("duplicate capture")
    c.create_function(
        "annual_amount",
        lambda s: net_months.net_months(s, annual_only=True),
        ["VARCHAR"],
        "DOUBLE",
        null_handling="special",
    )
    c.sql("""create temp table parsed as select txt,annual_amount(txt) as amount
          from (select distinct txt from shortlist)""")
    return dict(
        c.sql("""select listing_id,amount from shortlist join parsed using(txt)
                         where amount is not null order by listing_id""").fetchall()
    )


def append_claims(source, dest, values):
    file = pq.ParquetFile(source)
    schema = file.schema_arrow
    if COLUMN in schema.names:
        raise ValueError("dataset already contains annual offers")
    ids = pa.array(list(values), type=schema.field("listing_id").type)
    amounts = pa.array(list(values.values()), type=pa.float64())
    field = pa.field(COLUMN, pa.float64())
    seen = set()
    with pq.ParquetWriter(dest, schema.append(field), compression="zstd") as writer:
        for batch in file.iter_batches():
            indices = pc.index_in(batch.column("listing_id"), value_set=ids)
            present = pc.drop_null(indices).to_pylist()
            if len(present) != len(set(present)) or seen.intersection(present):
                raise ValueError("duplicate offer ID in observations")
            seen.update(present)
            writer.write_batch(batch.append_column(field, pc.take(amounts, indices)))
    if len(seen) != len(values):
        raise ValueError("unmatched offer IDs")


def build(src: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((src / "manifest.json").read_text())
    inputs = json.loads((src / "inputs.json").read_text())
    raw = src / "rows.parquet"
    files = manifest["build"]
    if "annual_offers" in manifest or sha256(raw) != manifest["rows_sha256"]:
        raise ValueError("already built or observations differ from manifest")
    for k in ("rows", "records"):
        if sha256(Path(files[k]["path"])) != files[k]["sha256"]:
            raise ValueError(f"source {k} differ from manifest")
    if inputs["rentfrontier.building_zones_floor_asof3.ROWS"] != files["rows"]["path"]:
        raise ValueError("model and offer sources differ")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "dataset"
        dest.mkdir()
        with duckdb.connect(
            config={
                "threads": 3,
                "memory_limit": "2200MB",
                "preserve_insertion_order": False,
                "temp_directory": str(Path(tmp) / "spill"),
            }
        ) as db:
            values = claims(db, raw, files["rows"]["path"], files["records"]["path"])
        append_claims(raw, dest / "rows.parquet", values)
        for path in src.iterdir():
            if path.is_file() and path.name not in ("rows.parquet", "manifest.json"):
                shutil.copyfile(path, dest / path.name)
        manifest["annual_offers"] = dict(
            source=str(src.resolve()),
            source_rows=manifest["rows_sha256"],
            parser=sha256(Path(b0freetext.__file__)),
            rule=sha256(Path(net_months.__file__)),
            builder=sha256(Path(__file__)),
            offers=len(values),
        )
        manifest["rows_sha256"] = sha256(dest / "rows.parquet")
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dest.rename(out)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = build(args.src, args.out)
    print(result["annual_offers"], result["rows_sha256"])
