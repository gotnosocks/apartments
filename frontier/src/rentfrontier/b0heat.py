"""Optional heat-included language for a frozen B0 snapshot.

    python -m rentfrontier.b0heat SRC OUT

Use only the most recent description per listing, preserving all existing
fields and row order. No rent, history or reviewer decisions are needed.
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

from . import heat_claims as claims
from .b0data import sha256

FIELD = "ad_includes_heat"


def marked(c, records, rows):
    c.read_parquet(str(records)).create_view("records")
    c.read_parquet(str(rows)).create_view("observations")
    c.sql("""create temp table chosen as select r.listing_id,
         arg_max(response_id,struct_pack(t:=greatest(collected_at,last_collected_at),id:=response_id)) chosen
         from records r semi join observations m on r.listing_id=m.listing_id::bigint
         where greatest(collected_at,last_collected_at) is not null group by r.listing_id""")
    cur = c.execute(
        """with latest as (
       select r.listing_id::varchar as listing_id,json_extract_string(raw_listing_json,'$.description') txt
       from records r semi join chosen t on t.chosen=r.response_id and t.listing_id=r.listing_id)
       select listing_id,txt from latest where contains(lower(txt),'heat')
          and contains(lower(txt),'includ') and regexp_matches(txt,?) and regexp_matches(txt,?)""",
        [claims.POSSIBLE, claims.BILL],
    )
    ids = set()
    while batch := cur.fetchmany(1000):
        for k, text in batch:
            if claims.heat_included(text):
                if k in ids:
                    raise ValueError("duplicate selected capture")
                ids.add(k)
    return ids


def build(src: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    meta = json.loads((src / "manifest.json").read_text())
    rows = src / "rows.parquet"
    source = pq.ParquetFile(rows)
    schema = source.schema_arrow
    if FIELD in schema.names or FIELD in meta:
        raise ValueError("heat language already coded")
    records = meta["build"]["records"]
    path = Path(records["path"])
    if sha256(rows) != meta["rows_sha256"] or sha256(path) != records["sha256"]:
        raise ValueError("source differs from manifest")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "dataset"
        dest.mkdir()
        with duckdb.connect(
            config=dict(
                threads=2,
                memory_limit="1500MB",
                preserve_insertion_order=False,
                temp_directory=str(Path(tmp) / "spill"),
            )
        ) as c:
            ids = marked(c, path, rows)
        matches = pa.array(sorted(ids), type=schema.field("listing_id").type)
        new = schema.append(pa.field(FIELD, pa.bool_()))
        with pq.ParquetWriter(dest / "rows.parquet", new, compression="zstd") as w:
            for batch in source.iter_batches():
                k = batch.column("listing_id")
                flag = pc.is_in(k, value_set=matches)
                for key in pc.filter(k, flag).to_pylist():
                    if key not in ids:
                        raise ValueError("duplicate observation")
                    ids.remove(key)
                w.write_batch(batch.append_column(FIELD, flag))
        if ids:
            raise ValueError("missing observation")
        for f in src.iterdir():
            if f.is_file() and f.name not in ("rows.parquet", "manifest.json"):
                shutil.copyfile(f, dest / f.name)
        meta[FIELD] = dict(
            source=str(src.resolve()),
            source_rows=meta["rows_sha256"],
            parser=sha256(Path(claims.__file__)),
            builder=sha256(Path(__file__)),
            ads=len(matches),
        )
        meta["rows_sha256"] = sha256(dest / "rows.parquet")
        (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        dest.rename(out)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(build(args.src, args.out)[FIELD])
