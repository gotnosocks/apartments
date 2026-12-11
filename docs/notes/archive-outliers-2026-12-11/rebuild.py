"""Build an isolated, same-order copy of the weekly model rows for a paired refit."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import tempfile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from rentfrontier import fractional_beds
from rentfrontier.b0data import sha256
from sample import BASE, OUT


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


def build(out):
    result = json.loads((BASE / "result.json").read_text())
    ds = Path(result["dataset"])
    manifest = json.loads((ds / "manifest.json").read_text())
    records = manifest["build"]["records"]
    if (
        sha256(ds / "rows.parquet") != result["dataset_observations_sha256"]
        or sha256(Path(records["path"])) != records["sha256"]
    ):
        raise ValueError("changed inputs")
    changes = OUT / "changes.csv"
    changes_hash = sha256(changes)
    if changes_hash != Path(__file__).with_name("changes.sha256").read_text().strip():
        raise ValueError("unexpected treatment")
    vals = {
        r["listing_id"]: float(r["value"])
        for r in csv.DictReader(changes.read_text().splitlines())
    }
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dst = Path(temp) / "dataset"
        dst.mkdir()
        patch(ds / "rows.parquet", dst / "rows.parquet", vals)
        shutil.copyfile(ds / "inputs.json", dst / "inputs.json")
        manifest["fractional_beds"] = dict(
            base_run=BASE.name,
            source_rows=manifest["rows_sha256"],
            changes=changes_hash,
            code=sha256(Path(fractional_beds.__file__)),
            ads=len(vals),
        )
        manifest["rows_sha256"] = sha256(dst / "rows.parquet")
        (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dst.rename(out)
    print(manifest["fractional_beds"], manifest["rows_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out.resolve())
