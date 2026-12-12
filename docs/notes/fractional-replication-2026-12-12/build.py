"""Undo only the registered text edits in the strict timing cohort."""

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rentfrontier.b0data import sha256

HERE = Path(__file__).resolve().parent
SRC = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-clock-split-1212"
)
DST = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-clock-nofrac-1212"
)
RAW = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-alldata-dense-nyc-mbq-market-bedtext-textflags"
)
FIRST = Path(
    "/data1/apartments/frontier/runs/drift-building-phase-unitkn-ablate-b0-onefit-bc41e4b1-mbq-frac-1211b"
)
WITH = Path(
    "/data1/apartments/frontier/runs/drift-building-phase-unitkn-ablate-b0-carried-5bf51bd4-mbq-clock-cut-1212"
)
CHANGES = Path("output/archive-audit/changes.csv")
HASH = "2d2eb47afcfa22e018da2af202d908569cc0211667b5cfa998ee9fece641db32"
EDITS = "1152e5427cca3df4c01f5e1d50b9eb471f5a9c856a8b98897351971bb9ffe212"
COLS = ["bed_text", "bed_text_fewer"]


def prepare():
    m = json.loads((SRC / "manifest.json").read_text())
    flag = m["fractional_beds"]
    assert sha256(SRC / "rows.parquet") == m["rows_sha256"] == HASH
    assert sha256(CHANGES) == flag["changes"] == EDITS
    assert sha256(RAW / "rows.parquet") == flag["source_rows"]
    assert sha256(RAW / "inputs.json") == sha256(SRC / "inputs.json")
    with CHANGES.open() as f:
        edits = {r["listing_id"]: float(r["value"]) for r in csv.DictReader(f)}
    assert len(edits) == 4766
    return m, edits


def build():
    if DST.exists():
        raise FileExistsError(DST)
    m, edits = prepare()
    orig = pq.ParquetFile(SRC / "rows.parquet")
    schema = orig.schema_arrow
    keys = pa.array(list(edits))
    seen = set()
    with tempfile.TemporaryDirectory(dir=DST.parent) as tmp:
        out = Path(tmp) / "data"
        out.mkdir()
        with pq.ParquetWriter(
            out / "rows.parquet", schema, compression="zstd"
        ) as writer:
            for b in orig.iter_batches():
                mask = pc.is_in(b["listing_id"], value_set=keys)
                for row in (
                    b.filter(mask).select(["listing_id", "bedrooms", *COLS]).to_pylist()
                ):
                    k = row["listing_id"]
                    assert k not in seen and row["bed_text_fewer"] is True
                    assert row["bed_text"] == edits[k] == row["bedrooms"] - 0.5
                    seen.add(k)
                for k, value in zip(COLS, (None, False), strict=True):
                    col = pc.if_else(mask, pa.scalar(value, type=b[k].type), b[k])
                    b = b.set_column(schema.get_field_index(k), schema.field(k), col)
                writer.write_batch(b)
        assert len(seen) == 4759
        shutil.copyfile(SRC / "inputs.json", out / "inputs.json")
        m["fractional_reversal"] = dict(
            source=str(SRC),
            source_rows_sha256=HASH,
            previous=m.pop("fractional_beds"),
            rows=len(seen),
        )
        m["rows_sha256"] = sha256(out / "rows.parquet")
        (out / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
        verify(out)
        out.rename(DST)


def verify(out):
    m = json.loads((out / "manifest.json").read_text())
    assert sha256(out / "rows.parquet") == m["rows_sha256"]
    assert sha256(SRC / "inputs.json") == sha256(out / "inputs.json")
    a, b = [pq.ParquetFile(d / "rows.parquet") for d in (SRC, out)]
    assert (
        a.schema_arrow == b.schema_arrow
        and a.metadata.num_rows == b.metadata.num_rows == 2717690
    )
    for x, y in zip(a.iter_batches(), b.iter_batches(), strict=True):
        assert x.drop_columns(COLS).equals(y.drop_columns(COLS))
    with duckdb.connect(config={"threads": 2, "memory_limit": "1350MB"}) as db:
        db.sql("set timezone='UTC'")
        db.sql(f"""create view trial as from '{out}/rows.parquet'""")
        assert (
            db.sql(f"""select count(*),countif(t.bed_text is distinct from r.bed_text
           or t.bed_text_fewer is distinct from r.bed_text_fewer)
           from trial t join '{RAW}/rows.parquet' r using(listing_id)""").fetchone()
            == (2717690, 0)
        )
        assert (
            db.sql(f"""select count(*),countif(bed_text is not null or bed_text_fewer or bedrooms<>value+0.5)
           from '{RAW}/rows.parquet' r join read_csv('{CHANGES}',types={{'listing_id':'VARCHAR'}}) e using(listing_id)""").fetchone()
            == (4766, 0)
        )
        assert (
            db.sql("""select count(*) from trial t join trial h using(building,unit_id)
            where h.carried_heldout and not t.carried_heldout and t.latest_day>=h.price_at::date""").fetchone()
            == (0,)
        )
    print(m["rows_sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    if p.parse_args().write:
        build()
    else:
        prepare()
        verify(DST)
