"""Apply frozen ad-local price updates to training only, preserving column types and order."""

import csv
from datetime import date
import json
import shutil
import tempfile
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from events import BASE, TRIAL, PIN, OUT, sha256, price_prefix

CHOICES = "8f5c3a08f960156495eb1e593a93c9a610184fdc8a8055d47bb8dd8435beb7b5"


def build():
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    assert sha256(BASE / "rows.parquet") == PIN
    assert sha256(OUT / "choices.csv") == CHOICES
    with (OUT / "choices.csv").open() as f:
        choices = list(csv.DictReader(f))
    assert len(choices) == len({r["listing_id"] for r in choices}) == 1447
    choices = [r for r in choices if r["route"] == "change"]
    assert len(choices) == 1397
    assert all(r["day"] < r["cutoff"] for r in choices)
    source = pq.ParquetFile(BASE / "rows.parquet")
    schema = source.schema_arrow
    ids = pa.array(
        [r["listing_id"] for r in choices], type=schema.field("listing_id").type
    )
    dates = [date.fromisoformat(r["day"]) for r in choices]
    prices = [float(r["price"]) for r in choices]
    meta = json.loads((BASE / "manifest.json").read_text())
    seen = 0
    with tempfile.TemporaryDirectory(dir=TRIAL.parent) as tmp:
        dest = Path(tmp) / "trial"
        dest.mkdir()
        target = dest / "rows.parquet"
        with pq.ParquetWriter(target, schema, compression="zstd") as writer:
            for batch in source.iter_batches():
                idx = pc.index_in(batch.column("listing_id"), value_set=ids)
                take = pc.is_valid(idx)
                selected = batch.filter(take)
                seen += len(selected)
                assert not any(selected.column("carried_heldout").to_pylist())
                assert set(selected.column("latest_ask_how").to_pylist()) <= {
                    "first, before test"
                }
                cols = list(batch.columns)
                for k, v in dict(
                    latest_ask=prices,
                    latest_day=dates,
                    final_day=dates,
                    latest_day_how="change, before test",
                    latest_ask_how="change, before test",
                ).items():
                    pos = schema.get_field_index(k)
                    t = cols[pos].type
                    new = (
                        pa.scalar(v, type=t)
                        if isinstance(v, str)
                        else pc.take(pa.array(v, type=t), idx)
                    )
                    cols[pos] = pc.if_else(take, new, cols[pos])
                writer.write_batch(pa.RecordBatch.from_arrays(cols, schema=schema))
        assert seen == len(choices)
        meta["price_prefix"] = dict(
            source=str(BASE),
            source_rows=PIN,
            choices=CHOICES,
            parser=sha256(Path(price_prefix.__file__)),
            builder=sha256(Path(__file__)),
            changes=seen,
        )
        meta["rows_sha256"] = sha256(target)
        meta["latest_day_how"]["first, before test"] -= seen
        meta["latest_day_how"]["change, before test"] = seen
        assert meta["latest_day_how"]["first, before test"] == 50
        (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        shutil.copyfile(BASE / "inputs.json", dest / "inputs.json")
        dest.rename(TRIAL)
        print(meta["rows_sha256"])


if __name__ == "__main__":
    build()
