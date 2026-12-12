"""Remove test-sensitive training histories from a carried comparison, keeping the test set fixed."""

import csv
import json
import hashlib
from pathlib import Path
import shutil
import tempfile

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from draw import DB, PAIR, fingerprint, sha256
from rentfrontier.splits import carried_split

SAFE = (
    Path("/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-guard-base-1212"),
    Path(
        "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-guard-pieces-1212"
    ),
)
HERE = Path(__file__).resolve().parent
MASK = HERE.parent / "peer-integrity-2026-12-12" / "replication-bound.csv"


def protected(source, out, registered, digest):
    if out.exists():
        raise FileExistsError(out)
    raw = source / "rows.parquet"
    manifest = json.loads((source / "manifest.json").read_text())
    assert sha256(raw) == digest == manifest["rows_sha256"]
    with MASK.open() as f:
        records = list(csv.DictReader(f))
    assert all(
        row["held"] == row["open"] == "false" and row["unstable"] == "true"
        for row in records
    )
    drops = sorted({row["listing_id"] for row in records})
    assert len(drops) == len(records) == 14
    before = pq.ParquetFile(raw)
    ids = pa.array(drops, type=before.schema_arrow.field("listing_id").type)
    with tempfile.TemporaryDirectory(dir=out.parent) as dirname:
        dest = Path(dirname) / "data"
        dest.mkdir()
        updated = dest / "rows.parquet"
        with pq.ParquetWriter(
            updated, before.schema_arrow, compression="zstd"
        ) as writer:
            for batch in before.iter_batches():
                remove = pc.is_in(batch.column("listing_id"), value_set=ids)
                assert not pc.any(
                    pc.and_(remove, batch.column("carried_heldout"))
                ).as_py()
                writer.write_batch(batch.filter(pc.invert(remove)))
        assert pq.ParquetFile(updated).metadata.num_rows == 2719204
        with duckdb.connect(config=DB) as c:
            c.register("exclude_ids", pa.table({"listing_id": ids}))
            # Full row identity check, including rows with nullable fields.
            c.sql(
                f"""create view a as select * from '{raw}' anti join exclude_ids using(listing_id)"""
            )
            c.sql(f"""create view b as select * from '{updated}'""")
            assert c.sql(
                """select count(*) from a full join b using(listing_id) where a is distinct from b"""
            ).fetchone() == (0,)

        def keys(src):
            return pq.read_table(
                src, columns=["listing_id", "audit_id", "open", "carried_heldout"]
            )

        before_keys = keys(raw)
        after = keys(updated)
        assert after.equals(
            before_keys.filter(
                pc.invert(pc.is_in(before_keys["listing_id"], value_set=ids))
            )
        )
        mask = carried_split(after.select(["carried_heldout"]).to_pandas())
        assert np.array_equal(mask, after["carried_heldout"].to_numpy())
        opened = after["open"].to_numpy()
        assert mask.sum() == 226320 and (mask & opened).sum() == 9981
        assert (
            fingerprint(after["audit_id"].to_numpy()[mask & ~opened])
            == registered["closed_sha256"]
        )
        assert (
            fingerprint(after["audit_id"].to_numpy()[mask & opened])
            == registered["open_sha256"]
        )
        manifest["peer_protection"] = dict(
            builder=sha256(Path(__file__)),
            source_rows=digest,
            excluded=14,
            training=2492884,
            review_sha256=sha256(MASK),
            mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
        )
        manifest["rows"] = len(after)
        for flag in manifest["flags"]:
            manifest["flags"][flag] = pc.sum(
                pq.read_table(updated, columns=[flag])[flag]
            ).as_py()
        freq = pc.value_counts(
            pq.read_table(updated, columns=["latest_day_how"])["latest_day_how"]
        )
        manifest["latest_day_how"] = {
            v["values"]: v["counts"]
            for v in freq.to_pylist()
            if v["values"] is not None
        }
        manifest["rows_sha256"] = sha256(updated)
        shutil.copyfile(source / "inputs.json", dest / "inputs.json")
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dest.rename(out)
    return manifest["rows_sha256"], manifest["peer_protection"]["mask_sha256"]


if __name__ == "__main__":
    registered = json.loads((HERE / "assignment.json").read_text())
    details = [
        protected(src, out, registered, digest)
        for src, out, digest in zip(PAIR, SAFE, registered["rows"], strict=True)
    ]
    assert details[0][1] == details[1][1]
    record = dict(
        rows=[r[0] for r in details],
        mask_sha256=details[0][1],
        exact_inputs=sha256(PAIR[0] / "inputs.json"),
        excluded_sha256=sha256(MASK),
    )
    (HERE / "protected.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record)
