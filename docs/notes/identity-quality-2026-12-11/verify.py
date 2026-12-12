"""Verify identical source values, holdouts, and a subdivision without any merges."""

import json
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq

from rentfrontier import splits
from rentfrontier.b0data import sha256
from snapshot import BASE, DB, setup

HIST = Path(
    "/data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-histories-1212"
)


def verify():
    baseline = json.loads((BASE / "result.json").read_text())
    src = Path(baseline["dataset"])
    assert sha256(src / "inputs.json") == sha256(HIST / "inputs.json")
    assert sha256(src / "rows.parquet") == baseline["dataset_observations_sha256"]
    rows = HIST / "rows.parquet"
    ds = json.loads((HIST / "manifest.json").read_text())
    assert sha256(rows) == ds["rows_sha256"]
    before = pq.ParquetFile(src / "rows.parquet")
    after = pq.ParquetFile(rows)
    keys = [
        "audit_id",
        "price_at",
        "building",
        "unit_id",
        "open",
        "onefit_reference_unit_id",
    ]
    assert after.schema_arrow.names == before.schema_arrow.names + [
        "onefit_reference_unit_id"
    ]
    for a, b in zip(before.iter_batches(), after.iter_batches(), strict=True):
        for k in a.schema.names:
            alt = "onefit_reference_unit_id" if k == "unit_id" else k
            assert a.column(k).equals(b.column(alt)), k
    with duckdb.connect(config=DB) as db:
        setup(db)
        print(
            db.sql(f"""select count(*),count(distinct unit_id),count(distinct onefit_reference_unit_id),
            countif(unit_id<>onefit_reference_unit_id||'|bedrooms='||bedrooms::int::varchar)
            from '{rows}'""").fetchone(),
            flush=True,
        )
    frame = pq.read_table(rows, columns=keys).to_pandas()
    held = splits.one_fit_split(frame)
    with np.load(BASE / "pred_scores.npz") as z:
        assert np.array_equal(held, z["heldout"])
        assert np.array_equal(frame.audit_id.to_numpy()[held], z["listing"])
    print(int(held.sum()), "unchanged holdouts", ds["rows_sha256"])


if __name__ == "__main__":
    verify()
