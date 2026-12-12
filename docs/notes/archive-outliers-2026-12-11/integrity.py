"""Assert exact treatment scope, including row order, time and targets."""

import csv
import json
from pathlib import Path
import argparse
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
from sample import BASE, OUT
from rentfrontier.b0data import sha256


def check(ds):
    result = json.loads((BASE / "result.json").read_text())
    root = Path(result["dataset"])
    assert sha256(ds / "inputs.json") == sha256(root / "inputs.json")
    assert sha256(root / "rows.parquet") == result["dataset_observations_sha256"]
    orig = pq.ParquetFile(root / "rows.parquet")
    new = pq.ParquetFile(ds / "rows.parquet")
    assert orig.schema_arrow == new.schema_arrow
    edits = {
        r["listing_id"]: float(r["value"])
        for r in csv.DictReader((OUT / "changes.csv").read_text().splitlines())
    }
    assert len(edits) == 4766
    seen = set()
    held = np.load(BASE / "pred_scores.npz")["heldout"]
    n = 0
    changed_held = 0
    for a, b in zip(orig.iter_batches(), new.iter_batches(), strict=True):
        assert a.num_rows == b.num_rows
        for k in a.schema.names:
            if k in ("bed_text", "bed_text_fewer"):
                continue
            x, y = a.column(k), b.column(k)
            if not x.equals(y):
                assert pa.types.is_floating(x.type) and x.is_null().equals(
                    y.is_null()
                ), k
                np.testing.assert_equal(x.to_numpy(), y.to_numpy())
        changed = pc.is_in(a.column("listing_id"), value_set=pa.array(list(edits)))
        assert (
            a.filter(pc.invert(changed))
            .select(["bed_text", "bed_text_fewer"])
            .equals(b.filter(pc.invert(changed)).select(["bed_text", "bed_text_fewer"]))
        )
        for i in pc.indices_nonzero(changed).to_pylist():
            k = a.column("listing_id")[i].as_py()
            assert k not in seen
            assert (
                a.column("bed_text")[i].as_py() is None
                and not a.column("bed_text_fewer")[i].as_py()
            )
            assert (
                b.column("bed_text")[i].as_py()
                == edits[k]
                == a.column("bedrooms")[i].as_py() - 0.5
            )
            assert b.column("bed_text_fewer")[i].as_py()
            changed_held += int(held[n + i])
            seen.add(k)
        n += a.num_rows
    assert n == len(held) == 2719218 and seen == set(edits) and changed_held == 354
    print(n, "rows,", len(seen), "text-only changes,", changed_held, "held out")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    check(p.parse_args().dataset)
