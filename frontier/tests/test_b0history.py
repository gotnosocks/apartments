"""The research grouping is a subdivision and cannot change any other field."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier import b0history as trial
from rentfrontier.b0data import sha256


def source(tmp_path, ids, beds, dtype=pa.string()):
    src = tmp_path / "control"
    src.mkdir()
    p = src / "rows.parquet"
    pq.write_table(
        pa.table(
            {
                "unit_id": pa.array(ids, type=dtype),
                "bedrooms": beds,
                "audit_id": list(range(len(ids))),
                "y": [1.25] * len(ids),
            }
        ),
        p,
    )
    (src / "inputs.json").write_text("{}")
    (src / "manifest.json").write_text(json.dumps({"rows_sha256": sha256(p)}))
    return src


@pytest.mark.parametrize("dtype", [pa.string(), pa.large_string()])
def test_round_trip_and_no_overwrite(tmp_path, dtype):
    src = source(tmp_path, ["a", "a", "a", "b"], [0.0, 1.0, 0.0, 0.0], dtype)
    out = tmp_path / "new"
    manifest = trial.build(src, out)
    old = pq.read_table(src / "rows.parquet")
    new = pq.read_table(out / "rows.parquet")
    assert new["unit_id"].to_pylist() == [
        "a|bedrooms=0",
        "a|bedrooms=1",
        "a|bedrooms=0",
        "b|bedrooms=0",
    ]
    assert new[trial.REFERENCE].equals(old["unit_id"])
    assert new.select(["audit_id", "bedrooms", "y"]).equals(
        old.select(["audit_id", "bedrooms", "y"])
    )
    assert manifest["rows_sha256"] == sha256(out / "rows.parquet")
    assert manifest["history_trial"]["source_rows"] == sha256(src / "rows.parquet")
    assert (out / "inputs.json").read_bytes() == (src / "inputs.json").read_bytes()
    with pytest.raises(FileExistsError):
        trial.build(src, out)
    with pytest.raises(ValueError, match="already"):
        trial.build(out, tmp_path / "twice")


@pytest.mark.parametrize(
    "unit,bed", [(None, 1), ("a", None), ("a|bedrooms=1", 1), ("a", -1), ("a", 1.5)]
)
def test_invalid_never_installed(tmp_path, unit, bed):
    src = source(tmp_path, ["a", unit], [1, bed])
    out = tmp_path / "trial"
    with pytest.raises(ValueError):
        trial.build(src, out)
    assert not out.exists()


def test_hash_mismatch(tmp_path):
    src = source(tmp_path, ["u"], [2])
    (src / "rows.parquet").write_bytes(b"edited")
    with pytest.raises(ValueError, match="manifest"):
        trial.build(src, tmp_path / "trial")


def test_preserved_layout_keeps_prior_marks(tmp_path):
    import numpy as np
    import pandas as pd

    from rentfrontier import drift_building_bedtext_layout as layout
    from rentfrontier import drift_building_bedtext_layout_range as ranges

    ids = ["a", "a~1", "a", "a", "a~01", "a~manual", "a~manual~1"]
    beds = [1, 2, 2, 1, 2, 1, 2]
    src = source(tmp_path, ids, beds)
    out = tmp_path / "new"
    result = trial.build(src, out, preserve_layout=True)
    assert result["history_trial"]["preserve_layout"]
    rows = pq.read_table(out / "rows.parquet").to_pandas()
    assert rows.unit_id.tolist() == [
        "a~01",
        "a~102",
        "a~02",
        "a~01",
        "a~0102",
        "a~manual~01",
        "a~manual~102",
    ]
    rows["building"] = "x"
    rows["full_baths"] = [1, 1, 2, 2, 2, 1, 2]
    rows["half_baths"] = 0
    rows["price_at"] = pd.date_range("2025-01-01", periods=len(rows))
    old = rows.assign(unit_id=ids)
    train = np.array([True, True, False, True, False, True, False])
    for extract in (layout.previous, ranges.earlier_range):
        pd.testing.assert_frame_equal(extract(old, train), extract(rows, train))
    assert ranges.marks(rows, train).any(axis=1).sum() >= 3


@pytest.mark.parametrize("unit,beds", [("a\n", 1), ("a", 100), ("a", -1)])
def test_layout_piece_rejects_lossy_ids(unit, beds):
    with pytest.raises(ValueError, match="layout"):
        trial.layout_piece(unit, beds)
