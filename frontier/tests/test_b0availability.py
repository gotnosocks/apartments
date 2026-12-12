"""Availability filtering removes only training ads with late ask dates."""

import json
from datetime import UTC, date, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier import b0availability as trial
from rentfrontier.b0data import sha256


def source(tmp_path, rows, *, mask_type=pa.bool_()):
    src = tmp_path / "control"
    src.mkdir(parents=True)
    schema = pa.schema(
        [
            ("listing_id", pa.string()),
            ("building", pa.string()),
            ("unit_id", pa.string()),
            ("price_at", pa.timestamp("us", tz="UTC")),
            ("latest_day", pa.date32()),
            ("carried_heldout", mask_type),
            ("price", pa.float64()),
            ("payload", pa.string()),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    path = src / "rows.parquet"
    pq.write_table(table, path)
    (src / "inputs.json").write_text('{"fixture":true}')
    (src / "manifest.json").write_text(
        json.dumps({"rows": len(rows), "rows_sha256": sha256(path)})
    )
    return src


def row(listing_id, building, unit, price_at, latest_day, heldout=False, price=1000):
    return {
        "listing_id": listing_id,
        "building": building,
        "unit_id": unit,
        "price_at": datetime(2025, 1, price_at, 12, tzinfo=UTC),
        "latest_day": date(2025, 1, latest_day),
        "carried_heldout": heldout,
        "price": price,
        "payload": listing_id,
    }


def example_rows():
    return [
        row("early", "A", "1", 1, 2),
        row("test-a", "A", "1", 10, 20, True),
        row("same-day", "A", "1", 2, 10),
        row("other-building", "B", "1", 10, 20),
        row("late", "A", "1", 3, 11),
        row("test-b", "A", "1", 12, 21, True),
        row("unmatched", "A", "2", 30, 30),
    ]


def test_filtering_order_schema_manifest_and_counts(tmp_path):
    src = source(tmp_path, example_rows())
    out = tmp_path / "available"
    manifest = trial.build(src, out)

    old = pq.read_table(src / "rows.parquet")
    new = pq.read_table(out / "rows.parquet")
    assert new["listing_id"].to_pylist() == [
        "early",
        "test-a",
        "other-building",
        "test-b",
        "unmatched",
    ]
    assert new.schema == old.schema
    assert new["carried_heldout"].to_pylist() == [False, True, False, True, False]
    assert {"excluded": 2, "affected": 1, "heldout": 2}.items() <= manifest[
        "availability"
    ].items()
    assert new.equals(old.take([0, 1, 3, 5, 6]))
    assert manifest["rows"] == 5
    assert manifest["rows_sha256"] == sha256(out / "rows.parquet")
    assert (out / "inputs.json").read_bytes() == (src / "inputs.json").read_bytes()
    with pytest.raises(FileExistsError):
        trial.build(src, out)
    with pytest.raises(ValueError, match="already"):
        trial.build(out, tmp_path / "twice")


def test_filter_mask_ignores_price_and_heldout_latest_day(tmp_path):
    baseline = source(tmp_path, example_rows())
    changed_rows = example_rows()
    for item in changed_rows:
        item["price"] = 987654.0
        if item["carried_heldout"]:
            item["latest_day"] = date(2025, 1, 31)
    changed = source(tmp_path / "changed", changed_rows)

    outs = [tmp_path / "base-out", tmp_path / "changed-out"]
    trial.build(baseline, outs[0])
    trial.build(changed, outs[1])
    ids = [pq.read_table(p / "rows.parquet")["listing_id"].to_pylist() for p in outs]
    assert ids[0] == ids[1]


@pytest.mark.parametrize(
    "mutate,mask_type",
    [
        (lambda rows: rows[0].update(listing_id=None), pa.bool_()),
        (lambda rows: rows[0].update(building=None), pa.bool_()),
        (lambda rows: rows[0].update(unit_id=None), pa.bool_()),
        (lambda rows: rows[0].update(latest_day=None), pa.bool_()),
        (lambda rows: rows[1].update(listing_id=rows[0]["listing_id"]), pa.bool_()),
        (lambda rows: [r.update(carried_heldout=False) for r in rows], pa.bool_()),
        (
            lambda rows: [
                r.update(carried_heldout=int(r["carried_heldout"])) for r in rows
            ],
            pa.int64(),
        ),
        (lambda rows: rows[0].update(carried_heldout=None), pa.bool_()),
        (lambda rows: rows[0].update(price_at=None), pa.bool_()),
        (lambda rows: rows[0].update(price_at=rows[1]["price_at"]), pa.bool_()),
    ],
)
def test_invalid_input_is_not_installed(tmp_path, mutate, mask_type):
    rows = example_rows()
    mutate(rows)
    src = source(tmp_path, rows, mask_type=mask_type)
    out = tmp_path / "bad-out"
    with pytest.raises(ValueError):
        trial.build(src, out)
    assert not out.exists()


def test_hash_mismatch(tmp_path):
    src = source(tmp_path, example_rows())
    (src / "rows.parquet").write_bytes(b"edited")
    with pytest.raises(ValueError, match="manifest"):
        trial.build(src, tmp_path / "out")
    assert not (tmp_path / "out").exists()
