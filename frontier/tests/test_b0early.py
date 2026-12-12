"""Restore eligible first asks that predate a carried heldout posting."""

import json
from datetime import UTC, date, datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier import b0early as trial
from rentfrontier.b0data import sha256


def fixtures(tmp_path, *, pipeline_rows=None, source_rows=None):
    src = tmp_path / "source"
    src.mkdir(parents=True)
    pipeline = tmp_path / "pipeline-rows.parquet"
    pipeline_rows = pipeline_rows or [
        {
            "listing_id": 101,
            "asking_rent": 2400.0,
            "price_at": datetime(2025, 1, 1, 23, tzinfo=UTC),
            "months_free": None,
            "lease_term": None,
        },
        {
            "listing_id": 102,
            "asking_rent": 2500.0,
            "price_at": datetime(2025, 1, 2, 12, tzinfo=UTC),
            "months_free": 1.0,
            "lease_term": "12 months",
        },
    ]
    pq.write_table(
        pa.Table.from_pylist(
            pipeline_rows,
            schema=pa.schema(
                [
                    ("listing_id", pa.int64()),
                    ("asking_rent", pa.float64()),
                    ("price_at", pa.timestamp("us", tz="UTC")),
                    ("months_free", pa.float64()),
                    ("lease_term", pa.string()),
                ]
            ),
        ),
        pipeline,
    )
    source_rows = source_rows or [
        {
            "listing_id": "101",
            "building": "A",
            "unit_id": "1",
            "price_at": datetime(2025, 1, 1, 23, tzinfo=UTC),
            "latest_day": date(2025, 1, 12),
            "carried_heldout": False,
            "latest_ask": 2600.0,
            "first_ask": 2400.0,
            "first_day": date(2025, 1, 1),
            "final_day": date(2025, 1, 12),
            "latest_day_how": "latest",
            "latest_ask_how": "latest",
            "open": False,
            "payload": "keep-101",
        },
        {
            "listing_id": "102",
            "building": "A",
            "unit_id": "1",
            "price_at": datetime(2025, 1, 2, 12, tzinfo=UTC),
            "latest_day": date(2025, 1, 12),
            "carried_heldout": False,
            "latest_ask": 2700.0,
            "first_ask": 2500.0,
            "first_day": date(2025, 1, 2),
            "final_day": date(2025, 1, 12),
            "latest_day_how": "latest",
            "latest_ask_how": "latest",
            "open": False,
            "payload": "drop-102",
        },
        {
            "listing_id": "200",
            "building": "A",
            "unit_id": "1",
            "price_at": datetime(2025, 1, 10, 9, tzinfo=UTC),
            "latest_day": date(2025, 1, 10),
            "carried_heldout": True,
            "latest_ask": 3000.0,
            "first_ask": 3000.0,
            "first_day": date(2025, 1, 10),
            "final_day": date(2025, 1, 10),
            "latest_day_how": "latest",
            "latest_ask_how": "latest",
            "open": True,
            "payload": "test-row",
        },
    ]
    schema = pa.schema(
        [
            ("listing_id", pa.string()),
            ("building", pa.string()),
            ("unit_id", pa.string()),
            ("price_at", pa.timestamp("us", tz="UTC")),
            ("latest_day", pa.date32()),
            ("carried_heldout", pa.bool_()),
            ("latest_ask", pa.float64()),
            ("first_ask", pa.float64()),
            ("first_day", pa.date32()),
            ("final_day", pa.date32()),
            ("latest_day_how", pa.string()),
            ("latest_ask_how", pa.string()),
            ("open", pa.bool_()),
            ("payload", pa.string()),
        ]
    )
    rows_path = src / "rows.parquet"
    pq.write_table(pa.Table.from_pylist(source_rows, schema=schema), rows_path)
    (src / "manifest.json").write_text(
        json.dumps(
            {
                "rows": len(source_rows),
                "rows_sha256": sha256(rows_path),
                "build": {"rows": {"path": str(pipeline), "sha256": sha256(pipeline)}},
            }
        )
    )
    return src, pipeline


def test_restores_only_late_predecessor_with_untreated_first_ask(tmp_path):
    src, pipeline = fixtures(tmp_path)
    out = tmp_path / "early"

    manifest = trial.build(src, out)

    before = pq.read_table(src / "rows.parquet")
    after = pq.read_table(out / "rows.parquet")
    assert after.schema == before.schema
    assert after.column_names == before.column_names
    assert after["listing_id"].to_pylist() == ["101", "200"]
    assert after["payload"].to_pylist() == ["keep-101", "test-row"]
    restored = after.slice(0, 1).to_pylist()[0]
    assert restored["latest_ask"] == restored["first_ask"] == 2400.0
    assert restored["latest_day"] == restored["final_day"] == restored["first_day"]
    assert (
        restored["latest_day_how"] == restored["latest_ask_how"] == "first, before test"
    )
    assert manifest["rows_sha256"] == sha256(out / "rows.parquet")
    assert manifest["build"]["rows"] == {
        "path": str(pipeline),
        "sha256": sha256(pipeline),
    }
    with pytest.raises(ValueError):
        trial.build(out, tmp_path / "again")


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows[0].update(first_ask=0.0),
        lambda rows: rows[0].update(first_ask=float("inf")),
        lambda rows: rows[0].update(first_day=None),
        lambda rows: rows[0].update(first_day=date(2025, 1, 3)),
        lambda rows: rows[0].update(open=True),
    ],
)
def test_rejects_invalid_late_first_ask_or_open_ad(tmp_path, change):
    rows = fixtures(tmp_path)[0]
    source_rows = pq.read_table(rows / "rows.parquet").to_pylist()
    change(source_rows)
    # Rebuild through the fixture helper so the source hash remains valid.
    pipeline = pq.read_table(tmp_path / "pipeline-rows.parquet").to_pylist()
    src, _ = fixtures(
        tmp_path / "replacement", pipeline_rows=pipeline, source_rows=source_rows
    )
    with pytest.raises(ValueError):
        trial.build(src, tmp_path / "bad")


@pytest.mark.parametrize("match", ["missing", "duplicate"])
def test_requires_unique_pipeline_row_match(tmp_path, match):
    pipeline_rows = [
        {
            "listing_id": 101,
            "asking_rent": 2400.0,
            "price_at": datetime(2025, 1, 1, 23, tzinfo=UTC),
            "months_free": None,
            "lease_term": None,
        }
    ]
    if match == "duplicate":
        pipeline_rows *= 2
    if match == "missing":
        pipeline_rows[0]["listing_id"] = 999
    src, _ = fixtures(tmp_path, pipeline_rows=pipeline_rows)
    with pytest.raises(ValueError):
        trial.build(src, tmp_path / "bad")


def test_rejects_wrong_pipeline_hash(tmp_path):
    src, pipeline = fixtures(tmp_path)
    pipeline.write_bytes(b"changed")
    with pytest.raises(ValueError):
        trial.build(src, tmp_path / "bad")
