import csv
import importlib.util
import json
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

spec = importlib.util.spec_from_file_location(
    "row_changes", Path(__file__).parents[2] / "ops" / "pipeline" / "row_changes.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def snapshot(folder, rows, ads):
    folder.mkdir()
    data = folder / "rows.parquet"
    meta = folder / "ads.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                dict(
                    listing_id=k, building=b, split_unit=u, bedrooms=n, latest_ask=rent
                )
                for k, b, u, n, rent in rows
            ]
        ),
        data,
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                dict(listing_id=k, response_id=r, in_rows=in_rows)
                for k, r, in_rows in ads
            ]
        ),
        meta,
    )
    entry = {
        "rows": {"path": data.name, "sha256": audit.digest(data), "rows": len(rows)},
        "ads_file": {"path": meta.name, "sha256": audit.digest(meta), "rows": len(ads)},
    }
    (folder / "catalog.ndjson").write_text(json.dumps(entry) + "\n")
    return data, meta, entry


@pytest.fixture
def builds(tmp_path):
    a = snapshot(
        tmp_path / "before",
        [
            ("1", "a", "1", 1, 2900),
            ("2", "a", "1", 1, 3000),
            ("3", "a", "3", None, 3300),
            ("4", "b", "1", 3, 4600),
            ("5", "b", "1", 4, 5000),
            ("6", "b", "2", 2, 3100),
            ("7", "a", "1", 1, 2900),
        ],
        [(str(i), i, i != 8) for i in range(1, 9)],
    )
    b = snapshot(
        tmp_path / "after",
        [
            ("1", "a", "1", 1, 2900),
            ("2", "a", "3", 1, 3000),
            ("3", "a", "3", 2, 3310),
            ("4", "b", "2", 3, 4600),
            ("5", "b", "2", 4, 5000),
            ("8", "b", "3", 2, 3200),
            ("9", "a", "2", 2, 3000),
        ],
        [(str(i), i * 10 if i == 3 else i, i != 7) for i in range(1, 10) if i != 6],
    )
    return a, b


def test_counts_nulls_moves_renumbering_and_no_price_disclosure(tmp_path, builds):
    a, b = builds
    out = tmp_path / "queue.csv"
    with duckdb.connect() as db:
        r = audit.compare(db, a, b, out)
    assert r["common_rows"] == 5
    assert r["history_pairs_on_common_rows"] == dict(retained=1, lost=1, gained=1)
    assert r["changed_fields"] == {
        "bedrooms": 1,
        "latest_ask": 1,
        "split_unit": 3,
        "+row": 2,
        "-row": 2,
    }
    assert r["changes"]["same_response"]["ads"] == 5
    assert r["changes"]["new_response"]["fields"] == dict(bedrooms=1, latest_ask=1)
    assert r["changes"]["new_ad"]["ads"] == 1 and r["changes"]["missing_ad"]["ads"] == 1
    with out.open() as f:
        q = list(csv.DictReader(f))
    assert q[1] == dict(
        listing_id="3", source="new_response", fields="bedrooms|latest_ask"
    )
    assert "3310" not in out.read_text()
    with duckdb.connect() as db, pytest.raises(FileExistsError):
        audit.compare(db, a, b, out)


def test_no_changes(builds):
    a, _ = builds
    with duckdb.connect() as db:
        r = audit.compare(db, a, a)
    assert r["changes"] == {}
    assert r["history_pairs_on_common_rows"] == dict(retained=4, lost=0, gained=0)


def test_reject_overlapping_exports_and_tampered_ads(builds):
    (data, meta, entry), _ = builds
    assert audit.resolve(data) == (data, meta, entry)
    with (data.parent / "catalog.ndjson").open("a") as f:
        f.write(json.dumps(entry) + "\n")
        f.write(
            json.dumps(
                entry | {"ads_file": {"path": "another.parquet", "sha256": "other"}}
            )
            + "\n"
        )
        f.write('{"partial":')
    with pytest.raises(ValueError, match="distinct ads"):
        audit.resolve(data)
    assert audit.resolve(data, meta.name) == (data, meta, entry)
    meta.write_bytes(b"stale")
    with pytest.raises(ValueError, match="differs"):
        audit.resolve(data, meta.name)


@pytest.mark.parametrize("invalid", ["duplicate", "count", "mismatch", "missing"])
def test_invalid_membership(tmp_path, invalid):
    rows = [("1", "a", "a", 1, 3000), ("2", "a", "b", 2, 3100)]
    ads = [("1", 1, True), ("2", 2, True)]
    if invalid == "duplicate":
        rows[1] = rows[0]
    if invalid == "missing":
        ads.pop()
    if invalid == "mismatch":
        ads[0] = ("1", 1, False)
    a = snapshot(tmp_path / "before", rows, ads)
    if invalid == "count":
        a[2]["rows"]["rows"] += 1
    with duckdb.connect() as db, pytest.raises(ValueError):
        audit.compare(db, a, a)
