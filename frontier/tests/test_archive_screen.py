"""Regression checks for the historical review screen."""

import hashlib
import json
from datetime import date

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier.archive_screen import compute, screen


def listing(k, building, ask=3000, day=1, **overrides):
    return dict(
        dict(
            listing_id=str(k),
            building=building,
            split_unit="1a",
            latest_ask=ask,
            price_at=date(2025, 1, day),
            neighbourhood="Village",
            bedrooms=2,
            full_baths=1,
            square_feet=500,
            months_free=None,
        ),
        **overrides,
    )


def table(tmp_path, rows):
    path = tmp_path / "rows.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    with duckdb.connect() as db:
        compute(db, path)
        return {
            r["listing_id"]: r
            for r in db.sql("select * from screen").to_arrow_table().to_pylist()
        }


def test_leave_whole_building_out_and_midrank(tmp_path):
    data = [
        listing(i, "a", price) for i, price in enumerate([1000, 2000, 3000, 4000, 5000])
    ]
    data.extend(
        listing(100 + i, "b", ask)
        for i, ask in enumerate([2000] * 10 + [3000] * 60 + [4000] * 30)
    )
    data.extend(
        [
            listing("other", "c", neighbourhood="Soho"),
            listing("old", "c", price_at=date(2024, 1, 1)),
            listing("studio", "c", bedrooms=0),
        ]
    )
    rows = table(tmp_path, data)
    assert len(rows) == len(data)
    assert rows["0"]["peers"] == 100
    assert [rows[str(i)]["pct"] for i in range(5)] == [0, 0.05, 0.4, 0.85, 1]
    assert [rows[str(i)]["stratum"] for i in range(5)] == [
        "low",
        "ordinary",
        "ordinary",
        "ordinary",
        "high",
    ]
    assert rows["100"]["peers"] == 5 and rows["100"]["stratum"] == "sparse"
    assert rows["old"]["pct"] is None and rows["old"]["stratum"] == "sparse"


def test_history_is_local_and_never_breaks_a_date_tie(tmp_path):
    rows = table(
        tmp_path,
        [
            listing(1, "a"),
            listing(2, "a", day=2, bedrooms=1, full_baths=2, square_feet=650),
            listing(3, "a", day=3, bedrooms=1, full_baths=1, square_feet=645),
            listing(4, "a", day=4),
            listing(5, "a", day=4),
            listing(6, "a", day=5),
            listing(7, "a", day=6, split_unit="other"),
            listing(8, "b", day=7),
        ],
    )
    assert rows["2"]["bed_change"] and rows["2"]["area_change"]
    assert not rows["2"]["bath_change"]
    assert rows["3"]["bath_change"] and not rows["3"]["area_change"]
    assert {k for k, r in rows.items() if r["has_prior"]} == {"2", "3"}


def test_catalog_checks_membership_and_writes_once(tmp_path):
    def save(name, rows):
        path = tmp_path / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        return dict(
            path=path.name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            rows=len(rows),
        )

    entry = dict(code=dict(clean=True), rows=save("rows", [listing(1, "a")]))
    out = tmp_path / "report"

    def catalog(k):
        entry["ads_file"] = save(
            "ads",
            [
                dict(
                    listing_id=k,
                    in_rows=True,
                    fate="kept",
                    label_fate=None,
                    ledger_entries=[],
                )
            ],
        )
        (tmp_path / "catalog.ndjson").write_text(json.dumps(entry) + "\n")

    catalog("wrong")
    with pytest.raises(ValueError, match="disagree"):
        screen(out, tmp_path)
    assert not out.exists()
    catalog("1")
    assert screen(out, tmp_path)["strata"] == {"sparse": 1}
    assert pq.read_table(out / "screen.parquet")["listing_id"].to_pylist() == ["1"]
    with pytest.raises(FileExistsError):
        screen(out, tmp_path)
