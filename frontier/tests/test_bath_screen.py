"""The bath review queue must ignore rents, future listings and held-out ads."""

import json
from datetime import UTC, datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier import bath_screen as screen
from rentfrontier.b0data import sha256


@pytest.mark.parametrize(
    "description, expected",
    [
        ("Large two-bedroom, ONE full bath.", "1"),
        ("Three beds / two‑bathroom apartment", "2"),
        ("Large 2BR/2BA. There are 2 full baths.", "2"),
        ("1/2 block to the train. Two baths, the second bath en suite.", "2"),
        ("One bath on this level, second bath downstairs", "ambiguous"),
        ("3 Bed 1 bath upstairs, kitchen and 1 bath downstairs", "ambiguous"),
        ("One and two-bedroom units, with 2 baths", "ambiguous"),
        ("One bedroom with shower and tub", "unstated"),
        (None, "unstated"),
        ("2.5 bathrooms", "ambiguous"),
        ("1.5 baths", "ambiguous"),
        ("2 1/2 BA", "ambiguous"),
        ("1½ bathrooms", "ambiguous"),
        ("one bath and a powder room", "ambiguous"),
        ("Two baths, one half bath", "ambiguous"),
        ("one and two bath homes", "ambiguous"),
        ("Not a two-bath layout.", "ambiguous"),
        ("Choose from many layouts with 2 baths.", "ambiguous"),
        ("Other units with 1 bathroom available.", "ambiguous"),
        ("1 bedroom 1 bath or 2 bedrooms 2 baths", "ambiguous"),
        ("3 baths, including 2 full baths", "ambiguous"),
    ],
)
def test_stated_full_count(description, expected):
    assert screen.bath_text(description) == expected


def ad(i, baths, *, day=None, beds=1, unit="u", building="b", half=0):
    return dict(
        listing_id=str(i),
        building=building,
        unit_id=unit,
        price_at=datetime(2026, 1, day or i, tzinfo=UTC),
        bedrooms=beds,
        full_baths=baths,
        half_baths=half,
    )


def test_history_uses_only_strictly_earlier_adjacent_ads_of_the_same_unit():
    history = [
        ad(1, 2),
        ad(2, 2),
        ad(3, 2, unit="u~1"),
        ad(4, 2, building="other"),
        ad(5, 1),
        ad(6, 2, beds=2),
        ad(7, None, beds=2),
        ad(8, 1, beds=2),
        ad(9, 2, day=9, beds=2),
        ad(10, 2, day=9, beds=2),
        ad(11, 1, beds=2),
        ad(12, 2, unit=None),
        ad(13, 1, unit=None),
    ]
    [pair] = screen.pairs(pa.Table.from_pylist(history[::-1]))
    assert pair["later_id"] == "5" and pair["prior_id"] == "2"
    assert pair["earlier_id"] == "1" and pair["prior_two_agree"]
    assert [pair] == screen.pairs(pa.Table.from_pylist(history[:5]))


def test_evidence_needs_independent_prior_counts_and_known_half_baths():
    [pair] = screen.pairs(pa.Table.from_pylist([ad(1, 2), ad(2, 2), ad(3, 1)]))
    texts = {"2": {"description": "2ba"}, "3": {"description": "2 full baths"}}
    hit = screen.evidence(pair, texts)
    assert hit["support"] == "prior" and hit["priority"]
    for updates in (
        {"prior_half": 1},
        {"earlier_half": None},
        {"prior_two_agree": False},
    ):
        assert not screen.evidence(pair | updates, texts)["priority"]
    assert screen.evidence(pair, {})["support"] == "unresolved"
    assert screen.evidence(pair, {"2": texts["2"]})["support"] == "unresolved"


@pytest.fixture
def build(tmp_path):
    ids = ["1", "2", "3", "4"]
    ads = pa.table(
        {
            "listing_id": ids,
            "exclusion_reasons": pa.array([[]] * 4, type=pa.list_(pa.string())),
        }
    )
    records = []
    for i, status, text in (
        (1, "ACTIVE", "Two baths"),
        (2, "ACTIVE", "Two baths"),
        (2, "ACTIVE", "Two full baths at $9,999"),
        (2, "RENTED", "1 bath"),
        (3, "ACTIVE", "One bath"),
        (4, "RENTED", "Two baths"),
    ):
        records.append(
            dict(
                listing_id=i,
                response_id=len(records),
                last_collected_at=float(len(records)),
                raw_listing_json=json.dumps({"status": status, "description": text}),
            )
        )

    def write(name, table):
        path = tmp_path / (name + ".parquet")
        pq.write_table(table, path)
        return {"path": str(path), "sha256": sha256(path), "rows": len(table)}

    files = dict(
        ads=write("ads", ads),
        records=write("records", pa.Table.from_pylist(records)),
    )
    rows = pa.Table.from_pylist([ad(1, 2), ad(2, 2), ad(3, 1), ad(4, 1)])
    raw = rows.append_column("split_unit", rows["unit_id"]).set_column(
        2, "unit_id", pa.array(ids)
    )
    entry = dict(
        code={"clean": True},
        rows=write("raw", raw),
        ads_file=files["ads"],
        records=files["records"],
    )
    (tmp_path / "catalog.ndjson").write_text(json.dumps(entry) + "\n")
    digest = write("rows", rows)["sha256"]
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(build=files, rows_sha256=digest))
    )
    result = dict(dataset=str(tmp_path), dataset_observations_sha256=digest)
    (tmp_path / "result.json").write_text(json.dumps(result))
    np.savez(tmp_path / "posterior.npz", heldout=[False, False, True, False])
    return tmp_path


def test_run_filters_before_lag_and_reads_latest_active_else_latest(build):
    out = build / "out"
    info = screen.screen(out, run=build)
    assert info["held_out"] == 1 and info["rows"] == 3 and info["priority"] == 1
    path = out / "flips.jsonl"
    assert sha256(path) == info["queue_sha256"]
    assert "9,999" not in path.read_text()
    hit = json.loads(path.read_text())
    assert hit["prior_id"] == "2" and hit["later_id"] == "4"
    assert hit["prior_record"] == "last_active" and hit["later_record"] == "latest"
    assert hit["earlier_id"] == "1"
    with pytest.raises(FileExistsError):
        screen.screen(out, run=build)


def test_catalog_checks_split_unit_and_keeps_unresolved_hits(build):
    out = build / "all"
    info = screen.screen(out, catalog=build)
    assert info["source"] == "whole_build" and info["rows"] == 4
    assert info["support"] == {"unresolved": 1}
    hit = json.loads((out / "flips.jsonl").read_text())
    assert hit["later_id"] == "3" and hit["unit_id"] == "u"


def test_refuse_mask_mismatch_and_changed_snapshot(build):
    np.savez(build / "posterior.npz", heldout=[False, True])
    with pytest.raises(ValueError, match="mask"):
        screen.screen(build / "wrong-mask", run=build)
    (build / "rows.parquet").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="dataset rows"):
        screen.screen(build / "wrong-rows", run=build)
