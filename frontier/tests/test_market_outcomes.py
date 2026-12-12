"""A later outcome is never an earlier input, even for an ad seen repeatedly."""

import json
from datetime import UTC, date, datetime, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier import market_outcomes as mo

DAY = date(2026, 12, 5)
FIRST = DAY - timedelta(days=9)
END = DAY + timedelta(days=3)
LATER = DAY + timedelta(days=6)


def stamp(day):
    return datetime(day.year, day.month, day.day, 15, tzinfo=UTC)


def event(day, status):
    return {"changedAt": stamp(day).isoformat(), "status": status}


def item():
    return dict(
        listing_id="7",
        raw_id="7",
        raw_status="RENTED",
        earlier_status="ACTIVE",
        later_status="RENTED",
        prior_response_id=10,
        later_response_id=11,
        prior_at=stamp(DAY).timestamp(),
        later_at=stamp(LATER).timestamp(),
        record_at=stamp(LATER).timestamp(),
        included=True,
        same_identity=True,
        same_layout=True,
        open_on_page=1,
        first_day=FIRST,
        later_first=FIRST,
        off_day=END,
        final_day=END,
        ask=2550.0,
        matches=1,
        intermediate_exit=False,
        changes=json.dumps([event(END, "RENTED"), event(FIRST, "ACTIVE")]),
    )


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({}, "observed"),
        ({"prior_at": stamp(DAY - timedelta(days=1)).timestamp()}, "observed"),
        (
            {"prior_at": stamp(DAY + timedelta(days=1)).timestamp()},
            "outside_capture_window",
        ),
        ({"open_on_page": 2}, "multiple_open_ads"),
        ({"later_response_id": None}, "no_fresh_answer"),
        ({"ask": 0}, "invalid_ask"),
        ({"ask": None}, "invalid_ask"),
        ({"ask": -50}, "invalid_ask"),
        ({"off_day": LATER + timedelta(days=1)}, "unconfirmed_exit"),
        (
            {
                "changes": json.dumps(
                    [
                        event(FIRST, "ACTIVE"),
                        event(END, "IN_CONTRACT"),
                        event(END, "RENTED"),
                    ]
                )
            },
            "invalid_history",
        ),
        ({"earlier_status": "TEMPORARILY_OFF_MARKET"}, "paused"),
        (
            {"prior_at": stamp(DAY - timedelta(days=2)).timestamp()},
            "outside_capture_window",
        ),
        ({"first_day": LATER}, "invalid_start"),
        ({"later_at": None}, "missing"),
        ({"later_status": "ACTIVE"}, "still_open"),
        ({"later_status": "IN_CONTRACT"}, "unresolved"),
        ({"included": False}, "later_ineligible"),
        ({"later_response_id": 10}, "no_fresh_answer"),
        ({"same_identity": None}, "identity_changed_or_unknown"),
        ({"same_layout": False}, "layout_changed_or_unknown"),
        ({"later_first": DAY}, "start_changed"),
        ({"off_day": DAY}, "unconfirmed_exit"),
        ({"final_day": LATER}, "ask_outside_episode"),
        ({"ask": float("nan")}, "invalid_ask"),
        ({"matches": 2}, "capture_mismatch"),
        ({"record_at": stamp(END).timestamp()}, "capture_mismatch"),
        ({"raw_id": "77"}, "capture_mismatch"),
        ({"raw_status": "ACTIVE"}, "capture_mismatch"),
        ({"changes": "[]"}, "invalid_history"),
        ({"changes": "bad"}, "invalid_history"),
        (
            {
                "changes": json.dumps(
                    [
                        event(FIRST, "ACTIVE"),
                        event(DAY, "DELISTED"),
                        event(DAY + timedelta(days=1), "ACTIVE"),
                        event(END, "RENTED"),
                    ]
                )
            },
            "reopened",
        ),
    ],
)
def test_guards(change, why):
    assert mo.classify(item() | change, DAY) == why


def fixture_market(path, later):
    day = LATER if later else DAY
    path.mkdir()
    rows, ads, records = [], [], []
    for i in range(1, 5):
        opened = i != 4 and (not later or i == 3)
        status = "ACTIVE" if opened else "RENTED"
        lid = str(i)
        rows.append(
            dict(
                listing_id=lid,
                status=status,
                open=opened,
                building="b",
                first_day=FIRST,
                off_day=None if opened else END,
                final_day=FIRST,
                bedrooms=1.0,
                full_baths=1.0,
                half_baths=0.0,
                latest_ask=2550.0 if later else 2700.0,
            )
        )
        ads.append(
            dict(
                listing_id=lid,
                status=status,
                building_id="b",
                response_id=i + 10 * later,
                page=f"b/{lid}",
                unit_id="u" if not later or i != 2 else "other",
                square_feet=700,
                first_day=FIRST,
                off_day=None if opened else END,
                fetched=stamp(day),
            )
        )
        raw = dict(id=i, status=status, statusChanges=json.loads(item()["changes"]))
        records.append(
            dict(
                listing_id=i,
                collected_at=stamp(day).timestamp(),
                last_collected_at=stamp(day).timestamp(),
                raw_listing_json=json.dumps(raw),
            )
        )

    def write(name, values):
        file = path / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist(values), file)
        return dict(path=str(file), sha256=mo.sha256(file))

    rowfile = write("rows", rows)
    adfile = write("ads", ads)
    recfile = write("records", records)
    m = dict(
        rows=len(rows),
        rows_sha256=rowfile["sha256"],
        build=dict(ads=adfile, records=recfile),
        market=dict(
            ads=adfile["path"],
            ads_sha256=adfile["sha256"],
            scoring_day=str(day),
            backtest=False,
            open=sum(r["open"] for r in rows),
        ),
    )
    (path / "manifest.json").write_text(json.dumps(m))
    return path


def test_outcomes_do_not_rewrite_or_expose_features(tmp_path):
    early = fixture_market(tmp_path / "early", False)
    late = fixture_market(tmp_path / "late", True)
    out = tmp_path / "results"
    before = {p: mo.sha256(p) for p in tmp_path.glob("*/*")}
    result = mo.build(early, late, out)
    assert result["open"] == 3
    saved = pq.read_table(out / "outcomes.parquet")
    assert saved.schema == mo.SCHEMA
    assert saved["off_day"].to_pylist() == [END, None, None]
    assert saved["listing_id"].to_pylist() == ["1", "2", "3"]
    assert saved["followup_ask"].to_pylist() == [2550.0, None, None]
    assert saved["reason"].to_pylist() == [
        "observed",
        "identity_changed_or_unknown",
        "still_open",
    ]
    assert all(mo.sha256(p) == sha for p, sha in before.items())
    assert not (out / "rows.parquet").exists()
    with pytest.raises(FileExistsError):
        mo.build(early, late, out)
    with pytest.raises(ValueError, match="later market day"):
        mo.build(late, early, tmp_path / "bad")
    (late / "ads.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest"):
        mo.build(early, late, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_repeated_page_and_inconsistent_source(tmp_path):
    early = fixture_market(tmp_path / "early", False)
    late = fixture_market(tmp_path / "late", True)
    ads = early / "ads.parquet"
    manifest = early / "manifest.json"
    records = pq.read_table(ads).to_pylist()

    def rewrite():
        pq.write_table(pa.Table.from_pylist(records), ads)
        m = json.loads(manifest.read_text())
        m["market"]["ads_sha256"] = m["build"]["ads"]["sha256"] = mo.sha256(ads)
        manifest.write_text(json.dumps(m))

    records[2]["page"] = records[0]["page"]
    rewrite()
    out = tmp_path / "out"
    mo.build(early, late, out)
    data = pq.read_table(out / "outcomes.parquet")
    assert data["reason"][0].as_py() == "multiple_open_ads"
    assert data["followup_ask"].null_count == 3
    records[0]["status"] = "RENTED"
    rewrite()
    with pytest.raises(ValueError, match="inconsistent source ads"):
        mo.build(early, late, tmp_path / "bad")


@pytest.mark.parametrize("status", ["RENTED", "TEMPORARILY_OFF_MARKET", "ACTIVE"])
def test_later_record_cannot_erase_intervening_exit(tmp_path, status):
    early = fixture_market(tmp_path / "early", False)
    late = fixture_market(tmp_path / "late", True)
    records = late / "records.parquet"
    entries = pq.read_table(records).to_pylist()
    entries.append(
        dict(
            listing_id=1,
            collected_at=stamp(FIRST).timestamp(),
            last_collected_at=stamp(DAY + timedelta(days=1)).timestamp(),
            raw_listing_json=json.dumps(dict(id=1, status=status)),
        )
    )
    pq.write_table(pa.Table.from_pylist(entries), records)
    path = late / "manifest.json"
    m = json.loads(path.read_text())
    m["build"]["records"]["sha256"] = mo.sha256(records)
    path.write_text(json.dumps(m))
    result = mo.build(early, late, tmp_path / "out")
    assert (
        result["reasons"]["observed" if status == "ACTIVE" else "intermediate_exit"]
        == 1
    )
