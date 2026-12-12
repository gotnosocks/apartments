"""Consecutive successful captures can outlive the ad's last offer."""

import hashlib
import json
from pathlib import Path

import duckdb
import pytest

TABLE = "pipeline.sqlmesh__ads.ads__answers__55"


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "ops/pipeline"))
    import offer_history

    def compare(rows, edit=None):
        with duckdb.connect() as db:
            db.execute("set timezone='Asia/Tokyo'")
            db.execute("attach ':memory:' as pipeline")
            db.execute("create schema pipeline.sqlmesh__ads")
            db.execute(f"""create table {TABLE}(
             listing_id int, response_id int, fetched timestamptz,
             outcome varchar, status varchar, page_price double, months_free double,
             lease_term double, net_effective_rent double, unit_slug varchar, building_id varchar)""")
            for i, (listing, hour, status, offer) in enumerate(rows, 1):
                db.execute(
                    f"""insert into {TABLE} values (?,?,
                  timestamptz '2026-11-01 04:00:00+00'+?*interval 1 hour,?,?,2400,?,?,?,?,'a')""",
                    [
                        listing,
                        i,
                        hour,
                        "record" if status else "missing",
                        status,
                        *([1, 12, 2200] if offer else [None] * 3),
                        str(listing),
                    ],
                )
            if edit:
                db.execute(f"update {TABLE} set {edit}")
            ads = tmp_path / "ads.parquet"
            db.execute(f"""copy (select listing_id::varchar listing_id,response_id,fetched,status,
                       listing_id<>2 as in_rows from {TABLE} where outcome='record'
                       qualify row_number() over(partition by listing_id order by fetched desc,response_id desc)=1)
                       to '{ads}' (format parquet)""")
            entry = {
                "models": {"ads.answers": {"table": TABLE, "rows": len(rows)}},
                "ads_file": {
                    "rows": len({r[0] for r in rows if r[2]}),
                    "sha256": hashlib.sha256(ads.read_bytes()).hexdigest(),
                },
            }
            (tmp_path / "catalog.ndjson").write_text(json.dumps(entry) + "\n")
            return offer_history.audit(db, ads)

    return compare


CASES = [
    (1, 0, "ACTIVE", True),
    (1, 25, "RENTED", False),
    (2, 0, "ACTIVE", True),
    (2, 25, "ACTIVE", True),
]


def test_old_controls_and_reopening_survive_a_new_response(run):
    r = run(
        [
            *CASES,
            (1, 12, None, False),
            (1, 30, "ACTIVE", False),
            (2, 48, "ACTIVE", True),
            (3, 0, "ACTIVE", True),
            (3, 25, "DELISTED", False),
        ]
    )
    all_pairs = r["all_records"]
    assert all_pairs["terminal"]["matched_losses"] == 2
    assert all_pairs["terminal"]["latest_pairs"] == 1
    assert all_pairs["terminal"]["matched_latest"] == 0
    # One control matched twice still counts once. The subsequent
    # successful active reply adds another transition to the denominator.
    assert all_pairs["active"]["matched_pairs"] == 1
    assert all_pairs["active"]["transitions"] == 2
    assert all_pairs["active"]["ads"] == 1
    assert r["eligible"]["terminal"]["matched_pairs"] == 0
    assert r["eligible"]["active"]["transitions"] == 0


def test_no_self_match_same_day_or_skipped_pause(run):
    rows = [
        (1, 0, "ACTIVE", True),
        (1, 3, "ACTIVE", True),
        (1, 4, "RENTED", False),
        (2, 0, "ACTIVE", True),
        (2, 1, "TEMPORARILY_OFF_MARKET", False),
        (2, 4, "ACTIVE", False),
    ]
    report = run(rows)["all_records"]
    for group in report.values():
        assert group["transitions"] == 1
        assert group["matched_pairs"] == 0


@pytest.mark.parametrize(
    "edit",
    [
        "building_id='b' where listing_id=2",
        "months_free=2, net_effective_rent=2000 where listing_id=2",
        "lease_term=24, net_effective_rent=2300 where listing_id=2",
        "fetched=fetched-interval 1 hour where response_id=4",
        "fetched=fetched+if(response_id=3,26,3)*interval 1 hour where listing_id=2",
    ],
)
def test_require_both_ny_dates_building_and_offer(run, edit):
    result = run(CASES, edit)["all_records"]
    assert result["terminal"]["matched_pairs"] == 0
    assert result["active"]["transitions"] == 1


@pytest.mark.parametrize(
    "edit", ["unit_slug=null", "building_id='elsewhere'", "unit_slug=''"]
)
def test_abstain_on_identity_change(run, edit):
    terminal = run(CASES, edit + " where response_id=2")["all_records"]["terminal"]
    assert terminal["identity_unconfirmed"] == 1
    assert terminal["transitions"] == 0


def test_tied_capture_and_long_gap(run):
    r = run(
        [
            *CASES,
            (1, 0, "ACTIVE", True),
            (3, 0, "ACTIVE", True),
            (3, 49, "DELISTED", False),
        ]
    )
    terminal = r["all_records"]["terminal"]
    assert terminal["pairs"] == terminal["tied_times"] == 1
    assert terminal["transitions"] == 0


def test_same_offer_after_the_clock_change(run):
    # The night clocks move back, 25 elapsed hours still span one NY day.
    r = run(CASES)["all_records"]
    assert r["terminal"]["matched_latest_losses"] == 1
    assert r["active"]["matched_latest"] == 1
    assert r["active"]["losses"] == 0
