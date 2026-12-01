import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rentfrontier import building_gym, listing_codes


def _write_records_and_codes(tmp_path, rows, row_group_size=3):
    records = tmp_path / "records.parquet"
    df = pd.DataFrame(rows, columns=["listing_id", "collected_at", "raw_listing_json"])
    pq.write_table(pa.Table.from_pandas(df), records, row_group_size=row_group_size)
    t, codes = listing_codes.scan(records)
    t = listing_codes.expand(t, codes)
    codes_path = tmp_path / "listing-codes.parquet"
    t.to_parquet(codes_path)
    return records, codes_path


def _rec(amenities=None, features=None, pd_present=True, pd_null=False):
    if not pd_present:
        return json.dumps({})
    if pd_null:
        return json.dumps({"propertyDetails": None})
    pd_ = {}
    if amenities is not None:
        pd_["amenities"] = amenities
    if features is not None:
        pd_["features"] = features
    return json.dumps({"propertyDetails": pd_})


def test_amenities_from_codes_matches_records_parity(tmp_path):
    t1 = pd.Timestamp("2026-01-01T00:00:00Z")
    t2 = pd.Timestamp("2026-01-02T00:00:00Z")
    rows = [
        # States amenities including GYM.
        (1, t1, _rec(amenities={"list": ["POOL", "GYM"]})),
        # States amenities without GYM.
        (2, t1, _rec(amenities={"list": ["ELEVATOR"]})),
        # Empty list.
        (3, t1, _rec(amenities={"list": []})),
        # Null amenities object / null propertyDetails / missing propertyDetails.
        (4, t1, json.dumps({"propertyDetails": {"amenities": None}})),
        (5, t1, _rec(pd_null=True)),
        (6, t1, _rec(pd_present=False)),
        # parkingTypes / storageSpaceTypes populated while amenities.list is empty:
        # listing_codes sets states_amenities=1, but building_gym checks amenities.list only.
        (
            7,
            t1,
            _rec(
                amenities={
                    "list": [],
                    "parkingTypes": ["GARAGE"],
                    "storageSpaceTypes": ["LOCKER"],
                }
            ),
        ),
        # Multiple records: newer record drops GYM.
        (8, t1, _rec(amenities={"list": ["GYM"]})),
        (8, t2, _rec(amenities={"list": ["POOL"]})),
        # Multiple records: newer record adds GYM.
        (9, t1, _rec(amenities={"list": []})),
        (9, t2, _rec(amenities={"list": ["GYM"]})),
        # Tied collected_at: keeps the first seen record.
        (10, t1, _rec(amenities={"list": ["GYM"]})),
        (10, t1, _rec(amenities={"list": []})),
        # Newer invalid JSON is skipped, keeping the older valid record.
        (11, t1, _rec(amenities={"list": ["GYM"]})),
        (11, t2, "not-json"),
        # Only invalid / null JSON: omitted from output.
        (12, t1, "bad-json"),
        (12, t2, None),
    ]
    records, codes_path = _write_records_and_codes(tmp_path, rows)

    want = building_gym.amenities(records)
    got_only_codes = building_gym.amenities(codes=codes_path)
    got_with_missing_records = building_gym.amenities(
        tmp_path / "does-not-exist.parquet", codes=codes_path
    )

    pd.testing.assert_frame_equal(got_only_codes, want, check_exact=True)
    pd.testing.assert_frame_equal(got_with_missing_records, want, check_exact=True)

    by_id = got_only_codes.set_index("listing_id")
    assert (bool(by_id.loc["1", "states"]), bool(by_id.loc["1", "gym"])) == (True, True)
    assert (bool(by_id.loc["2", "states"]), bool(by_id.loc["2", "gym"])) == (
        True,
        False,
    )
    assert (bool(by_id.loc["7", "states"]), bool(by_id.loc["7", "gym"])) == (
        False,
        False,
    )
    assert (bool(by_id.loc["8", "states"]), bool(by_id.loc["8", "gym"])) == (
        True,
        False,
    )
    assert (bool(by_id.loc["9", "states"]), bool(by_id.loc["9", "gym"])) == (True, True)
    assert (bool(by_id.loc["10", "states"]), bool(by_id.loc["10", "gym"])) == (
        True,
        True,
    )
    assert (bool(by_id.loc["11", "states"]), bool(by_id.loc["11", "gym"])) == (
        True,
        True,
    )
    assert "12" not in by_id.index


def test_amenities_from_codes_without_gym_column(tmp_path):
    t1 = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = [
        ("a", t1, _rec(amenities={"list": ["POOL"]})),
        ("b", t1, _rec(amenities={"list": []})),
    ]
    records, codes_path = _write_records_and_codes(tmp_path, rows)
    assert "amen:GYM" not in pq.ParquetFile(codes_path).schema_arrow.names

    want = building_gym.amenities(records)
    got = building_gym.amenities(codes=codes_path)
    pd.testing.assert_frame_equal(got, want, check_exact=True)


def test_amenities_from_codes_without_any_amen_columns(tmp_path):
    t1 = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = [
        ("a", t1, _rec(features={"list": ["DISHWASHER"]})),
        ("b", t1, _rec(pd_present=False)),
    ]
    records, codes_path = _write_records_and_codes(tmp_path, rows)
    assert not any(
        c.startswith("amen:") for c in pq.ParquetFile(codes_path).schema_arrow.names
    )

    want = building_gym.amenities(records)
    got = building_gym.amenities(codes=codes_path)
    pd.testing.assert_frame_equal(got, want, check_exact=True)


def test_amenities_from_codes_empty_and_null_values(tmp_path):
    empty_path = tmp_path / "empty.parquet"
    pd.DataFrame({"listing_id": pd.Series([], dtype="str")}).to_parquet(empty_path)
    got_empty = building_gym.amenities(codes=empty_path)
    assert list(got_empty.columns) == ["listing_id", "states", "gym"]
    assert len(got_empty) == 0
    assert got_empty["states"].dtype == bool and got_empty["gym"].dtype == bool

    null_path = tmp_path / "nulls.parquet"
    pd.DataFrame(
        {
            "listing_id": ["1", "2", "3"],
            "amen:POOL": pd.Series([1, None, 0], dtype="Int8"),
            "amen:GYM": [float("nan"), 0.0, 1.0],
        }
    ).to_parquet(null_path)
    got_nulls = building_gym.amenities(codes=null_path)
    assert got_nulls["states"].tolist() == [True, False, True]
    assert got_nulls["gym"].tolist() == [False, False, True]
