import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rentfrontier import listing_codes
from rentfrontier import unit_features as uf


def _rows():
    """Units in one building: 4A states a size twice, 5A once on an ad with no size, 6A on
    the same line has none, PH1 and 19A (near the 20-floor roof) are kept off the line."""
    page = lambda s: f"https://streeteasy.com/building/x/{s}"  # noqa: E731
    return pd.DataFrame(
        {
            "listing_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "building": ["b"] * 7 + ["c"],
            "page": [page("4a"), page("apt-4A"), page("5A"), page("6a"), page("ph1"), page("19A"), page("7B"), page("2C")],
            "bedrooms": [1.0, 1, 1, 1, 1, 1, 2, 1],
            "square_feet": [700.0, 720, np.nan, np.nan, np.nan, np.nan, 50, 650],
            "building_floor_count": [20.0] * 8,
            "laundry_type": ["in_unit", None, "in_building", None, None, None, None, "none"],
        }
    )  # fmt: skip


def test_labels_and_lines():
    assert uf.unit_label(
        pd.Series(["https://x/y/apt-4a/", "https://x/y/ph-1"])
    ).tolist() == ["4A", "PH1"]
    assert uf.floor_and_line("4B") == (4.0, "LB")
    assert uf.floor_and_line("B4") == (4.0, "LB")
    assert uf.floor_and_line("412") == (4.0, "D12")
    assert np.isnan(uf.floor_and_line("GARDEN")[0])  # fmt: skip


def test_sizes_fill_from_the_unit_then_the_line():
    s = uf.sizes(_rows()).set_index("listing_id")
    assert s.loc["1", "size_source"] == "stated" and s.loc["1", "sqft"] == 700
    # 4A and APT-4A are one unit: its stated ads keep their own sizes.
    assert s.loc["2", "sqft"] == 720
    # 5A and 6A take line A's median of unit medians (4A's 710).
    assert (s.loc["3", "size_source"], s.loc["3", "sqft"]) == ("line", 710)
    assert (s.loc["4", "size_source"], s.loc["4", "sqft"]) == ("line", 710)
    # A penthouse and a floor within two of the roof stay off the line.
    assert s.loc["5", "size_source"] == "none" and s.loc["6", "size_source"] == "none"
    # 50 sq ft is out of range.
    assert s.loc["7", "size_source"] == "none" and s.loc["7", "log_size_rel"] == 0
    med = np.median([700, 720, 650])
    np.testing.assert_allclose(s.loc["8", "log_size_rel"], np.log(650 / med))


def test_unit_fill_reaches_ads_without_a_size():
    r = _rows()
    r.loc[8] = [9, "b", "https://x/y/4A", 1.0, np.nan, 20.0, None]
    s = uf.sizes(r).set_index("listing_id")
    assert (s.loc["9", "size_source"], s.loc["9", "sqft"]) == ("unit", 710)


def test_laundry_and_dishwasher():
    t = uf.unit_table(_rows(), pd.Series({"1": 1.0, "3": 0.0}))
    assert t.laundry.tolist()[:4] == ["in_unit", "unstated", "in_building", "unstated"]
    assert t.laundry.iloc[7] == "unstated"
    assert t.dishwasher.tolist()[:3] == [1.0, 0.0, 0.0]


def _write_records_and_codes(tmp_path, rows, row_group_size=3):
    records = tmp_path / "records.parquet"
    df = pd.DataFrame(rows, columns=["listing_id", "collected_at", "raw_listing_json"])
    pq.write_table(pa.Table.from_pandas(df), records, row_group_size=row_group_size)
    t, codes = listing_codes.scan(records)
    t = listing_codes.expand(t, codes)
    codes_path = tmp_path / "listing-codes.parquet"
    t.to_parquet(codes_path)
    return records, codes_path


def test_dishwashers_from_codes_matches_records_parity(tmp_path):
    t1 = pd.Timestamp("2026-01-01T00:00:00Z")
    t2 = pd.Timestamp("2026-01-02T00:00:00Z")
    rows = [
        (
            1,
            t1,
            json.dumps(
                {
                    "propertyDetails": {
                        "features": {"list": ["DISHWASHER", "CENTRAL_AC"]}
                    }
                }
            ),
        ),
        (
            2,
            t1,
            json.dumps({"propertyDetails": {"features": {"list": ["CENTRAL_AC"]}}}),
        ),
        (3, t1, json.dumps({"propertyDetails": {"features": {"list": []}}})),
        (4, t1, json.dumps({"propertyDetails": {"features": None}})),
        (5, t1, json.dumps({"propertyDetails": None})),
        (6, t1, json.dumps({})),
        # views present, features.list empty.
        (
            7,
            t1,
            json.dumps(
                {"propertyDetails": {"features": {"list": [], "views": ["CITY"]}}}
            ),
        ),
        # Multiple records: newer drops DISHWASHER.
        (
            8,
            t1,
            json.dumps({"propertyDetails": {"features": {"list": ["DISHWASHER"]}}}),
        ),
        (
            8,
            t2,
            json.dumps({"propertyDetails": {"features": {"list": ["CENTRAL_AC"]}}}),
        ),
        # Multiple records: newer adds DISHWASHER.
        (9, t1, json.dumps({"propertyDetails": {"features": {"list": []}}})),
        (
            9,
            t2,
            json.dumps({"propertyDetails": {"features": {"list": ["DISHWASHER"]}}}),
        ),
        # Tied collected_at keeps first seen.
        (
            10,
            t1,
            json.dumps({"propertyDetails": {"features": {"list": ["DISHWASHER"]}}}),
        ),
        (10, t1, json.dumps({"propertyDetails": {"features": {"list": []}}})),
        # Newer invalid JSON skipped.
        (
            11,
            t1,
            json.dumps({"propertyDetails": {"features": {"list": ["DISHWASHER"]}}}),
        ),
        (11, t2, "not-json"),
        # Only invalid / null JSON omitted.
        (12, t1, "bad"),
        (12, t2, None),
    ]
    records, codes_path = _write_records_and_codes(tmp_path, rows)

    want = uf.dishwashers(records)
    got_only_codes = uf.dishwashers(codes=codes_path)
    got_with_missing_records = uf.dishwashers(
        tmp_path / "does-not-exist.parquet", codes=codes_path
    )

    pd.testing.assert_series_equal(got_only_codes, want, check_exact=True)
    pd.testing.assert_series_equal(got_with_missing_records, want, check_exact=True)
    assert got_only_codes["1"] == 1.0
    assert got_only_codes["2"] == 0.0
    assert got_only_codes["7"] == 0.0
    assert got_only_codes["8"] == 0.0
    assert got_only_codes["9"] == 1.0
    assert got_only_codes["10"] == 1.0
    assert got_only_codes["11"] == 1.0
    assert "12" not in got_only_codes.index


def test_dishwashers_from_codes_without_column_and_empty(tmp_path):
    t1 = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = [
        (
            "a",
            t1,
            json.dumps({"propertyDetails": {"features": {"list": ["CENTRAL_AC"]}}}),
        ),
        ("b", t1, json.dumps({})),
    ]
    records, codes_path = _write_records_and_codes(tmp_path, rows)
    assert "feat:DISHWASHER" not in pq.ParquetFile(codes_path).schema_arrow.names

    want = uf.dishwashers(records)
    got = uf.dishwashers(codes=codes_path)
    pd.testing.assert_series_equal(got, want, check_exact=True)

    empty_path = tmp_path / "empty.parquet"
    pd.DataFrame({"listing_id": pd.Series([], dtype="str")}).to_parquet(empty_path)
    got_empty = uf.dishwashers(codes=empty_path)
    assert len(got_empty) == 0
    assert got_empty.name == "dishwasher"
    assert got_empty.index.name is None
    assert got_empty.dtype == float


def test_build_reads_codes_without_rescanning_records(tmp_path, monkeypatch):
    from rentfrontier import frontage as fr

    t1 = pd.Timestamp("2026-01-01T00:00:00Z")
    rows_path = tmp_path / "rows.parquet"
    _rows().to_parquet(rows_path)
    rec_rows = [
        (
            1,
            t1,
            json.dumps({"propertyDetails": {"features": {"list": ["DISHWASHER"]}}}),
        ),
        (
            3,
            t1,
            json.dumps({"propertyDetails": {"features": {"list": ["CENTRAL_AC"]}}}),
        ),
    ]
    records, codes_path = _write_records_and_codes(tmp_path, rec_rows)

    reg_path = tmp_path / "registry.parquet"
    pd.DataFrame(
        {"building": ["b", "c"], "bbl": ["1", "2"], "bin": ["10", "20"]}
    ).to_parquet(reg_path)
    fp_path = tmp_path / "footprints.parquet"
    pd.DataFrame({"bin": ["10"], "geometry": [b""]}).to_parquet(fp_path)
    pluto_path = tmp_path / "pluto.parquet"
    pd.DataFrame({"bbl": ["1"], "lottype": [1]}).to_parquet(pluto_path)
    routes_path = tmp_path / "truck.geojson"
    routes_path.write_text(json.dumps({"type": "FeatureCollection", "features": []}))

    monkeypatch.setattr(fr, "FOOTPRINTS", fp_path)
    monkeypatch.setattr(fr, "PLUTO", pluto_path)
    monkeypatch.setattr(uf, "TRUCK_ROUTES", routes_path)
    monkeypatch.setattr(
        uf,
        "truck_through",
        lambda reg, fp, pluto, routes: pd.DataFrame(
            {"building": reg.building.astype(str), "truck_through": [0.0] * len(reg)}
        ),
    )

    out_records = tmp_path / "out_records"
    out_codes = tmp_path / "out_codes"
    uf.build(out_records, rows=rows_path, records=records, registry=reg_path)
    uf.build(
        out_codes,
        rows=rows_path,
        records=tmp_path / "missing.parquet",
        codes=codes_path,
        registry=reg_path,
    )

    pd.testing.assert_frame_equal(
        pd.read_parquet(out_codes / "unit_features.parquet"),
        pd.read_parquet(out_records / "unit_features.parquet"),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(out_codes / "truck.parquet"),
        pd.read_parquet(out_records / "truck.parquet"),
        check_exact=True,
    )
