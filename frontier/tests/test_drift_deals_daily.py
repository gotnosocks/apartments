"""The daily Deals refresh: continuing ads, new ads in known apartments, and honest counts."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rentfrontier import drift_deals_daily
from rentfrontier.b0data import sha256

BASE = "base-run"
SCORING_DAY = "2026-12-05"
NEW_DAY = "2026-12-06"


def _write_records(path: Path, descriptions: dict[str, str | None], deposits=None):
    """A records file the pipeline writes: one ACTIVE record per listing, keyed by audit id."""
    deposits = deposits or {}
    rows = []
    for i, (listing, text) in enumerate(descriptions.items()):
        fees = []
        if deposits.get(listing):
            fees = [
                {
                    "typeLabel": "Security deposit",
                    "calculation": {
                        "calculationType": "FLAT_FEE",
                        "feeQuantifier": deposits[listing],
                    },
                }
            ]
        payload = {
            "status": "ACTIVE",
            "description": text,
            "pricing": {"moveInFees": fees},
        }
        rows.append(
            {
                "listing_id": int(listing),
                "last_collected_at": 1_700_000_000.0 + i,
                "response_id": i,
                "listing_type": "rental",
                "raw_listing_json": json.dumps(payload),
            }
        )
    table = pa.table(
        {
            "listing_id": pa.array([r["listing_id"] for r in rows], pa.int64()),
            "last_collected_at": [r["last_collected_at"] for r in rows],
            "response_id": pa.array([r["response_id"] for r in rows], pa.int64()),
            "listing_type": [r["listing_type"] for r in rows],
            "raw_listing_json": [r["raw_listing_json"] for r in rows],
        }
    )
    pq.write_table(table, path)


def _write_catalog(root: Path, rows: Path, ads: Path, records: Path) -> Path:
    catalog = root / "catalog.ndjson"
    line = {
        "built": "2026-12-06T09:00:00+00:00",
        "code": {"clean": True},
        "rows": {
            "path": rows.name,
            "sha256": sha256(rows),
            "rows": len(pd.read_parquet(rows)),
        },
        "ads_file": {
            "path": ads.name,
            "sha256": sha256(ads),
            "rows": len(pd.read_parquet(ads, columns=["listing_id"])),
        },
        "records": {
            "path": records.name,
            "sha256": sha256(records),
            "rows": len(pd.read_parquet(records, columns=["listing_id"])),
        },
    }
    catalog.write_text(json.dumps(line) + "\n")
    return catalog


def _posterior(run: Path) -> None:
    rng = np.random.default_rng(0)
    draws, chains, rows, groups = 100, 4, 2, 2
    loc = np.log(2750.0) + 0.0005 * rng.standard_normal((chains, draws // chains, rows))
    shape = (chains, draws // chains, rows)
    np.savez(
        run / "posterior.npz",
        heldout=np.array([False, True, True, False, False]),
        **{
            "kept/pred_loc": loc,
            "kept/pred_unit_sd": np.full(shape, 0.03),
            "kept/sigma": np.full((chains, draws // chains, groups), 0.05),
            "kept/nu": np.full((chains, draws // chains), 5.0),
            "kept/g": np.full((chains, draws // chains), 0.0006),
            "kept/tau": np.full((chains, draws // chains), 0.003),
            "kept/pred_y": np.log([3000.0, 4000.0]),
            "kept/pred_group": np.array([0, 1], np.int32),
        },
    )


def _base_dataset(dataset: Path, ads: Path) -> None:
    rows = pd.DataFrame(
        {
            "listing_id": ["0", "1", "2", "3", "4"],
            "building": ["a", "a", "b", "b", "c"],
            "unit_id": ["u1", "u1", "u2", "u2", "u3"],
            "neighbourhood": ["Chelsea"] * 5,
            "bedrooms": [1.0] * 5,
            "full_baths": [1.0] * 5,
            "half_baths": [0.0] * 5,
            "latest_ask": [2800.0, 3000.0, 4000.0, 3800.0, 3200.0],
            "latest_day": [
                date(2026, 11, 1),
                date(2026, 12, 5),
                date(2026, 12, 5),
                date(2026, 10, 1),
                date(2026, 11, 15),
            ],
            "price_at": pd.to_datetime(
                [
                    "2026-11-01",
                    "2026-12-05",
                    "2026-12-05",
                    "2026-10-01",
                    "2026-11-15",
                ],
                utc=True,
            ),
            "status": ["RENTED", "ACTIVE", "ACTIVE", "RENTED", "RENTED"],
            "first_day": [
                date(2026, 10, 1),
                date(2026, 11, 20),
                date(2026, 11, 25),
                date(2026, 9, 1),
                date(2026, 10, 1),
            ],
            "first_ask": [2800.0, 3100.0, 4000.0, 3800.0, 3200.0],
            "off_day": [
                date(2026, 11, 5),
                None,
                None,
                date(2026, 10, 10),
                date(2026, 11, 20),
            ],
            "open": [False, True, True, False, False],
            "final_day": [
                date(2026, 11, 1),
                date(2026, 12, 5),
                date(2026, 12, 5),
                date(2026, 10, 1),
                date(2026, 11, 15),
            ],
        }
    )
    rows.to_parquet(dataset / "rows.parquet", index=False)
    manifest = {
        "rows_sha256": sha256(dataset / "rows.parquet"),
        "market": {
            "ads": str(ads),
            "ads_sha256": "0" * 64,
            "scoring_day": SCORING_DAY,
            "backtest": False,
        },
    }
    (dataset / "manifest.json").write_text(json.dumps(manifest))


def _today(site: Path) -> None:
    folder = site / "today"
    folder.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "building": ["c"],
            "unit_id": ["u3"],
            "bedrooms": [1.0],
            "full_baths": [1.0],
            "listing_id": ["4"],
            "last_day": ["2026-11-15"],
            "last_ask": [3200.0],
            "on_market": [False],
            "unit_ads": [3],
            "median": [3500.0],
            "lo95": [2800.0],
            "lo80": [3100.0],
            "lo50": [3350.0],
            "hi50": [3650.0],
            "hi80": [3900.0],
            "hi95": [4200.0],
            "unit_sd": [0.06],
        }
    )
    frame.to_parquet(folder / "today.parquet", index=False)
    (folder / "meta.json").write_text(
        json.dumps({"run": BASE, "day": SCORING_DAY, "scoring_day": SCORING_DAY})
    )


def world(tmp_path: Path, *, gate: bool = True) -> Path:
    """A base fit, a newest build, the site's previous Deals table and today.parquet."""
    runs = tmp_path / "runs"
    run = runs / BASE
    run.mkdir(parents=True)
    dataset = tmp_path / "datasets" / "base"
    dataset.mkdir(parents=True)
    base_ads = tmp_path / "datasets" / "base-ads.parquet"
    pd.DataFrame({"listing_id": ["1", "2"]}).to_parquet(base_ads, index=False)
    _base_dataset(dataset, base_ads)
    _posterior(run)
    (run / "result.json").write_text(
        json.dumps(
            {
                "dataset": str(dataset),
                "dataset_observations_sha256": sha256(dataset / "rows.parquet"),
                "split": "onefit",
                "model": {"name": "drift-test"},
                "sampler_settings": {"chains": 4},
                "diagnostics": {
                    "passes": gate,
                    "max_rhat": 1.004,
                    "min_ess": 612.0,
                },
            }
        )
    )

    build = tmp_path / "pipeline"
    build.mkdir()
    rows = pd.DataFrame(
        {
            "listing_id": ["1", "2", "5", "6", "7"],
            "building": ["a", "b", "c", "d", "x"],
            "unit_id": ["u1", "u2", "u3", "u9", "u10"],
            "neighbourhood": ["Chelsea"] * 5,
            "bedrooms": [1.0] * 5,
            "full_baths": [1.0] * 5,
            "half_baths": [0.0] * 5,
            "latest_ask": [2700.0, 4000.0, 3046.0, 3500.0, 2000.0],
            "price_at": pd.to_datetime([NEW_DAY] * 5, utc=True),
            "pet_policy": [None, None, "allowed", None, None],
        }
    )
    rows.to_parquet(build / "rows.parquet", index=False)
    ads = pd.DataFrame(
        {
            "listing_id": ["1", "2", "5", "6", "7"],
            "building": ["a", "b", "c", "d", "x"],
            "unit_id": ["u1", "u2", "u3", "u9", "u10"],
            "status": ["ACTIVE", "RENTED", "ACTIVE", "ACTIVE", "ACTIVE"],
            "first_day": [
                date(2026, 11, 20),
                date(2026, 11, 25),
                date(2026, 12, 6),
                date(2026, 12, 6),
                date(2026, 12, 6),
            ],
            "first_ask": [3100.0, 4000.0, 3046.0, 3500.0, 2000.0],
            "off_day": [None, date(2026, 12, 6), None, None, None],
            "page": [
                "https://streeteasy.com/building/a/1a",
                "https://streeteasy.com/building/b/2b",
                "https://streeteasy.com/building/c/5c",
                "https://streeteasy.com/building/d/6d",
                "https://streeteasy.com/building/x/7x",
            ],
            "square_feet": [700.0, 900.0, 720.0, 800.0, 650.0],
            "page_price": [2700.0, 4000.0, 3046.0, 3500.0, 2000.0],
            "months_free": [0.0, 0.0, 0.0, 0.0, 0.0],
            "days_on_market": [16.0, 11.0, 0.0, 0.0, 0.0],
            "latest_ask": [2700.0, 4000.0, 3046.0, 3500.0, 2000.0],
            "pet_policy": [None, None, "allowed", None, None],
            "exclusion_reasons": pa.array([[]] * 5, pa.list_(pa.string())),
        }
    )
    ads.to_parquet(build / "ads.parquet", index=False)
    records = build / "records.parquet"
    _write_records(
        records,
        {
            "1": "Sunny one bedroom.",
            "5": "Income restricted. Pets allowed.",
            "6": None,
        },
        deposits={"5": 3323.0},
    )
    catalog = _write_catalog(
        build, build / "rows.parquet", build / "ads.parquet", records
    )

    site = tmp_path / "site"
    (site / "deals").mkdir(parents=True)
    (site / "deals" / "meta.json").write_text(
        json.dumps(
            {
                "model": "drift-test",
                "run": BASE,
                "gate": {
                    "market": {
                        "passes": True,
                        "max_rhat": 1.004,
                        "min_ess": 612.0,
                        "chains": 4,
                    }
                },
                "scoring_day": SCORING_DAY,
                "ads": 2,
                "cautions": {"ads": 0, "by_code": {}},
                "published": "2026-12-05T21:00:00Z",
                "backtest_run": BASE,
                "heldout": None,
            }
        )
    )
    (site / "deals" / "validation.json").write_text(
        json.dumps({"run": BASE, "by_first_ask_place": []})
    )
    pd.DataFrame(
        {
            "listing_id": ["1", "2"],
            "cautions": [["beds"], []],
        }
    ).to_parquet(site / "deals" / "deals.parquet", index=False)
    _today(site)

    registry = tmp_path / "registry.parquet"
    pd.DataFrame(
        {
            "building": ["a", "b", "c", "d", "x"],
            "label": [
                "1 FIRST STREET, New York, NY, USA",
                "2 SECOND STREET, New York, NY, USA",
                "300 WEST 30 STREET, New York, NY, USA",
                "4 FOURTH STREET, New York, NY, USA",
                "5 FIFTH STREET, New York, NY, USA",
            ],
            "latitude": [40.7, 40.71, 40.72, 40.73, 40.74],
            "longitude": [-74.0, -74.01, -74.02, -74.03, -74.04],
            "bbl": ["1001", "1002", "1003", "1004", "2001"],
        }
    ).to_parquet(registry, index=False)
    world.registry = registry
    world.catalog = catalog
    return site


def _publish(site: Path, **kw):
    return drift_deals_daily.publish(
        site_root=site,
        pipeline_catalog=world.catalog,
        registry=world.registry,
        runs_dir=site.parent / "runs",
        **kw,
    )


def test_a_continuing_ad_takes_its_cut_and_fresh_market_days(tmp_path):
    site = world(tmp_path)
    meta = _publish(site)
    rows = pd.read_parquet(site / "deals" / "deals.parquet").set_index("listing_id")
    row = rows.loc["1"]
    assert row.ask == 2700.0 and row.days_on_market == 16.0
    assert 0.1 < row.below_share < 0.9
    assert 0.5 < row.discount_pct < 5.0
    assert row.unit_ads == 1 and row.prev_ask == 2800.0
    assert row.prev_day == "2026-11-01"
    assert row.unit == "1A" and row.address == "1 First Street"
    # The caution that needs the fit's own unit history came from the last table.
    assert "beds" in list(row.cautions)
    assert meta["daily_refresh"]["continued_ads"] == 1


def test_a_rented_ad_is_dropped_cleanly(tmp_path):
    site = world(tmp_path)
    meta = _publish(site)
    rows = pd.read_parquet(site / "deals" / "deals.parquet").set_index("listing_id")
    assert "2" not in rows.index
    assert meta["daily_refresh"]["dropped_ads"] == 1


def test_a_new_ad_in_a_known_apartment_is_scored_with_its_pet_policy(tmp_path):
    site = world(tmp_path)
    meta = _publish(site)
    rows = pd.read_parquet(site / "deals" / "deals.parquet").set_index("listing_id")
    row = rows.loc["5"]
    assert row.ask == 3046.0 and row.pet_policy == "allowed"
    assert abs(row.model_median - 3500.0) < 2.0
    assert 0.0 < row.below_share < 0.2 and 14.0 < row.discount_pct < 16.0
    assert row.unit_ads == 3 and row.unit_sd == 0.06
    # The seven published quantiles land on the table's own bounds, 97.5% on 97.5%.
    assert abs(row.model_lo95 - 2800.0) < 1.0
    assert abs(row.model_lo50 - 3350.0) < 1.0
    assert abs(row.model_hi80 - 3900.0) < 1.0
    assert abs(row.model_hi95 - 4200.0) < 1.0
    assert row.prev_ask == 3200.0 and row.prev_day == "2026-11-15"
    assert row.address == "300 West 30th Street"
    # Its own text is read, and the flat deposit says the price is net of free months.
    assert "income" in list(row.cautions) and "deposit_net" in list(row.cautions)
    assert meta["daily_refresh"]["new_unit_ads"] == 1


def test_an_unseen_apartment_is_counted_and_not_scored(tmp_path):
    site = world(tmp_path)
    meta = _publish(site)
    rows = pd.read_parquet(site / "deals" / "deals.parquet")
    assert "6" not in set(rows.listing_id)
    assert meta["daily_refresh"]["unscored_new_units"] == 1
    assert meta["ads"] == 2


def _split_build(*, raw="u3", piece="new-piece"):
    """Add unit c's previous ad to the pipeline, as in a full split-unit build."""
    build = world.catalog.parent
    path = build / "rows.parquet"
    rows = pd.read_parquet(path).query("listing_id != '4'")
    rows["split_unit"] = rows.unit_id
    rows.loc[rows.listing_id == "5", "split_unit"] = piece
    previous = rows[rows.listing_id == "5"].assign(
        listing_id="4",
        split_unit="new-piece",
        price_at=pd.Timestamp("2026-11-15", tz="UTC"),
    )
    rows.loc[rows.listing_id == "5", "unit_id"] = raw
    pd.concat([rows, previous], ignore_index=True).to_parquet(path, index=False)
    _write_catalog(build, path, build / "ads.parquet", build / "records.parquet")


def test_a_split_unit_uses_the_fits_piece_even_after_a_rename(tmp_path):
    site = world(tmp_path)
    _split_build(raw="raw-page")
    meta = _publish(site)
    assert meta["daily_refresh"]["new_unit_ads"] == 1
    deals = pd.read_parquet(site / "deals" / "deals.parquet").set_index("listing_id")
    assert deals.loc["5", "prev_ask"] == 3200


def test_raw_page_cannot_match_another_piece_or_reuse_the_cache(tmp_path):
    site = world(tmp_path)
    _split_build()
    first = _publish(site)
    _split_build(piece="other-piece")
    # A rows-only rebuild can change the split while the ads hash stays fixed.
    second = _publish(site)
    assert first["daily_refresh"]["ads_sha256"] == second["daily_refresh"]["ads_sha256"]
    assert second["daily_refresh"]["new_unit_ads"] == 0
    assert second["daily_refresh"]["unscored_new_units"] == 2


def test_bridge_rejects_both_sides_of_a_merge_or_split_even_for_identical_ids():
    fitted = pd.DataFrame(
        {
            "listing_id": list("1234567"),
            "building": ["a"] * 6 + ["b"],
            "unit_id": ["x", "x", "y", "z", "w", "w", "x"],
        }
    )
    current = fitted.assign(unit_id=["x", "x~1", "y", "y", "v", "v", "x"])
    unseen = current.iloc[[0, 2, 4, 6]].reset_index(drop=True)
    found = drift_deals_daily._fit_units(unseen, current, fitted)
    assert found.isna().tolist() == [True, True, False, False]
    assert found.iloc[2:].tolist() == ["w", "x"]


@pytest.mark.parametrize("field", ["bedrooms", "full_baths", "half_baths"])
def test_new_ad_with_a_changed_layout_cannot_take_the_previous_score(tmp_path, field):
    site = world(tmp_path)
    path = site / "today" / "today.parquet"
    today = pd.read_parquet(path).assign(half_baths=0)
    today[field] += 1
    today.to_parquet(path, index=False)
    meta = _publish(site)
    assert meta["daily_refresh"]["new_unit_ads"] == 0


def test_duplicate_predictions_cannot_be_resolved_by_row_order(tmp_path):
    site = world(tmp_path)
    path = site / "today" / "today.parquet"
    today = pd.read_parquet(path)
    pd.concat([today, today.assign(median=5000)], ignore_index=True).to_parquet(
        path, index=False
    )
    assert _publish(site)["daily_refresh"]["new_unit_ads"] == 0


def test_reopening_a_training_listing_never_uses_its_own_prediction(tmp_path):
    site = world(tmp_path)
    for name in ["rows", "ads"]:
        path = world.catalog.parent / f"{name}.parquet"
        data = pd.read_parquet(path)
        data.loc[data.listing_id == "5", "listing_id"] = "4"
        data.to_parquet(path, index=False)
    meta = _publish(site)
    assert meta["daily_refresh"]["new_unit_ads"] == 0
    assert meta["daily_refresh"]["unscored_new_units"] == 2
    assert meta["daily_refresh"]["unscored_returning_ads"] == 1


@pytest.mark.parametrize(
    "field, value",
    [("unit_id", "other"), ("bedrooms", 2), ("full_baths", None), ("half_baths", 1)],
)
def test_continuing_ad_must_still_describe_the_fitted_layout(tmp_path, field, value):
    site = world(tmp_path)
    path = world.catalog.parent / "rows.parquet"
    rows = pd.read_parquet(path)
    rows.loc[rows.listing_id == "1", field] = value
    rows.to_parquet(path, index=False)
    meta = _publish(site)["daily_refresh"]
    assert meta["unscored_changed_ads"] == 1
    assert meta["continued_ads"] == 0
    assert meta["dropped_ads"] == 1
    assert meta["new_unit_ads"] == 1


def test_new_ads_get_history_cautions_across_pieces_and_raised_buildings(tmp_path):
    site = world(tmp_path)
    # A training ad of another piece had two fewer bedrooms. Its ask also
    # rose enough to mark the building. No old caution exists on the new ad.
    path = tmp_path / "datasets" / "base" / "rows.parquet"
    fit = pd.read_parquet(path)
    fit.loc[0, ["building", "unit_id", "bedrooms"]] = ["c", "u3~1", 0.0]
    fit.loc[0, "price_at"] = pd.Timestamp("2026-11-22", tz="UTC")
    fit.loc[4, "bedrooms"] = 2.0
    fit.to_parquet(path, index=False)
    run = tmp_path / "runs" / BASE / "result.json"
    result = json.loads(run.read_text())
    result["dataset_observations_sha256"] = sha256(path)
    run.write_text(json.dumps(result))
    manifest = path.parent / "manifest.json"
    manifest.write_text(
        json.dumps({**json.loads(manifest.read_text()), "rows_sha256": sha256(path)})
    )
    build = world.catalog.parent
    for name in ["rows", "ads"]:
        path = build / f"{name}.parquet"
        data = pd.read_parquet(path)
        earlier = data[data.listing_id == "5"].assign(listing_id="0", unit_id="u3~1")
        if name == "ads":
            earlier = earlier.assign(
                status="RENTED", first_ask=2100.0, first_day=date(2026, 11, 20)
            )
        pd.concat([data, earlier], ignore_index=True).to_parquet(path, index=False)
    _publish(site)
    deals = pd.read_parquet(site / "deals" / "deals.parquet").set_index("listing_id")
    assert {"beds", "rooms_up", "raised"} <= set(deals.loc["5", "cautions"])


def test_an_ad_outside_the_base_boroughs_is_left_out(tmp_path):
    site = world(tmp_path)
    meta = _publish(site)
    rows = pd.read_parquet(site / "deals" / "deals.parquet")
    # Listing 7's building has a Bronx BBL, though it names a Manhattan neighbourhood.
    assert "7" not in set(rows.listing_id)
    assert meta["daily_refresh"]["unscored_new_units"] == 1


def test_the_second_run_is_idempotent_and_force_rewrites(tmp_path, capsys):
    site = world(tmp_path)
    first = _publish(site)
    before = (site / "deals" / "deals.json").read_bytes()
    stamp = (site / "deals" / "meta.json").stat().st_mtime_ns
    assert _publish(site) is None
    capsys.readouterr()
    assert (site / "deals" / "deals.json").read_bytes() == before
    again = _publish(site, force=True)
    assert again is not None and again["deals_sha256"] == first["deals_sha256"]
    assert (site / "deals" / "meta.json").stat().st_mtime_ns >= stamp


def test_a_base_run_that_missed_the_gate_is_refused(tmp_path):
    site = world(tmp_path, gate=False)
    with pytest.raises(SystemExit, match="convergence gate"):
        _publish(site)
    # Nothing was swapped into the live folder.
    assert json.loads((site / "deals" / "meta.json").read_text())["run"] == BASE


def test_the_output_loads_with_the_site_deals_loader(tmp_path):
    from apartments.site import deals

    site = world(tmp_path)
    _publish(site)
    data = deals.load(site)
    assert data is not None
    assert {row["listing_id"] for row in data["rows"]} == {"1", "5"}
    assert data["meta"]["scoring_day"] == NEW_DAY
    assert data["meta"]["daily_refresh"]["base_run"] == BASE
    assert data["validation"]["run"] == BASE


def test_the_probit_interpolation_matches_the_site_lookup():
    from apartments.site.lookup import interpolate_below_share as site_lookup

    quantiles = {
        "lo95": 2800.0,
        "lo80": 3100.0,
        "lo50": 3350.0,
        "median": 3500.0,
        "hi50": 3650.0,
        "hi80": 3900.0,
        "hi95": 4200.0,
    }
    for price in (2500.0, 3046.0, 3500.0, 4100.0, 5000.0):
        assert drift_deals_daily.interpolate_below_share(
            price, quantiles
        ) == pytest.approx(site_lookup(price, quantiles), abs=1e-12)
