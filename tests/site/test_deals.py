"""The rebuilt Deals page: cautious saving order, basis population, filters and diagnostics."""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import re
from pathlib import Path

import duckdb
from markupsafe import escape

from apartments.site import deals, tags

ROWS = [
    # 11: unit history (4 ads), 1 month free ($3,250 gross, $3,000 net, no net cut),
    # cautious saving = (3300 - 3000) / 3300 = 9.09% ($300/mo).
    {
        "listing_id": "11",
        "url": "https://streeteasy.com/rental/11",
        "building": "b-1",
        "address": "10 West 9th Street",
        "unit": "4B",
        "neighbourhood": "west-village",
        "latitude": 40.734,
        "longitude": -73.999,
        "bedrooms": 1.0,
        "full_baths": 1.0,
        "half_baths": 0.0,
        "square_feet": 720.0,
        "status": "ACTIVE",
        "ask": 3000.0,
        "first_ask": 3250.0,
        "page_price": 3250.0,
        "months_free": 1.0,
        "days_on_market": 3.0,
        "model_median": 3600.0,
        "model_lo95": 3100.0,
        "model_lo80": 3300.0,
        "model_lo50": 3450.0,
        "model_hi50": 3750.0,
        "model_hi80": 3900.0,
        "model_hi95": 4150.0,
        "below_share": 0.012,
        "unit_ads": 4,
    },
    # 12: off market (caution), no unit history.
    {
        "listing_id": "12",
        "url": "https://streeteasy.com/rental/12",
        "building": "b-2",
        "unit": "",
        "neighbourhood": "Harlem",
        "latitude": 40.804,
        "longitude": -73.945,
        "bedrooms": 4.0,
        "full_baths": 2.0,
        "half_baths": 0.0,
        "square_feet": 1400.0,
        "status": "TEMPORARILY_OFF_MARKET",
        "ask": 5000.0,
        "months_free": None,
        "days_on_market": 40.0,
        "model_median": 6500.0,
        "model_lo80": 5600.0,
        "model_hi80": 8600.0,
        "below_share": 0.08,
        "unit_ads": 0,
    },
    # 13: unit history (2 ads), price cut from $4,400 to $4,000, above middle.
    {
        "listing_id": "13",
        "url": "https://streeteasy.com/rental/13",
        "building": "b-3",
        "address": "200 Eighth Avenue",
        "unit": "2F",
        "neighbourhood": "chelsea",
        "latitude": 40.746,
        "longitude": -74.001,
        "bedrooms": 0.0,
        "full_baths": 1.0,
        "half_baths": 0.0,
        "square_feet": 480.0,
        "status": "ACTIVE",
        "ask": 4000.0,
        "first_ask": 4400.0,
        "days_on_market": None,
        "model_median": 3000.0,
        "model_lo80": 2800.0,
        "model_hi80": 3300.0,
        "below_share": 0.99,
        "unit_ads": 2,
    },
    # 15: building basis in diagnostics (unit_ads 0, building_ads 8), tight range:
    # cautious saving = (3500 - 2900) / 3500 = 17.14% ($600/mo), gap 23.7% <= 35%.
    {
        "listing_id": "15",
        "url": "https://streeteasy.com/rental/15",
        "building": "b-5",
        "address": "88 Wythe Avenue",
        "unit": "6A",
        "neighbourhood": "Williamsburg",
        "latitude": 40.718,
        "longitude": -73.958,
        "bedrooms": 2.0,
        "full_baths": 1.0,
        "half_baths": 1.0,
        "square_feet": 950.0,
        "status": "ACTIVE",
        "ask": 2900.0,
        "first_ask": 3300.0,
        "days_on_market": 9.0,
        "model_median": 3800.0,
        "model_lo80": 3500.0,
        "model_hi80": 4150.0,
        "below_share": 0.02,
        "unit_ads": 0,
    },
    # 16: suspect gap (unit_ads 0, building_ads 9, ask $7,250 vs middle $26,848 -> 73% under).
    {
        "listing_id": "16",
        "url": "https://streeteasy.com/rental/16",
        "building": "b-6",
        "address": "1259 Jefferson Avenue",
        "unit": "1A",
        "neighbourhood": "Bushwick",
        "latitude": 40.700,
        "longitude": -73.930,
        "bedrooms": 3.0,
        "full_baths": 2.0,
        "half_baths": 0.0,
        "square_feet": 1600.0,
        "status": "ACTIVE",
        "ask": 7250.0,
        "days_on_market": 13.0,
        "model_median": 26848.0,
        "model_lo80": 22724.0,
        "model_hi80": 31993.0,
        "below_share": 0.0006,
        "unit_ads": 0,
    },
    # 17: area-only basis (unit_ads 0, building_ads 1), wide range:
    # gap_pct 25% > row 11's 16.7%, yet model_lo80 is $2,700 so cautious saving is 0!
    {
        "listing_id": "17",
        "url": "https://streeteasy.com/rental/17",
        "building": "b-7",
        "address": "55 Bedford Street",
        "unit": "3R",
        "neighbourhood": "west-village",
        "latitude": 40.730,
        "longitude": -74.003,
        "bedrooms": 1.0,
        "full_baths": 1.0,
        "half_baths": 0.0,
        "square_feet": 600.0,
        "status": "ACTIVE",
        "ask": 2700.0,
        "days_on_market": 1.0,
        "model_median": 3600.0,
        "model_lo80": 2700.0,
        "model_hi80": 4800.0,
        "below_share": 0.10,
        "unit_ads": 0,
    },
    # 14: missing score, dropped on load.
    {"listing_id": "14", "ask": 2000.0, "model_median": 2100.0, "below_share": None},
]

META = {
    "model": "drift-building",
    "run": "run-x",
    "gate": {
        "market": {"passes": True, "max_rhat": 1.004, "min_ess": 1034.0, "chains": 4},
        "heldout": {"passes": True, "max_rhat": 1.005, "min_ess": 1207.0, "chains": 4},
        "backtest": {"passes": False, "max_rhat": 1.07, "min_ess": 18.0, "chains": 4},
    },
    "scoring_day": "2026-11-09",
    "ads": 6774,
    "published": "2026-11-10T12:00:00Z",
    "heldout": {
        "rows": 189647,
        "elpd": 230884.75,
        "median_abs_error": 0.041,
        "rmse": 0.0825,
        "bias": -0.005,
        "coverage": {"50": 0.52, "80": 0.81, "90": 0.9, "95": 0.95},
        "run": "run-h",
        "split": "latest",
    },
    "backtest_run": "run-k",
}

VALIDATION = {
    "as_of": "2025-11-10",
    "ads_with_first_ask": 9000,
    "by_first_ask_place": [
        {
            "place": "0.0 to 0.1",
            "ads": 700,
            "median_days_on_market": 12.0,
            "share_within_14_days": 0.55,
            "share_cut": 0.08,
            "share_raised": 0.11,
        },
        {
            "place": "0.9 to 1.0",
            "ads": 1100,
            "median_days_on_market": 48.0,
            "share_within_14_days": 0.12,
            "share_cut": 0.51,
            "share_raised": 0.01,
        },
    ],
}

DIAG_ADS = [
    {
        "listing_id": "11",
        "unit_id": "u-11",
        "unit": "4B",
        "unit_ads": 4,
        "building_ads": 12,
        "basis": "unit",
        "floor": 4.0,
        "flags": [],
    },
    {
        "listing_id": "12",
        "unit_id": "u-12",
        "unit": "5C",
        "unit_ads": 0,
        "building_ads": 6,
        "basis": "building",
        "floor": 5.0,
        "flags": [],
    },
    {
        "listing_id": "13",
        "unit_id": "u-13",
        "unit": "2F",
        "unit_ads": 2,
        "building_ads": 7,
        "basis": "unit",
        "floor": 2.0,
        "flags": ["ask_jump"],
    },
    {
        "listing_id": "15",
        "unit_id": "u-15",
        "unit": "6A",
        "unit_ads": 0,
        "building_ads": 8,
        "basis": "building",
        "floor": 6.0,
        "flags": ["ppsf"],
    },
    {
        "listing_id": "16",
        "unit_id": "u-16",
        "unit": "1A",
        "unit_ads": 0,
        "building_ads": 9,
        "basis": "building",
        "floor": 1.0,
        "flags": ["extreme"],
    },
    {
        "listing_id": "17",
        "unit_id": "u-17",
        "unit": "3R",
        "unit_ads": 0,
        "building_ads": 1,
        "basis": "area",
        "floor": 3.0,
        "flags": [],
    },
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish(site_root: Path, rows=ROWS, meta=META, validation=VALIDATION) -> None:
    folder = site_root / "deals"
    folder.mkdir(exist_ok=True)
    (folder / "deals.json").write_text(json.dumps(rows))
    stamps = {"deals_sha256": sha(folder / "deals.json")}
    (folder / "validation.json").unlink(missing_ok=True)
    if validation is not None:
        (folder / "validation.json").write_text(json.dumps(validation))
        stamps["validation_sha256"] = sha(folder / "validation.json")
    (folder / "meta.json").unlink(missing_ok=True)
    if meta is not None:
        (folder / "meta.json").write_text(json.dumps(meta | stamps))


def publish_diagnostics(
    site_root: Path,
    ads: list[dict] = DIAG_ADS,
    bad_sha: bool = False,
    history: list[tuple] = (),
) -> None:
    folder = site_root / "diagnostics"
    folder.mkdir(exist_ok=True)
    ads_path = folder / "ads.parquet"
    hist_path = folder / "history.parquet"
    con = duckdb.connect()
    try:
        con.execute(
            "CREATE TABLE a (listing_id VARCHAR, unit_id VARCHAR, unit VARCHAR, "
            "unit_ads BIGINT, building_ads BIGINT, basis VARCHAR, floor DOUBLE, "
            "flags VARCHAR[], pet_policy VARCHAR)"
        )
        for r in ads:
            con.execute(
                "INSERT INTO a VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    r["listing_id"],
                    r["unit_id"],
                    r["unit"],
                    r["unit_ads"],
                    r["building_ads"],
                    r["basis"],
                    r["floor"],
                    r["flags"],
                    r.get("pet_policy"),
                ],
            )
        con.execute(f"COPY a TO '{ads_path}' (FORMAT parquet)")
        con.execute(
            "CREATE TABLE h (listing_id VARCHAR, building VARCHAR, unit_id VARCHAR, "
            "unit VARCHAR, day DATE, ask DOUBLE, bedrooms DOUBLE, full_baths DOUBLE, "
            "heldout BOOLEAN)"
        )
        for h in history:
            con.execute("INSERT INTO h VALUES (?, ?, ?, ?, ?, ?, ?, 1.0, false)", h)
        con.execute(f"COPY h TO '{hist_path}' (FORMAT parquet)")
    finally:
        con.close()
    meta = {
        "model": "drift-building",
        "sha256": {
            "ads.parquet": "0" * 64 if bad_sha else sha(ads_path),
            "history.parquet": sha(hist_path),
        },
    }
    (folder / "meta.json").write_text(json.dumps(meta))


def listed_ids(html: str) -> list[str]:
    return re.findall(r'href="/listings/([^"]+)"', html)


def test_load_computes_cautious_saving_cuts_and_borough_groups(site_root):
    assert deals.load(site_root) is None
    publish(site_root)
    data = deals.load(site_root)
    assert data is not None and not data["has_diagnostics"]
    assert [r["listing_id"] for r in data["rows"]] == [
        "11",
        "12",
        "13",
        "15",
        "16",
        "17",
    ]

    by_id = {r["listing_id"]: r for r in data["rows"]}
    # Row 11: 1 month free ($3,250 gross, $3,000 net), first ask $3,250 -> no net cut.
    assert round(by_id["11"]["cautious_saving"], 4) == round(300.0 / 3300.0, 4)
    assert by_id["11"]["cautious_usd"] == 300.0
    assert by_id["11"]["cut_usd"] is None
    assert by_id["11"]["basis_badge"] == "unit history, 4 ads"

    # Row 13: real $400 price cut from $4,400 to $4,000.
    assert by_id["13"]["cut_usd"] == 400.0

    # Row 16: no unit history and >35% under middle -> suspect.
    assert by_id["16"]["suspect"] is True
    assert by_id["11"]["suspect"] is False

    assert set(data["hood_groups"]) == {"Manhattan", "Brooklyn", "Other"}
    bands = [v["lower_than"] for v in data["validation"]["by_first_ask_place"]]
    assert bands == ["90% to 100%", "0% to 10%"]


def test_default_population_and_orders_without_and_with_diagnostics(site_root):
    publish(site_root)
    without_diag = deals.load(site_root)["rows"]
    # Without diagnostics, only unit_ads > 0 (11, 13) qualify for default basis.
    assert [r["listing_id"] for r in deals.choose(without_diag)] == ["11", "13"]
    # Including area-only adds 15 and 17 (while 16 stays suspect and 12 stays cautioned).
    assert [r["listing_id"] for r in deals.choose(without_diag, area=True)] == [
        "15",
        "11",
        "17",
        "13",
    ]
    # Notice cautious order puts 11 ($300/mo under lo80) ahead of 17 ($0 under lo80),
    # whereas discount order puts 17 (25% under middle) ahead of 11 (17% under middle).
    assert [
        r["listing_id"] for r in deals.choose(without_diag, area=True, sort="discount")
    ] == ["17", "15", "11", "13"]

    # With diagnostics, building-basis ad 15 (8 building ads) enters default population,
    # while suspect building-basis ad 16 (73% under) and area-only ad 17 stay hidden.
    publish_diagnostics(site_root)
    with_diag = deals.load(site_root)["rows"]
    assert [r["listing_id"] for r in deals.choose(with_diag)] == ["15", "11", "13"]
    assert [r["listing_id"] for r in deals.choose(with_diag, suspect=True)] == [
        "16",
        "15",
        "11",
        "13",
    ]
    assert [
        r["listing_id"]
        for r in deals.choose(with_diag, area=True, suspect=True, cautioned=True)
    ] == ["16", "15", "12", "11", "17", "13"]
    assert [
        r["listing_id"] for r in deals.choose(with_diag, area=True, sort="score")
    ] == ["11", "15", "17", "13"]
    assert [
        r["listing_id"] for r in deals.choose(with_diag, area=True, sort="new")
    ] == ["17", "11", "15", "13"]


def test_url_filters_for_hoods_beds_rent_sqft_floor_and_toggles(client, site_root):
    publish(site_root)
    publish_diagnostics(site_root)

    # Default page shows 15, 11, 13 in cautious saving order.
    html = client.get("/deals").get_data(as_text=True)
    assert listed_ids(html) == ["15", "11", "13"]
    assert "88 Wythe Avenue · 6A" in html and "building, 8 ads" in html
    assert "unit history, 4 ads" in html
    assert "$600/mo" in html and "$300/mo" in html
    assert "$3,250 on ad, 1 mo free" in html
    assert "cut $400" in html and "price/ft²" in html and "ask jump" in html
    assert html.count('class="deal-strip"') == 3
    # Backtest is inside a collapsed <details> block at the bottom.
    assert '<details class="card deals-backtest" id="backtest">' in html
    assert "90% to 100%" in html and "9,000 ads" in html
    # Low-place note: first asks below the 5% point close sooner for small apartments.
    assert "A low place says most for small apartments." in html
    assert "45% of the time for studios against 30% for mid-range asks" in html
    assert "39% against 29% for one bedroom" in html
    assert "no sooner (24% against 24%)" in html
    # The cautioned toggle's tooltip names every caution label.
    assert f'title="{escape(deals.CAUTIONED_TITLE)}"' in html
    assert all(
        label in deals.CAUTIONED_TITLE for label in deals.CAUTION_LABELS.values()
    )
    # Column headers carry explanatory title tooltips.
    assert '<th scope="col" class="num" title="Dollars per month below' in html

    # Multi-neighborhood and borough filters in URL.
    two_hoods = client.get("/deals?hood=Chelsea&hood=West+Village").get_data(
        as_text=True
    )
    assert listed_ids(two_hoods) == ["11", "13"]
    brooklyn = client.get("/deals?hood=Brooklyn").get_data(as_text=True)
    assert listed_ids(brooklyn) == ["15"]

    # Multiple bedroom counts, max rent, min square feet and floor at least.
    assert listed_ids(client.get("/deals?beds=0&beds=2").get_data(as_text=True)) == [
        "15",
        "13",
    ]
    assert listed_ids(client.get("/deals?max=3000").get_data(as_text=True)) == [
        "15",
        "11",
    ]
    assert listed_ids(client.get("/deals?min_sqft=800").get_data(as_text=True)) == [
        "15"
    ]
    assert listed_ids(client.get("/deals?floor=5").get_data(as_text=True)) == ["15"]

    # Hidden-count links keep active filters in the URL.
    filtered = client.get("/deals?beds=3&sort=new").get_data(as_text=True)
    assert "<strong>0</strong> of 6" in filtered
    assert 'href="/deals?beds=3&amp;suspect=1&amp;sort=new"' in filtered


def test_page_renders_without_diagnostics_and_refuses_bad_diagnostics_sha(
    client, site_root
):
    assert client.get("/deals").status_code == 503
    publish(site_root)
    resp = client.get("/deals")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert listed_ids(html) == ["11", "13"]
    assert "https://streeteasy.com/rental/11" in html
    assert "1 area-only" in html or "2 area-only" in html

    # Corrupted diagnostics sha refuses with 503 rather than mixing files.
    publish_diagnostics(site_root, bad_sha=True)
    bad = client.get("/deals")
    assert bad.status_code == 503
    assert "do not match" in bad.get_data(as_text=True)


def test_cautions_are_worded_and_match_frontier_codes():
    words = lambda **row: deals.caution_words(row)  # noqa: E731
    assert words() == [] and words(cautions=None) == [] and words(cautions=[]) == []
    assert words(cautions={"income": 1}) == [] and words(cautions=[7, None, ""]) == []
    assert words(cautions="income") == [deals.CAUTIONS["income"]]
    assert words(cautions=["income", "beds", "income", "new-code", 7]) == [
        deals.CAUTIONS["income"],
        deals.CAUTIONS["beds"],
        "a caution this page has no words for (new-code)",
    ]
    off = deals.CAUTIONS["off_market"]
    assert words(status="TEMPORARILY_OFF_MARKET") == [off]
    assert words(status="TEMPORARILY_OFF_MARKET", cautions=["off_market"]) == [off]

    source = Path(__file__).parents[2] / "frontier/src/rentfrontier/cautions.py"
    spec = importlib.util.spec_from_file_location("frontier_cautions", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert set(deals.CAUTIONS) == set(module.CODES)
    assert deals.OFF_MARKET == module.OFF_MARKET


def test_rows_with_missing_names_and_foreign_links(client, site_root):
    bare = {
        "listing_id": "21",
        "url": "javascript:alert(1)",
        "building": "b-9",
        "address": None,
        "unit": None,
        "neighbourhood": "nan",
        "bedrooms": None,
        "ask": 2500.0,
        "months_free": None,
        "days_on_market": None,
        "model_median": 3000.0,
        "model_lo80": None,
        "model_hi80": None,
        "below_share": 0.0,
        "unit_ads": 1,
    }
    odd = bare | {
        "listing_id": "x<y",
        "url": "https://example.com/rental/22",
        "address": "<script>alert(2)</script>",
        "neighbourhood": "<b>soho</b>",
        "below_share": 0.3,
    }
    rows = deals.load_rows([bare, odd])
    assert [r["url"] for r in rows] == ["https://streeteasy.com/rental/21", None]
    assert rows[0]["neighbourhood"] is None and rows[0]["lower_words"] == "over 99.9%"
    publish(site_root, rows=[bare, odd])
    assert deals.load(site_root)["hoods"] == [("<b>soho</b>", "<B>Soho</B>")]
    html = client.get("/deals").get_data(as_text=True)
    assert "Nan" not in html and "javascript:" not in html and "example.com" not in html
    assert "<script>alert(2)" not in html and "&lt;script&gt;alert(2)" in html
    assert "<b>soho</b>" not in html and "<B>Soho</B>" not in html
    assert "b-9" in html


def test_the_ring_is_the_deals_own_previous_ad_and_falls_back_for_old_files():
    base = {
        "listing_id": "31",
        "url": "https://streeteasy.com/rental/31",
        "building": "b-1",
        "ask": 3000.0,
        "model_median": 3600.0,
        "model_lo80": 3300.0,
        "model_hi80": 3900.0,
        "below_share": 0.05,
        "unit_ads": 1,
    }
    own = base | {"prev_ask": 2800.0, "prev_day": "2026-05-01"}
    # A deal whose unit has no previous ad in its fit draws no ring, whatever the
    # diagnostics say.
    none = base | {"listing_id": "32", "prev_ask": None, "prev_day": None}
    # A deals.json written before the deals carried their own previous ad.
    old = base | {"listing_id": "33"}
    diag = {
        lid: {"prev_ask": 9999.0, "prev_day": "2025-01-01"} for lid in ("31", "32")
    } | {"33": {"prev_ask": 3100.0, "prev_day": "2026-04-01"}}
    rows = {r["listing_id"]: r for r in deals.load_rows([own, none, old], diag=diag)}
    assert {k: (r["prev_ask"], r["prev_day"]) for k, r in rows.items()} == {
        "31": (2800.0, "2026-05-01"),
        "32": (None, None),
        "33": (3100.0, "2026-04-01"),
    }
    assert "Previous ad $2,800 on 2026-05-01" in rows["31"]["range_bar"]
    assert 'class="prev"' not in rows["32"]["range_bar"]
    assert "Previous" not in rows["32"]["range_bar"]
    assert "Previous ad $3,100 on 2026-04-01" in rows["33"]["range_bar"]
    # Without diagnostics the deal's own ring still shows.
    alone = deals.load_rows([own, old])
    assert 'class="prev"' in alone[0]["range_bar"]
    assert 'class="prev"' not in alone[1]["range_bar"]


def test_bad_query_strings_replaced_files_and_backtest_gate(client, site_root):
    publish(site_root)
    response = client.get(
        "/deals?beds=x&max=-5&min_sqft=-1&floor=0&sort=zzz&hood=nope&area=7"
    )
    assert response.status_code == 200
    assert "No ad on the market matches" in response.get_data(as_text=True)
    assert client.get("/deals?max=1e999&beds=1.5").status_code == 200

    # Backtest convergence warning shows only when backtest gate failed.
    missed = "missed the convergence test"
    assert missed in client.get("/deals").get_data(as_text=True)
    passed = META | {"gate": META["gate"] | {"backtest": META["gate"]["market"]}}
    publish(site_root, meta=passed)
    html = client.get("/deals").get_data(as_text=True)
    assert 'id="backtest"' in html and missed not in html

    # Unmatched meta/validation hashes drop out when deals.json is replaced alone.
    folder = site_root / "deals"
    (folder / "deals.json").write_text(json.dumps(ROWS[:1]))
    data = deals.load(site_root)
    assert len(data["rows"]) == 1 and data["meta"] == {}
    assert data["validation"]["by_first_ask_place"] == []
    bare_html = client.get("/deals").get_data(as_text=True)
    bare_main = bare_html.split("</main>", 1)[0]
    assert 'id="backtest"' not in bare_main and "drift-building" not in bare_main


def test_tagged_rows_hide_errors_and_unmodeled_but_keep_deals(client, site_root):
    publish(site_root)
    publish_diagnostics(site_root)

    # Default rows are 15, 11, 13; tag 15 as a data error, 13 as unmodeled, 11 as deal.
    tags.append(site_root, "15", "wrong_beds", "studio on floor plan")
    tags.append(site_root, "13", "condition", "unrenovated")
    tags.append(site_root, "11", "deal", "checked photos")

    default_html = client.get("/deals").get_data(as_text=True)
    assert listed_ids(default_html) == ["11"]
    assert 'class="c-tag tag-slot" data-listing="11"' in default_html
    assert "Real deal" in default_html
    assert "2 ruled out by your tags" in default_html
    assert 'href="/deals?tagged=1"' in default_html
    assert "tags.js?v=" in default_html

    # `tagged=1` brings back the ruled-out rows with their tag chips.
    shown_html = client.get("/deals?tagged=1").get_data(as_text=True)
    assert listed_ids(shown_html) == ["15", "11", "13"]
    assert "Wrong bedrooms" in shown_html and "Condition" in shown_html

    # Clearing row 15 restores it to the default list.
    tags.append(site_root, "15", "clear")
    after_clear = client.get("/deals").get_data(as_text=True)
    assert listed_ids(after_clear) == ["15", "11"]
    assert "1 ruled out by your tags" in after_clear


def test_deals_paging_carries_filters_at_fifty_per_page(client, site_root):
    many = [
        ROWS[0]
        | {
            "listing_id": str(1000 + i),
            "url": f"https://streeteasy.com/rental/{1000 + i}",
            "neighbourhood": "chelsea" if i < 115 else "harlem",
            "ask": 2500.0 + i,
            "model_lo80": 3500.0,
            "model_median": 3800.0,
        }
        for i in range(120)
    ]
    publish(site_root, rows=many)

    p1 = client.get("/deals?hood=Chelsea").get_data(as_text=True)
    ids_p1 = listed_ids(p1)
    assert len(ids_p1) == 50 and ids_p1[0] == "1000" and ids_p1[-1] == "1049"
    assert "showing 1 to 50" in p1
    assert "Next 50" in p1 and 'href="/deals?hood=Chelsea&amp;page=2"' in p1

    p2 = client.get("/deals?hood=Chelsea&page=2").get_data(as_text=True)
    ids_p2 = listed_ids(p2)
    assert len(ids_p2) == 50 and ids_p2[0] == "1050" and ids_p2[-1] == "1099"
    assert "Previous" in p2 and 'href="/deals?hood=Chelsea"' in p2
    assert 'href="/deals?hood=Chelsea&amp;page=3"' in p2

    p3 = client.get("/deals?hood=Chelsea&page=99").get_data(as_text=True)
    ids_p3 = listed_ids(p3)
    assert len(ids_p3) == 15 and ids_p3[0] == "1100" and ids_p3[-1] == "1114"
    assert 'href="/deals?hood=Chelsea&amp;page=2"' in p3


def test_sort_links_start_again_at_the_first_page(client, site_root):
    many = [
        ROWS[0]
        | {
            "listing_id": str(1000 + i),
            "url": f"https://streeteasy.com/rental/{1000 + i}",
            "ask": 2500.0 + i,
            "model_lo80": 3500.0,
            "model_median": 3800.0,
        }
        for i in range(120)
    ]
    publish(site_root, rows=many)
    page = client.get("/deals?hood=Chelsea&page=2").get_data(as_text=True)
    order = page.split('class="results-links">Order:', 1)[1].split("</p>", 1)[0]
    links = re.findall(r'href="([^"]+)"', order)
    assert len(links) == 3
    assert all("page=" not in link and "hood=Chelsea" in link for link in links)
    assert 'href="/deals?hood=Chelsea&amp;sort=new"' in order
    # The paging links of the same page keep the chosen order.
    newest = client.get("/deals?sort=new&page=2").get_data(as_text=True)
    assert 'href="/deals?sort=new&amp;page=3"' in newest
    # The form posts no page field, so a new order from it starts at page 1 too.
    form = page.split("<form", 1)[1].split("</form>", 1)[0]
    assert 'name="page"' not in form


def test_enriched_rows_cache_hits_and_invalidates_on_stamp_change(
    site_root, monkeypatch
):
    publish(site_root)
    publish_diagnostics(site_root)
    calls = 0
    real_load_rows = deals.load_rows

    def counted_load_rows(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_load_rows(*args, **kwargs)

    monkeypatch.setattr(deals, "load_rows", counted_load_rows)
    deals._enriched_cache.clear()

    first = deals.load(site_root)
    assert calls == 1 and first["has_diagnostics"] is True

    # Repeat loads and tag updates reuse cached enriched rows without rescanning.
    tags.append(site_root, "15", "wrong_price", "net ask")
    second = deals.load(site_root)
    assert calls == 1
    by_id = {r["listing_id"]: r for r in second["rows"]}
    assert by_id["15"]["ruled_out"] is True
    assert {r["listing_id"]: r for r in first["rows"]}["15"]["ruled_out"] is False

    # Updating diagnostics invalidates the cache via the diagnostics stamp.
    updated_diag = [
        (d | {"floor": 19.0}) if d["listing_id"] == "11" else d for d in DIAG_ADS
    ]
    publish_diagnostics(site_root, ads=updated_diag)
    third = deals.load(site_root)
    assert calls == 2
    assert {r["listing_id"]: r for r in third["rows"]}["11"]["floor"] == 19.0

    # Updating deals.json invalidates the cache via the deals stamp.
    publish(site_root, rows=ROWS[:2])
    fourth = deals.load(site_root)
    assert calls == 3 and len(fourth["rows"]) == 2


# Row 15 (2 BR in b-5, asking $2,900 under an 80% range from $3,500): its own ad, then
# three other 2 BR apartments of the building inside the year (median $3,000), an ad of
# its own apartment, a 1 BR and an ad older than the year. Row 11 (1 BR in b-1, asking
# $3,000): three other apartments asking far more (median $4,000).
PEER_HISTORY = [
    ("15", "b-5", "u-15", "6A", "2026-11-09", 2900.0, 2.0),
    ("150", "b-5", "u-15~2", "6A", "2026-03-01", 2000.0, 2.0),
    ("151", "b-5", "u-51", "2A", "2026-06-01", 2800.0, 2.0),
    ("152", "b-5", "u-52", "3A", "2026-07-01", 3000.0, 2.0),
    ("153", "b-5", "u-53", "4A", "2025-12-01", 3100.0, 2.0),
    ("154", "b-5", "u-54", "5A", "2026-08-01", 9000.0, 1.0),
    ("155", "b-5", "u-55", "7A", "2025-11-01", 9000.0, 2.0),
    ("11", "b-1", "u-11", "4B", "2026-11-09", 3000.0, 1.0),
    ("111", "b-1", "u-61", "1B", "2026-05-01", 3900.0, 1.0),
    ("112", "b-1", "u-62", "2B", "2026-05-02", 4000.0, 1.0),
    ("113", "b-1", "u-63", "3B", "2026-05-03", 4100.0, 1.0),
    ("13", "b-3", "u-13", "2F", "2026-11-09", 4000.0, 0.0),
    ("131", "b-3", "u-71", "1F", "2026-05-03", 4000.0, 0.0),
]


def test_peers_reads_other_apartments_same_beds_within_the_year(site_root):
    publish(site_root)
    publish_diagnostics(site_root, history=PEER_HISTORY)
    from apartments.site import facts

    peers = facts.load(site_root).peers(["15", "11", "13", "16"])
    assert peers["15"] == {"count": 3, "median": 3000.0}
    assert peers["11"] == {"count": 3, "median": 4000.0}
    assert peers["13"]["count"] == 1 and "16" not in peers
    assert facts.load(site_root).peers([]) == {}


def test_peer_caution_wording_and_thresholds():
    peers = {"count": 3, "median": 3000.0}
    chip = deals.peer_caution(2900.0, 3500.0, peers, 2.0)
    assert chip["code"] == deals.PEERS
    assert chip["description"] == (
        "asks about the same as 3 other 2 BR ads in the building (median $3,000)"
    )
    # 89% of the median, two peers, or an ask inside the 80% range: no caution.
    assert deals.peer_caution(2660.0, 3500.0, peers, 2.0) is None
    assert deals.peer_caution(2900.0, 3500.0, peers | {"count": 2}, 2.0) is None
    assert deals.peer_caution(2900.0, 2800.0, peers, 2.0) is None
    assert deals.peer_caution(2900.0, 3500.0, None, 2.0) is None
    assert "studio ads" in deals.peer_caution(2900.0, 3500.0, peers, 0.0)["description"]


def test_peer_rows_are_hidden_counted_and_carry_the_chip(client, site_root):
    publish(site_root)
    publish_diagnostics(site_root, history=PEER_HISTORY)
    rows = {r["listing_id"]: r for r in deals.load(site_root)["rows"]}
    assert rows["15"]["peer_count"] == 3 and rows["15"]["peer_median"] == 3000.0
    assert rows["15"]["peer_caution"].startswith("asks about the same as 3 other")
    assert rows["11"]["peer_count"] == 3 and rows["11"]["peer_caution"] is None
    assert rows["13"]["peer_count"] is None

    html = client.get("/deals").get_data(as_text=True)
    assert listed_ids(html) == ["11", "13"]
    assert '<a href="/deals?peers=1"' in html
    assert "1 at their building's asks</a>" in html

    shown = client.get("/deals?peers=1").get_data(as_text=True)
    assert listed_ids(shown) == ["15", "11", "13"]
    assert "at building&#39;s asks</span>" in shown
    assert "asks about the same as 3 other 2 BR ads in the building" in shown
    # `all=1` shows the publish's cautions and leaves the peer rows hidden.
    assert "15" not in listed_ids(client.get("/deals?all=1").get_data(as_text=True))


def test_listing_page_shows_peers_and_the_warning(client, site_root):
    grove = "the-grove-250-west-19th-street-new_york"
    row = ROWS[3] | {"listing_id": "1004", "building": grove}
    ad = DIAG_ADS[2] | {"listing_id": "1004"}
    history = [
        ("1004", grove, "u-15", "6A", "2026-11-09", 2900.0, 2.0),
        ("151", grove, "u-51", "2A", "2026-06-01", 2800.0, 2.0),
        ("152", grove, "u-52", "3A", "2026-07-01", 3000.0, 2.0),
        ("153", grove, "u-53", "4A", "2025-12-01", 3100.0, 2.0),
    ]
    publish(site_root, rows=[row])
    publish_diagnostics(site_root, ads=[ad], history=history)
    page = " ".join(client.get("/listings/1004").get_data(as_text=True).split())
    stat = page.split('id="peers"', 1)[1].split("</div>", 1)[0]
    assert "$3,000" in stat and "median of 3 ads in the past year" in stat
    warning = page.split('id="peer-warning"', 1)[1].split("</p>", 1)[0]
    assert "asks about the same as 3 other 2 BR ads in the building" in warning

    # Far below the peers' median: the figures stay and the warning goes.
    history[0] = ("1004", grove, "u-15", "6A", "2026-11-09", 2000.0, 2.0)
    publish(site_root, rows=[row | {"ask": 2000.0}])
    publish_diagnostics(site_root, ads=[ad], history=history)
    page = client.get("/listings/1004").get_data(as_text=True)
    assert 'id="peers"' in page and 'id="peer-warning"' not in page

    # A past ad has no peer figures.
    assert 'id="peers"' not in client.get("/listings/1001").get_data(as_text=True)


def test_ignored_values_are_listed_once(client, site_root):
    publish(site_root)
    html = client.get("/deals?max=abc&beds=9&sort=bogus&page=999").get_data(
        as_text=True
    )
    line = html.split('<p class="note ignored" role="status">', 1)[1].split("</p>")[0]
    assert "most you&#39;d pay &#34;abc&#34;" in line
    assert "bedrooms &#34;9&#34;" in line and "order &#34;bogus&#34;" in line
    assert "page &#34;999&#34; (the last page is 1)" in line
    assert html.count('class="note ignored"') == 1
    assert 'class="note ignored"' not in client.get("/deals?max=4000&beds=1").get_data(
        as_text=True
    )


def test_hood_summary_and_borough_headings(client, site_root):
    data_hoods = ["Chelsea", "West Village"]
    assert deals.hood_summary([]) == "Any neighborhood"
    assert deals.hood_summary(["Manhattan"]) == "All Manhattan"
    assert deals.hood_summary(["Chelsea"]) == "Chelsea"
    assert deals.hood_summary([*data_hoods, "Harlem"]) == "3 areas"
    assert deals.hood_summary(["Brooklyn", *data_hoods]) == "All Brooklyn + 2 areas"
    # A child of a selected borough adds nothing to the label.
    assert deals.hood_summary(["Queens", "Astoria"]) == "All Queens"
    assert deals.hood_summary(["Queens", "Astoria", "Brooklyn"]) == (
        "All Queens + All Brooklyn"
    )

    publish(site_root)
    html = client.get("/deals?hood=Chelsea&hood=West+Village").get_data(as_text=True)
    assert "<summary>2 areas</summary>" in html
    assert "<summary>Any neighborhood</summary>" in client.get("/deals").get_data(
        as_text=True
    )
    assert html.count("<legend>") >= 2 and "<legend>Brooklyn</legend>" in html


def test_neighborhood_picker_has_a_toolbar_and_stays_closed(client, site_root):
    publish(site_root)
    html = client.get("/deals?hood=Queens&hood=Astoria").get_data(as_text=True)
    # Applying a filter must not leave the menu covering the results.
    assert 'class="hood-picker" open' not in html
    assert 'class="hood-picker"' in html
    assert "<summary>All Queens</summary>" in html
    # Search, borough tabs and Clear/Done render as plain HTML.
    assert 'class="hood-toolbar"' in html
    assert 'class="hood-search"' in html
    assert 'class="hood-tab active" data-borough=""' in html
    assert 'class="hood-tab" data-borough="Manhattan"' in html
    assert 'class="hood-clear"' in html and 'class="hood-done"' in html

    plain = client.get("/deals").get_data(as_text=True)
    assert 'class="hood-toolbar"' in plain and 'class="hood-search"' in plain


def test_empty_result_lists_each_filter_with_a_link_to_drop_it(client, site_root):
    publish(site_root)
    html = client.get(
        "/deals?hood=Chelsea&beds=3&max=1000&min_sqft=500&floor=2"
    ).get_data(as_text=True)
    empty = html.split('class="empty">', 1)[1].split("</td>", 1)[0]
    drops = re.findall(r'<a class="drop-filter" href="([^"]+)">', empty)
    assert len(drops) == 5
    assert "/deals?beds=3&amp;max=1000&amp;min_sqft=500&amp;floor=2" in drops
    assert all("hood=Chelsea" in d for d in drops[1:])
    assert sum("beds=3" not in d for d in drops) == 1
    assert sum("max=1000" not in d for d in drops) == 1


def test_legend_sort_label_and_chip_tooltips(client, site_root):
    publish(site_root)
    publish_diagnostics(site_root)
    html = client.get("/deals").get_data(as_text=True)
    legend = html.split('<p class="note range-legend">', 1)[1].split("</p>", 1)[0]
    for word in ("50%, 80% and 95%", "middle", "dot is the ask", "ring", "previous"):
        assert word in legend
    assert html.index('class="note range-legend"') < html.index("<table")
    assert ">Lowest in range</a>" in html and ">In range<" not in html
    for basis in ("unit", "building"):
        assert (
            f'class="chip basis-badge basis-{basis}" title="{deals.BASIS_WORDS[basis]}'
            in html.replace("&#39;", "'")
        )
    flag = re.search(
        r'<span class="chip[^"]*"[^>]*title="([^"]+)"[^>]*>price/ft²', html
    )
    assert flag and "square foot" in flag.group(1)


def _synthetic_deal_row(
    idx: int,
    *,
    area_fail: bool = False,
    suspect_fail: bool = False,
    cautioned_fail: bool = False,
    tagged_fail: bool = False,
    peers_fail: bool = False,
    omit_optional: bool = False,
    **overrides,
) -> dict:
    row: dict = {
        "listing_id": str(idx),
        "ask": 3000.0,
        "below_share": 0.05,
        "model_median": 3600.0,
        "cautious_saving": 0.1,
        "gap_pct": 16.7,
        "days_on_market": 5.0,
        "neighbourhood": "chelsea",
        "hood_label": "Chelsea",
        "bedrooms": 1.0,
        "square_feet": 700.0,
        "floor": 4.0,
        "basis": "area" if area_fail else ("unit" if idx % 2 == 0 else "building"),
        "suspect": suspect_fail,
        "cautions": ["income-restricted"] if cautioned_fail else [],
    }
    if not omit_optional or tagged_fail:
        row["ruled_out"] = tagged_fail
    if not omit_optional or peers_fail:
        row["peer_caution"] = "asks about the same as peers" if peers_fail else None
    row.update(overrides)
    return row


def test_hidden_counts_matches_choose_for_all_32_toggle_combinations():
    rows: list[dict] = []
    idx = 0
    # Include all 2^5 failure combinations with distinct multiplicities so bucket
    # swaps or double-counting cannot cancel out.
    for mask, flags in enumerate(itertools.product((False, True), repeat=5)):
        area_f, suspect_f, cautioned_f, tagged_f, peers_f = flags
        copies = 1 + (mask % 3)
        for copy in range(copies):
            idx += 1
            rows.append(
                _synthetic_deal_row(
                    idx,
                    area_fail=area_f,
                    suspect_fail=suspect_f,
                    cautioned_fail=cautioned_f,
                    tagged_fail=tagged_f,
                    peers_fail=peers_f,
                    omit_optional=(copy == 0),
                )
            )

    # Add rows that fail each attribute filter (hood, beds, max_rent, min_sqft, min_floor)
    # across single-toggle failures to verify attribute filters exclude them from counts.
    attr_mismatches = [
        {"neighbourhood": "harlem", "hood_label": "Harlem"},
        {"neighbourhood": None, "hood_label": ""},
        {"bedrooms": 3.0},
        {"bedrooms": None},
        {"ask": 5000.0},
        {"square_feet": 400.0},
        {"square_feet": None},
        {"floor": 1.0},
        {"floor": None},
    ]
    for mismatch in attr_mismatches:
        for flag_name in (
            "area_fail",
            "suspect_fail",
            "cautioned_fail",
            "tagged_fail",
            "peers_fail",
        ):
            idx += 1
            rows.append(_synthetic_deal_row(idx, **{flag_name: True}, **mismatch))

    base_choices = [
        deals.Choice(),
        deals.Choice(
            hood=["Chelsea"],
            beds=["1"],
            max_rent=4000.0,
            min_sqft=600.0,
            min_floor=3,
        ),
    ]
    toggle_keys = ("area", "suspect", "cautioned", "tagged", "peers")
    for base in base_choices:
        for values in itertools.product((False, True), repeat=5):
            c = deals.Choice(
                hood=list(base.hood),
                beds=list(base.beds),
                max_rent=base.max_rent,
                min_sqft=base.min_sqft,
                min_floor=base.min_floor,
                area=values[0],
                suspect=values[1],
                cautioned=values[2],
                tagged=values[3],
                peers=values[4],
            )
            shown = deals.choose(rows, c)
            expected = {
                key: (
                    0
                    if getattr(c, key)
                    else len(deals.choose(rows, c, **{key: True})) - len(shown)
                )
                for key in toggle_keys
            }
            assert deals.hidden_counts(rows, c, len(shown)) == expected
            assert deals.hidden_counts(rows, c) == expected


def test_hidden_counts_single_pass_without_calling_choose(monkeypatch):
    rows = [
        _synthetic_deal_row(1),
        _synthetic_deal_row(2, area_fail=True),
        _synthetic_deal_row(3, suspect_fail=True),
        _synthetic_deal_row(4, cautioned_fail=True),
        _synthetic_deal_row(5, tagged_fail=True),
        _synthetic_deal_row(6, peers_fail=True),
        _synthetic_deal_row(7, area_fail=True, suspect_fail=True),
    ]

    def fail_choose(*args, **kwargs):
        raise AssertionError("hidden_counts should not call choose()")

    monkeypatch.setattr(deals, "choose", fail_choose)

    assert deals.hidden_counts([], deals.Choice(), 0) == {
        "area": 0,
        "suspect": 0,
        "cautioned": 0,
        "tagged": 0,
        "peers": 0,
    }
    assert deals.hidden_counts(rows, deals.Choice(), 1) == {
        "area": 1,
        "suspect": 1,
        "cautioned": 1,
        "tagged": 1,
        "peers": 1,
    }
    all_on = deals.Choice(
        area=True, suspect=True, cautioned=True, tagged=True, peers=True
    )
    assert deals.hidden_counts(rows, all_on, len(rows)) == {
        "area": 0,
        "suspect": 0,
        "cautioned": 0,
        "tagged": 0,
        "peers": 0,
    }


# Each listed ad's pet policy as the diagnostics say it: allowed, not allowed,
# approval required, allowed with unknown restrictions and unstated (None).
PETS_DIAG = [
    DIAG_ADS[0] | {"pet_policy": "allowed"},
    DIAG_ADS[1] | {"pet_policy": "not_allowed"},
    DIAG_ADS[2] | {"pet_policy": "approval_required"},
    DIAG_ADS[3] | {"pet_policy": "allowed_restrictions_unknown"},
    DIAG_ADS[4] | {"pet_policy": None},
    DIAG_ADS[5] | {"pet_policy": "not_allowed"},
]


def test_pets_choice_parsing_and_filter_words():
    for key in ("allowed", "ok", "not_no", "no"):
        c = deals.choice({"pets": key})
        assert c.pets == key and c.active()
        assert c.args()["pets"] == key
        assert c.filters() == [(deals.PETS[key], {"pets": None, "page": None})]
    assert deals.choice({}).pets is None
    assert deals.choice({"pets": ""}).pets is None
    assert not deals.choice({"pets": ""}).active()

    bad = deals.choice({"pets": "dragons"})
    assert bad.pets is None and not bad.active()
    assert bad.ignored == ['pets "dragons" (not a pet filter this page has)']
    # A long bogus value is cut for the page's message.
    assert deals.choice({"pets": "x" * 100}).ignored == [
        f'pets "{"x" * 40}" (not a pet filter this page has)'
    ]


def test_pets_filter_keeps_only_matching_policies(site_root):
    publish(site_root)
    publish_diagnostics(site_root, ads=PETS_DIAG)
    rows = deals.load(site_root)["rows"]

    def ids(**changes):
        return [r["listing_id"] for r in deals.choose(rows, deals.Choice(**changes))]

    # All six rows: every default toggle open.
    wide = {"area": True, "suspect": True, "cautioned": True, "peers": True}
    assert ids(**wide) == ["16", "15", "12", "11", "17", "13"]
    assert ids(**wide) == ids(pets=None, **wide)

    # 15 is allowed with unknown restrictions and 11 is allowed.
    assert ids(pets="allowed", **wide) == ["15", "11"]
    # Approval required (13) joins the allowed set.
    assert ids(pets="ok", **wide) == ["15", "11", "13"]
    # Not 'no pets' keeps approval, allowed and unstated (16), dropping 12 and 17.
    assert ids(pets="not_no", **wide) == ["16", "15", "11", "13"]
    # Only the explicit 'not allowed' ads remain.
    assert ids(pets="no", **wide) == ["12", "17"]

    # The filters do not depend on every toggle being open.
    assert ids(pets="allowed") == ["15", "11"]
    assert ids(pets="not_no") == ["15", "11", "13"]


def test_pets_filter_on_the_page_and_invalid_value(client, site_root):
    publish(site_root)
    publish_diagnostics(site_root, ads=PETS_DIAG)

    assert listed_ids(client.get("/deals?pets=allowed").get_data(as_text=True)) == [
        "15",
        "11",
    ]
    assert listed_ids(client.get("/deals?pets=ok").get_data(as_text=True)) == [
        "15",
        "11",
        "13",
    ]
    assert listed_ids(client.get("/deals?pets=not_no").get_data(as_text=True)) == [
        "15",
        "11",
        "13",
    ]
    # The only 'no pets' ads are cautioned (12) and area-only (17).
    no_pets = client.get("/deals?pets=no&all=1&area=1").get_data(as_text=True)
    assert listed_ids(no_pets) == ["12", "17"]
    # The select shows the current choice.
    assert '<option value="no" selected>No pets</option>' in no_pets

    # An unknown pet filter is ignored, and the page says so once.
    html = client.get("/deals?pets=dragons").get_data(as_text=True)
    assert listed_ids(html) == ["15", "11", "13"]
    line = html.split('<p class="note ignored" role="status">', 1)[1].split("</p>")[0]
    assert "pets &#34;dragons&#34; (not a pet filter this page has)" in line
    assert html.count('class="note ignored"') == 1


def test_pets_filter_carries_across_sort_and_paging_links(client, site_root):
    many = [
        ROWS[0]
        | {
            "listing_id": str(1000 + i),
            "url": f"https://streeteasy.com/rental/{1000 + i}",
            "ask": 2500.0 + i,
            "model_lo80": 3500.0,
            "model_median": 3800.0,
        }
        for i in range(120)
    ]
    ads = [
        DIAG_ADS[0]
        | {
            "listing_id": str(1000 + i),
            "unit_id": f"u-{1000 + i}",
            "pet_policy": "allowed",
        }
        for i in range(120)
    ]
    publish(site_root, rows=many)
    publish_diagnostics(site_root, ads=ads)

    p1 = client.get("/deals?pets=allowed").get_data(as_text=True)
    assert len(listed_ids(p1)) == 50
    assert "showing 1 to 50" in p1
    assert 'href="/deals?pets=allowed&amp;page=2"' in p1

    order = p1.split('class="results-links">Order:', 1)[1].split("</p>", 1)[0]
    links = re.findall(r'href="([^"]+)"', order)
    assert len(links) == 3
    assert all("pets=allowed" in link and "page=" not in link for link in links)
    assert 'href="/deals?pets=allowed&amp;sort=new"' in order

    p2 = client.get("/deals?pets=allowed&page=2").get_data(as_text=True)
    assert 'href="/deals?pets=allowed&amp;page=3"' in p2
    assert 'href="/deals?pets=allowed"' in p2


def test_empty_result_drops_the_pets_filter(client, site_root):
    publish(site_root)
    publish_diagnostics(site_root, ads=PETS_DIAG)
    html = client.get("/deals?pets=no").get_data(as_text=True)
    assert listed_ids(html) == []
    empty = html.split('class="empty">', 1)[1].split("</td>", 1)[0]
    drops = re.findall(r'<a class="drop-filter" href="([^"]+)">([^<]+)</a>', empty)
    assert ("/deals", "No pets") in drops


def test_pet_labels_show_on_rows_when_diagnostics_state_a_policy(client, site_root):
    publish(site_root)
    publish_diagnostics(site_root, ads=PETS_DIAG)
    html = client.get("/deals").get_data(as_text=True)
    assert listed_ids(html) == ["15", "11", "13"]
    table = html.split('<table class="data deals">', 1)[1].split("</table>", 1)[0]
    # 15 (restrictions unknown) and 11 (allowed) show "pets allowed"; 13 shows
    # "pets w/ approval". Row 12 ("no pets") is hidden by its caution.
    assert table.count("pets allowed") == 2
    assert "pets w/ approval" in table
    assert "no pets" not in table

    shown = client.get("/deals?all=1&area=1").get_data(as_text=True)
    shown_table = shown.split('<table class="data deals">', 1)[1].split("</table>", 1)[
        0
    ]
    assert "no pets" in shown_table


def map_data(html: str) -> dict:
    match = re.search(
        r'<script type="application/json" id="deals-map-data">(.*?)</script>',
        html,
        re.S,
    )
    assert match, "the map data block is missing"
    return json.loads(match.group(1))


def test_map_view_carries_every_filtered_point_and_hides_the_table(client, site_root):
    publish(site_root)
    publish_diagnostics(site_root)
    response = client.get("/deals?view=map")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    payload = map_data(html)

    # Default population with diagnostics: 15, 11, 13 in cautious saving order.
    assert payload["total"] == 3
    assert [p["id"] for p in payload["points"]] == ["15", "11", "13"]
    assert [p["rank"] for p in payload["points"]] == [1, 2, 3]
    by_id = {p["id"]: p for p in payload["points"]}
    assert (by_id["11"]["lat"], by_id["11"]["lon"]) == (40.734, -73.999)
    assert (by_id["15"]["lat"], by_id["15"]["lon"]) == (40.718, -73.958)
    assert by_id["11"]["href"] == "/listings/11"
    assert by_id["11"]["se"] == "https://streeteasy.com/rental/11"
    assert by_id["15"]["ask"] == 2900 and by_id["15"]["mid"] == 3800
    assert by_id["15"]["lo80"] == 3500 and by_id["15"]["hi80"] == 4150
    assert by_id["15"]["cs_usd"] == 600
    assert by_id["15"]["hood"] == "Williamsburg"
    assert by_id["15"]["basis"] == "building, 8 ads"
    assert "nyc-basemap.json" in payload["basemap_url"]
    assert payload["tile_url"] == (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Topo_Map/MapServer/tile/{z}/{y}/{x}"
    )
    assert "tile_light" not in payload
    assert "tile_dark" not in payload

    # The form keeps Map on Apply, and the table with its pager is gone.
    assert '<input type="hidden" name="view" value="map">' in html
    assert '<table class="data deals">' not in html
    assert 'class="pager"' not in html
    assert "deals-map.js?v=" in html
    assert 'aria-current="page">Map</a>' in html
    assert '<div class="deals-map-tiles" aria-hidden="true"></div>' in html
    assert 'Tiles © <a href="https://www.esri.com/"' in html
    assert ">Esri</a>" in html
    assert "carto.com/attributions" not in html


def test_map_view_has_a_light_dark_theme_toggle(client, site_root):
    publish(site_root)
    publish_diagnostics(site_root)
    html = client.get("/deals?view=map").get_data(as_text=True)
    assert (
        '<button type="button" data-map="theme" aria-label="Switch map color theme" '
        'aria-pressed="false" title="Toggle dark map">Dark</button>' in html
    )
    script = (Path(deals.__file__).parent / "static" / "deals-map.js").read_text()
    assert '"nyc-rents-map-theme"' in script


def test_map_view_has_compass_only_no_step_rotation(client, site_root):
    publish(site_root)
    publish_diagnostics(site_root)
    html = client.get("/deals?view=map").get_data(as_text=True)
    assert 'data-map="compass"' in html
    assert 'data-map="rot-ccw"' not in html
    assert 'data-map="rot-cw"' not in html
    assert 'class="deals-map-rot-pair"' not in html
    assert 'class="map-compass-icon"' in html
    assert 'aria-label="Rotate map counterclockwise"' not in html
    assert 'aria-label="Rotate map clockwise"' not in html
    # The compass sits between Fit and Dark and starts on true North.
    assert 'title="Align Manhattan grid (29°)"><svg class="map-compass-icon"' in html
    assert 'data-map="compass" aria-label="Toggle Manhattan grid orientation"' in html
    # The controls never carry inline style attributes under the strict CSP.
    hud = re.search(
        r'<div class="deals-map-hud".*?<p class="deals-map-status"', html, re.S
    )
    assert hud is not None and "style=" not in hud.group(0)
    # The list view has no map, so no compass or rotation controls either.
    assert 'data-map="compass"' not in client.get("/deals").get_data(as_text=True)


def test_map_script_has_only_north_and_grid_bearings():
    script = (Path(deals.__file__).parent / "static" / "deals-map.js").read_text()
    assert "function project(" in script
    assert "function unproject(" in script
    assert "function normalizeBearing(" in script
    assert '"rotate(" + (-bearing).toFixed(2) + "deg)' in script
    assert "Math.abs(cosB)" in script and "Math.abs(sinB)" in script
    assert "MANHATTAN_BEARING = 29" in script
    # The compass toggles strictly between 0 and 29 degrees.
    assert "Math.abs(bearing) > 0.5 ? 0 : MANHATTAN_BEARING" in script
    # No free rotation: no twist, no step buttons, no rotate keys or drags.
    assert "TWIST_DEADZONE" not in script
    assert "rot-ccw" not in script and "rot-cw" not in script
    assert "ROTATE_STEP" not in script
    assert 'data-map="rot-' not in script
    assert "rightDragMoved" not in script
    assert "event.button === 2" not in script
    assert "shiftKey" not in script
    assert "contextmenu" not in script
    assert '"["' not in script and '"]"' not in script


def test_map_view_allows_esri_tiles_and_the_list_view_does_not(client, site_root):
    publish(site_root)
    publish_diagnostics(site_root)
    map_csp = client.get("/deals?view=map").headers["Content-Security-Policy"]
    assert "img-src 'self' data:" in map_csp
    assert "https://server.arcgisonline.com" in map_csp

    for path in ("/deals", "/"):
        csp = client.get(path).headers["Content-Security-Policy"]
        assert "img-src 'self' data:;" in csp
        assert "server.arcgisonline.com" not in csp
        assert "tile.openstreetmap.org" not in csp
        assert "basemaps.cartocdn.com" not in csp


def test_map_view_filters_points_and_list_link_drops_only_the_view(client, site_root):
    publish(site_root)
    publish_diagnostics(site_root)
    html = client.get("/deals?view=map&hood=Chelsea").get_data(as_text=True)
    payload = map_data(html)
    assert [p["id"] for p in payload["points"]] == ["13"]
    assert payload["points"][0]["hood"] == "Chelsea"

    list_link = re.search(r'<a href="([^"]*)"[^>]*>List</a>', html)
    assert list_link is not None
    assert list_link.group(1) == "/deals?hood=Chelsea"
    assert 'aria-current="page">Map</a>' in html


def test_bad_view_falls_back_to_the_list_and_says_so(client, site_root):
    publish(site_root)
    html = client.get("/deals?view=bogus").get_data(as_text=True)
    assert 'class="note ignored"' in html
    assert "view &#34;bogus&#34; (the choices are list or map)" in html
    assert '<table class="data deals">' in html
    assert 'id="deals-map-data"' not in html
    assert 'aria-current="page">List</a>' in html


def test_view_is_not_a_narrowing_filter_and_map_is_the_only_url_change():
    assert deals.VIEWS == ("list", "map")
    plain = deals.choice({})
    assert plain.view == "list" and plain.args() == {} and not plain.active()
    mapped = deals.choice({"view": "map"})
    assert mapped.view == "map" and mapped.args() == {"view": "map"}
    assert not mapped.active()
    assert deals.Choice(view="map").args(view=None) == {}
    assert deals.Choice(view="map", hood=["Chelsea"]).args() == {
        "hood": ["Chelsea"],
        "view": "map",
    }


def test_map_points_need_finite_coordinates_and_round_for_the_page():
    rows = deals.load_rows(
        [
            ROWS[0],
            ROWS[0] | {"listing_id": "x", "latitude": None},
            ROWS[0] | {"listing_id": "y", "longitude": "not a number"},
        ]
    )
    points = deals.map_points(rows, lambda lid: f"/listings/{lid}")
    assert [p["id"] for p in points] == ["11"]
    point = points[0]
    assert point["lat"] == 40.734 and point["lon"] == -73.999
    assert point["gap_pct"] == round(100 * (3600.0 - 3000.0) / 3600.0, 1)
    assert point["below"] == 0.012
    assert point["cautions"] == []
    assert point["href"] == "/listings/11"


def test_the_map_basemap_asset_has_every_layer_and_the_projection():
    path = Path(deals.__file__).parent / "static" / "nyc-basemap.json"
    basemap = json.loads(path.read_text())
    assert set(basemap) == {"proj", "coastlines", "parks", "streets", "subways"}
    assert basemap["coastlines"] and basemap["parks"] and basemap["subways"]
    assert basemap["streets"].startswith("M") and "L" in basemap["streets"]

    projection = basemap["proj"]
    assert projection["lat0"] == 40.71
    assert (projection["lon_min"], projection["lon_max"]) == (-74.265, -73.695)
    assert (projection["lat_min"], projection["lat_max"]) == (40.490, 40.920)
    assert projection["w"] == 820 and projection["h"] == 815.1
    assert projection["px_per_lon"] == round(820 / 0.57, 6)
    assert projection["px_per_lat"] == round(815.1 / 0.43, 6)
    assert all(
        len(stop) == 4 and isinstance(stop[0], (int, float))
        for stop in basemap["subways"]
    )
    assert path.stat().st_size <= 250 * 1024


def test_map_tile_images_send_origin_referrer():
    script = (Path(deals.__file__).parent / "static" / "deals-map.js").read_text()
    ref_pos = script.find('img.referrerPolicy = "origin"')
    src_pos = script.find("img.src = tileUrl(")
    assert ref_pos != -1 and src_pos != -1 and ref_pos < src_pos


def test_map_tile_url_substitutes_by_token_name():
    script = (Path(deals.__file__).parent / "static" / "deals-map.js").read_text()
    # Esri orders its path {z}/{y}/{x}; the substitution is by token name, so
    # that order passes straight through.
    assert '.replace("{z}", z)' in script
    assert '.replace("{x}", tx)' in script
    assert '.replace("{y}", ty)' in script
