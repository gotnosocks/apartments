"""The area collector against a fake GraphQL API, with no network requests."""

import json
import math
import re
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import requests

from streeteasy_archive import collection_policy as policy
from streeteasy_archive import graphql_export as ge
from streeteasy_archive import graphql_search as gs
from streeteasy_archive.graphql_search import Budget, Client, Collector, Stop
from streeteasy_archive.store import ArchiveStore

SLUG = "demo-500-west-43-street-new_york"

LEGACY_TABLES = (
    "observations",
    "snapshots",
    "frontier",
    "scope_urls",
    "scope_buildings",
    "collection_memberships",
    "collection_exclusions",
    "url_aliases",
)


def record(ad, unit, status, price, beds, history, latest, building="17503"):
    """An ad's record as rentalsByListingIds writes it, with typenames and float numbers."""
    return {
        "__typename": "RentalListing",
        "id": str(ad),
        "slug": unit,
        "buildingId": building,
        "status": status,
        "createdAt": "2026-09-01T12:00:00Z",
        "latestListing": {
            "id": str(latest),
            "status": "ACTIVE",
            "pricing": {"price": 1.0},
        },
        "pricing": {"__typename": "Pricing", "price": float(price)},
        "propertyDetails": {
            "address": {
                "displayUnit": "#" + unit.upper(),
                "street": "500 West 43rd Street",
            },
            "bedroomCount": None if beds is None else float(beds),
            "fullBathroomCount": 1.0,
            "halfBathroomCount": 0.0,
        },
        "propertyHistory": [
            {
                "__typename": "PropertyHistory",
                "listingId": str(h),
                "rentalEventsOfInterest": [
                    {
                        "__typename": "RentalStatusChangeOfInterest",
                        "date": f"2026-0{1 + i}-01",
                        "price": float(price),
                        "status": "LISTED",
                    }
                ],
            }
            for i, h in enumerate(history)
        ],
    }


HISTORY_12B = [1300005, 1300003, 1300001, 1199999]


def world():
    """Ads keyed by ID. Unit 12b's ad 1300003 has no record in the API."""
    ads = {
        "1300005": record(1300005, "12b", "ACTIVE", 4100, 1, HISTORY_12B, 1300005),
        "1300001": record(1300001, "12b", "RENTED", 3900, 1, HISTORY_12B, 1300005),
        "1199999": record(1199999, "12b", "RENTED", 3000, 1, HISTORY_12B, 1300005),
        "1300007": record(1300007, "4a", "ACTIVE", 2500, 0, [1300007], 1300007),
        "1300010": record(
            1300010, "7c", "ACTIVE", 5200, 2, [1300010], 1300010, "17504"
        ),
    }
    buildings = {
        "17503": {
            "__typename": "Building",
            "id": "17503",
            "slug": SLUG,
            "name": "Demo",
            "geoCenter": {"latitude": 40.76, "longitude": -73.99},
        },
        "17504": {
            "__typename": "Building",
            "id": "17504",
            "slug": None,
            "name": "No slug",
        },
    }
    return ads, buildings


def search_rows(ads, ids):
    return [
        (
            int(i),
            ads[str(i)]["pricing"]["price"],
            ads[str(i)]["propertyDetails"]["bedroomCount"],
            ads[str(i)]["status"],
        )
        for i in ids
    ]


class FakeResponse:
    def __init__(self, status_code, payload=None, headers=None):
        self.status_code = status_code
        self.headers = headers or {}
        self.payload = payload

    def json(self):
        if self.payload is None:
            raise ValueError("not JSON")
        return self.payload


def oxylabs(content, status=200):
    return FakeResponse(200, {"results": [{"status_code": status, "content": content}]})


SEARCH = re.compile(
    r"(\w+): searchRentals\(input: \{sorting: \{attribute: LISTED_AT, direction: (\w+)\}, "
    r"adStrategy: NONE, filters: \{(.*?)\}, perPage: (\d+), page: 1\}\)"
)
BY_IDS = re.compile(r"(\w+): (rentalsByListingIds|buildingsByIds)\(ids: \[([\d ]*)\]\)")
BOX = re.compile(
    r"boundingBox: \{topLeft: \{latitude: ([-\d.]+), longitude: ([-\d.]+)\}, "
    r"bottomRight: \{latitude: ([-\d.]+), longitude: ([-\d.]+)\}\}"
)


class FakeAPI:
    """Oxylabs and api-v6 together: answers each aliased field from the world's tables.

    `search` holds (ID, price, bedrooms, status) rows. `areas` maps an ID to its area, and a
    search with an `areas` filter keeps the IDs whose area is in the filter. With no map,
    every row matches.
    `places` maps an ID to its latitude and longitude in microdegrees. A search with a
    `boundingBox` filter keeps the IDs with a place in the box or on its edge.
    `fail(query)` may return a response in place of the answer.
    """

    def __init__(self, ads, buildings, search, fail=None):
        self.ads, self.buildings, self.search = ads, buildings, search
        self.fail = fail or (lambda query: None)
        self.areas, self.places = {}, {}
        self.queries = []

    def __call__(self, url, **kw):
        assert url == gs.API_URL and kw["auth"] == ("user", "secret")
        target = kw["json"]["url"]
        assert target.startswith(gs.API_HOST) and len(target) <= gs.MAX_URL
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(target).query)["query"][0]
        self.queries.append(query)
        failure = self.fail(query)
        if failure is not None:
            return failure
        data = {}
        for alias, direction, filters, per_page in SEARCH.findall(query):
            data[alias] = self._search(direction, filters, int(per_page))
        for alias, root, ids in BY_IDS.findall(query):
            table = self.ads if root == "rentalsByListingIds" else self.buildings
            data[alias] = [table[i] for i in ids.split() if i in table]
        return oxylabs(json.dumps({"data": data}))

    def _search(self, direction, filters, per_page):
        rows = list(self.search)
        areas = re.search(r"areas: \[([\d, ]*)\]", filters)
        if self.areas and areas:
            wanted = {int(a) for a in areas[1].split(", ")}
            rows = [r for r in rows if self.areas.get(r[0]) in wanted]
        price = re.search(r"price: \{lowerBound: (\d+), upperBound: (\d+)\}", filters)
        beds = re.search(
            r"bedrooms: \{lowerBound: (\d+)(?:, upperBound: (\d+))?\}", filters
        )
        if price:
            rows = [r for r in rows if int(price[1]) <= r[1] <= int(price[2])]
        if beds:
            rows = [
                r
                for r in rows
                if r[2] is not None
                and int(beds[1]) <= r[2] <= (int(beds[2]) if beds[2] else math.inf)
            ]
        if "rentalStatus: ACTIVE" in filters:
            rows = [r for r in rows if r[3] == "ACTIVE"]
        if box := BOX.search(filters):
            north, west, south, east = (round(float(v) * 1e6) for v in box.groups())
            rows = [
                r
                for r in rows
                if r[0] in self.places
                and south <= self.places[r[0]][0] <= north
                and west <= self.places[r[0]][1] <= east
            ]
        rows.sort(reverse=direction == "DESCENDING")
        answer = {"totalCount": len(rows)}
        if per_page > 1:
            answer["edges"] = [{"node": {"id": str(r[0])}} for r in rows[:per_page]]
        return answer


def make_api(**kw):
    ads, buildings = world()
    return FakeAPI(
        ads, buildings, search_rows(ads, [1300001, 1300005, 1300007, 1300010]), **kw
    )


def make_collector(
    root, api, *, max_requests=100, workers=1, region="test", areas=(103,), **kw
):
    client = Client(
        max_requests,
        64,
        post=api,
        credentials=lambda: ("user", "secret"),
        sleep=lambda s: None,
    )
    return Collector(
        ArchiveStore(root), client, region, list(areas), workers=workers, **kw
    )


def reads(api, root="rentalsByListingIds"):
    """The IDs of every `root` read in the API's queries."""
    return {
        int(i)
        for q in api.queries
        for ids in re.findall(root + r"\(ids: \[([\d ]*)\]\)", q)
        for i in ids.split()
    }


def assert_legacy_tables_empty(db):
    existing = {
        r[0]
        for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    for table in LEGACY_TABLES:
        if table in existing:
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0, table


def ads_state(c):
    return {
        r["listing_id"]: (
            r["building_id"],
            r["latest_id"],
            r["status"],
            r["history"],
            r["record_sha256"],
        )
        for r in c.db.execute("SELECT * FROM graphql_search_ads ORDER BY listing_id")
    }


def buildings_state(c):
    return {
        r["building_id"]: r["slug"]
        for r in c.db.execute(
            "SELECT building_id, slug FROM graphql_search_buildings ORDER BY building_id"
        )
    }


def test_backfill_collects_ads_buildings_and_raw_bodies_only(tmp_path):
    api = make_api()
    c = make_collector(tmp_path / "archive", api)
    report = c.collect()

    assert report["invocation"]["stopped"] is None
    assert "write" not in report
    assert report["enumeration"]["total"] == 4 and report["enumeration"]["hits"] == 4
    assert_legacy_tables_empty(c.db)

    # Ads at or above MIN_LISTING_ID (including unit history) are stored; 1199999 is skipped.
    ads = {
        r["listing_id"]: dict(r)
        for r in c.db.execute("SELECT * FROM graphql_search_ads ORDER BY listing_id")
    }
    assert set(ads) == {1300001, 1300003, 1300005, 1300007, 1300010}
    assert ads[1300003]["response_id"] is None
    for lid in (1300001, 1300005, 1300007, 1300010):
        assert ads[lid]["response_id"] is not None
        assert ads[lid]["written_run"] is None
        assert ads[lid]["unit_written"] is None
    assert ads[1300005]["status"] == "ACTIVE"
    assert ads[1300001]["status"] == "RENTED"
    assert json.loads(ads[1300005]["history"]) == HISTORY_12B

    buildings = {
        r["building_id"]: dict(r)
        for r in c.db.execute(
            "SELECT * FROM graphql_search_buildings ORDER BY building_id"
        )
    }
    assert set(buildings) == {"17503", "17504"}
    assert buildings["17503"]["slug"] == SLUG
    assert buildings["17504"]["slug"] is None
    assert buildings["17503"]["written_run"] is None

    members = {
        r["listing_id"]
        for r in c.db.execute("SELECT listing_id FROM graphql_search_members")
    }
    assert members == {1300001, 1300003, 1300005, 1300007, 1300010}

    # Only raw batch response bodies and query URLs live in bodies/ (no per-ad/building copies).
    responses = c.db.execute(
        "SELECT sha256, query_sha256, kind FROM graphql_search_responses ORDER BY id"
    ).fetchall()
    assert [r["kind"] for r in responses] == ["ads", "ads", "buildings"]
    expected_hashes = {h for r in responses for h in (r["sha256"], r["query_sha256"])}
    stored_hashes = {r[0] for r in c.db.execute("SELECT hash FROM bodies")}
    assert stored_hashes == expected_hashes

    # Counts and ID reads go in one request each, ads in two rounds, buildings in one.
    kinds = [
        "count"
        if "totalCount" in q and "edges" not in q
        else "slice"
        if "edges" in q
        else q[6:15]
        for q in api.queries
    ]
    assert kinds == ["count", "slice", "ArchiveRe", "ArchiveRe", "ArchiveBu"]
    assert report["run_requests"] == {"ads": 2, "buildings": 1, "count": 1, "slice": 1}
    run_file = tmp_path / "archive" / "graphql-search" / f"run-{c.run}.json"
    assert run_file.is_file()
    assert json.loads(run_file.read_text()) == report


def test_collect_on_existing_archive_leaves_legacy_tables_untouched_and_exports(
    tmp_path,
):
    archive = tmp_path / "archive"
    store = ArchiveStore(archive)
    g = store.new_generation("graphql-search")
    # Simulate an existing archive with policy tables and a custom cutoff above MIN_LISTING_ID.
    custom_cutoff = 1_300_002
    assert custom_cutoff > gs.MIN_LISTING_ID
    policy.setup(store, g, min_listing_id=custom_cutoff)
    store.close()

    api = make_api()
    c = make_collector(archive, api)
    assert c.cutoff == custom_cutoff
    report = c.collect()
    assert report["invocation"]["stopped"] is None
    assert_legacy_tables_empty(c.db)
    # 1300001 is above gs.MIN_LISTING_ID but below custom_cutoff, so only >= custom_cutoff are read.
    assert reads(api) == {1300003, 1300005, 1300007, 1300010}
    stored_ads = {
        r[0] for r in c.db.execute("SELECT listing_id FROM graphql_search_ads")
    }
    assert stored_ads == {1300003, 1300005, 1300007, 1300010}
    c.store.close()

    # End-to-end export reads the raw batch replies and produces Parquet tables cleanly.
    export_report = ge.Export(archive).run()
    out = archive / "export"
    assert (out / "manifest.ndjson").is_file()
    exported_ads = [
        row
        for path in sorted((out / "ads").glob("run-*/*.parquet"))
        for row in pq.read_table(path).to_pylist()
    ]
    exported_buildings = [
        row
        for path in sorted((out / "buildings").glob("run-*/*.parquet"))
        for row in pq.read_table(path).to_pylist()
    ]
    assert {r["listing_id"] for r in exported_ads if r["outcome"] == "record"} == {
        1300005,
        1300007,
        1300010,
    }
    assert {r["listing_id"] for r in exported_ads if r["outcome"] == "missing"} == {
        1300003
    }
    assert {
        r["building_id"] for r in exported_buildings if r["outcome"] == "record"
    } == {"17503", "17504"}
    assert export_report["ads"]["rows"] == len(exported_ads)
    assert export_report["buildings"]["rows"] == len(exported_buildings)


def test_resume_after_budget_matches_one_run(tmp_path):
    whole = make_collector(tmp_path / "whole", make_api(), workers=4)
    whole.collect()

    api = make_api()
    first = make_collector(tmp_path / "parts", api, max_requests=3)
    report = first.collect()
    assert report["invocation"]["stopped"].startswith("spent the budget")
    first.store.close()
    second = make_collector(tmp_path / "parts", api)
    assert second.run == first.run
    report = second.collect()
    assert report["invocation"]["stopped"] is None
    assert ads_state(second) == ads_state(whole)
    assert buildings_state(second) == buildings_state(whole)
    assert_legacy_tables_empty(second.db)
    # The resumed invocation reads only what the first one left.
    assert len(api.queries) == 5


def test_enumeration_splits_bands_down_to_bedrooms(tmp_path, monkeypatch):
    monkeypatch.setattr(gs, "CAP", 3)
    monkeypatch.setattr(gs, "EDGES", [0, 2000, 3000])
    monkeypatch.setattr(gs, "TOP_BEDS", 2)
    search = [(1300100 + i, 2500.0, 1.0, "ACTIVE") for i in range(3)]
    search += [(1300200, 2500.0, None, "ACTIVE"), (1300300, 1000.0, 0.0, "ACTIVE")]
    # Bedroom count 2 is the top band, so it holds the ad with 4 bedrooms.
    search += [(1300400, 2500.0, 4.0, "ACTIVE")]
    api = FakeAPI({}, {}, search)
    c = make_collector(tmp_path / "archive", api)
    c.enumerate()

    tree = c.tree()
    assert tree["total"] == 6 and not tree["pending"]
    assert sorted(tree["leaves"]) == [
        ((0, 2000, -1, -1, -1), 1),
        ((2500, 2500, 1, -1, -1), 3),
        ((2500, 2500, 2, -1, -1), 1),
    ]
    assert tree["gaps"] == [((2500, 2500, -1, -1, -1), 1)]
    hits = {r[0] for r in c.db.execute("SELECT listing_id FROM graphql_search_hits")}
    assert hits == {1300100, 1300101, 1300102, 1300300, 1300400}
    directions = {
        (r["lo"], r["direction"])
        for r in c.db.execute("SELECT * FROM graphql_search_slices")
    }
    assert directions == {(0, "ASCENDING"), (2500, "ASCENDING")}


def test_a_band_above_the_cap_splits_into_areas(tmp_path, monkeypatch):
    monkeypatch.setattr(gs, "CAP", 3)
    monkeypatch.setattr(gs, "EDGES", [0, 3000])
    monkeypatch.setattr(gs, "TOP_BEDS", 1)
    ids = list(range(1300100, 1300108))
    api = FakeAPI({}, {}, [(i, 2500.0, 1.0, "ACTIVE") for i in ids])
    # Three ads in area 103, two in 104, two in 105 and one in 106, outside the region.
    api.areas = dict(zip(ids, [103] * 3 + [104] * 2 + [105] * 2 + [106]))
    c = make_collector(tmp_path / "archive", api, areas=(103, 104, 105))
    c.enumerate()

    tree = c.tree()
    assert not tree["pending"] and not tree["truncated"]
    # The band of 7 splits into the region's areas.
    assert sorted(tree["leaves"]) == [
        ((2500, 2500, 1, 103, -1), 3),
        ((2500, 2500, 1, 104, -1), 2),
        ((2500, 2500, 1, 105, -1), 2),
    ]
    assert not tree["gaps"]
    hits = {r[0] for r in c.db.execute("SELECT listing_id FROM graphql_search_hits")}
    assert hits == set(ids[:7])
    slices = {
        (r["area"], r["direction"])
        for r in c.db.execute("SELECT * FROM graphql_search_slices")
    }
    assert slices == {(103, "ASCENDING"), (104, "ASCENDING"), (105, "ASCENDING")}


def test_a_band_too_full_for_its_area_splits_into_map_boxes(tmp_path, monkeypatch):
    monkeypatch.setattr(gs, "CAP", 3)
    monkeypatch.setattr(gs, "EDGES", [0, 3000])
    monkeypatch.setattr(gs, "TOP_BEDS", 1)
    ids = list(range(1300100, 1300110))
    api = FakeAPI({}, {}, [(i, 2500.0, 1.0, "ACTIVE") for i in ids])
    # Three ads in a building in Chelsea, three on the Upper West Side, two on the Upper
    # East Side, one in Boston and one with no place.
    chelsea, west, east, boston = (
        (40_745_000, -74_001_000),
        (40_787_000, -73_975_000),
        (40_773_000, -73_957_000),
        (42_360_000, -71_058_000),
    )
    api.places = dict(zip(ids, [chelsea] * 3 + [west] * 3 + [east] * 2 + [boston]))
    c = make_collector(tmp_path / "archive", api)
    c.enumerate()

    tree = c.tree()
    assert not tree["pending"] and not tree["truncated"]
    # The band of 10 splits into the four boxes around New York, and a box holding more
    # than 3 ads into smaller and smaller boxes. The ad in Boston and the ad with no place
    # fall outside the four boxes.
    assert tree["gaps"] == [((2500, 2500, 1, -1, -1), 2)]
    boxes = c.db.execute("SELECT box FROM graphql_search_counts WHERE box != -1")
    assert min(r[0].bit_length() - 1 for r in boxes) == gs.ROOT_DEPTH
    assert sorted(t for _, t in tree["leaves"]) == [2, 3, 3]
    for node, total in tree["leaves"]:
        south, north, west_edge, east_edge = gs.box_edges(node[4])
        inside = [
            p
            for p in api.places.values()
            if south <= p[0] <= north and west_edge <= p[1] <= east_edge
        ]
        assert len(inside) == total
    hits = {r[0] for r in c.db.execute("SELECT listing_id FROM graphql_search_hits")}
    assert hits == set(ids[:8])


def test_id_reads_pack_into_requests_by_their_ads(tmp_path, monkeypatch):
    monkeypatch.setattr(gs, "CAP", 3)
    monkeypatch.setattr(gs, "EDGES", [0, 1000, 2000, 3000, 4000, 5000])
    monkeypatch.setattr(gs, "SLICE_IDS_PER_REQUEST", 6)
    # Price bands holding 3, 3, 2, 1 and 1 ads.
    prices = [500] * 3 + [1500] * 3 + [2500] * 2 + [3500, 4500]
    search = [(1300100 + i, float(p), 1.0, "ACTIVE") for i, p in enumerate(prices)]
    api = FakeAPI({}, {}, search)
    c = make_collector(tmp_path / "archive", api)
    c.enumerate()

    sliced = [q for q in api.queries if "perPage: 3," in q]
    # The two full bands go first, then the three small bands share a request.
    assert [q.count("searchRentals") for q in sliced] == [2, 3]
    hits = {r[0] for r in c.db.execute("SELECT listing_id FROM graphql_search_hits")}
    assert hits == {r[0] for r in search}


def old_split(monkeypatch, *columns):
    """Split bands as the collector did before it split them by these band columns.

    Give back the new split.
    """
    split = gs.children
    at = [{"area": 3, "box": 4}[c] for c in columns]
    monkeypatch.setattr(
        gs,
        "children",
        lambda node, areas: [
            k for k in split(node, areas) if all(k[i] == -1 for i in at)
        ],
    )
    return split


def drop_band_columns(c, *dropped):
    """Turn the band tables back into their form from before the dropped columns."""
    with c.store._tx():
        for table in gs.BAND_TABLES:
            columns = [
                r[1]
                for r in c.db.execute(f"PRAGMA table_info({table})")
                if r[1] not in dropped
            ]
            key = ", ".join(k for k in columns if k not in ("total", "ids"))
            listed = ", ".join(columns)
            c.db.execute(f"CREATE TABLE kept AS SELECT {listed} FROM {table}")
            c.db.execute(f"DROP TABLE {table}")
            c.db.execute(f"CREATE TABLE {table}({listed}, PRIMARY KEY({key}))")
            c.db.execute(f"INSERT INTO {table} SELECT * FROM kept")
            c.db.execute("DROP TABLE kept")


def test_reopen_splits_a_finished_runs_truncated_band_in_an_old_archive(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(gs, "CAP", 3)
    monkeypatch.setattr(gs, "EDGES", [0, 3000])
    monkeypatch.setattr(gs, "TOP_BEDS", 1)
    ids = list(range(1300100, 1300108))
    ads = {str(i): record(i, f"{i - 1300000}a", "ACTIVE", 2500, 1, [i], i) for i in ids}
    api = FakeAPI(ads, world()[1], [(i, 2500.0, 1.0, "ACTIVE") for i in ids])
    api.areas = dict(zip(ids, [105] * 3 + [106] * 3 + [107] * 2))
    archive = tmp_path / "archive"
    split = old_split(monkeypatch, "area", "box")
    first = make_collector(archive, api, areas=(105, 106, 107))
    report = first.collect()
    assert report["enumeration"]["truncated"] == [((2500, 2500, 1, -1, -1), 8)]
    # The three oldest and three newest ads of the band.
    assert reads(api) == set(ids) - {1300103, 1300104}
    drop_band_columns(first, "area", "box")
    counts = first.db.execute("SELECT count(*) FROM graphql_search_counts").fetchone()
    first.store.close()

    monkeypatch.setattr(gs, "children", split)
    api.queries.clear()
    again = make_collector(archive, api, areas=(105, 106, 107), reopen=True)
    assert again.run == first.run
    unfinished = again.db.execute(
        "SELECT finished FROM graphql_search_runs WHERE id=?", (again.run,)
    ).fetchone()[0]
    assert unfinished is None
    schema = again.db.execute("SELECT * FROM sqlite_master").fetchall()
    again._add_band_columns()
    assert again.db.execute("SELECT * FROM sqlite_master").fetchall() == schema
    old = again.db.execute(
        "SELECT count(*) FROM graphql_search_counts WHERE area=-1 AND box=-1"
    ).fetchone()
    assert old[0] == counts[0]
    report = again.collect()
    assert report["invocation"]["stopped"] is None
    assert not report["enumeration"]["truncated"]
    # A request counts the three areas, and the rest of the tree keeps its counts.
    counted = [q for q in api.queries if "perPage: 1," in q]
    assert len(counted) == 1
    assert all(f"areas: [{a}]" in counted[0] for a in (105, 106, 107))
    # The ID reads go to the three areas, each from one end.
    sliced = [q for q in api.queries if "perPage: 3," in q]
    assert len(sliced) == 1 and sliced[0].count("searchRentals") == 3
    assert "DESCENDING" not in sliced[0]
    assert all(f"areas: [{a}]" in sliced[0] for a in (105, 106, 107))
    assert reads(api) == {1300103, 1300104}
    saved = {
        r[0]
        for r in again.db.execute(
            "SELECT listing_id FROM graphql_search_ads WHERE response_id IS NOT NULL"
        )
    }
    assert set(ids) <= saved
    assert_legacy_tables_empty(again.db)
    finished = again.db.execute(
        "SELECT finished FROM graphql_search_runs WHERE id=?", (again.run,)
    ).fetchone()[0]
    assert finished is not None


def test_reopen_splits_a_finished_runs_truncated_area_band_into_boxes(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(gs, "CAP", 3)
    monkeypatch.setattr(gs, "EDGES", [0, 3000])
    monkeypatch.setattr(gs, "TOP_BEDS", 1)
    ids = list(range(1300100, 1300109))
    ads = {str(i): record(i, f"{i - 1300000}a", "ACTIVE", 2500, 1, [i], i) for i in ids}
    api = FakeAPI(ads, world()[1], [(i, 2500.0, 1.0, "ACTIVE") for i in ids])
    api.areas = {i: 105 for i in ids}
    # Three ads in a building on the Upper West Side, three on the Upper East Side and
    # three in Chelsea.
    places = [
        (40_787_000, -73_975_000),
        (40_773_000, -73_957_000),
        (40_745_000, -74_001_000),
    ]
    api.places = {i: places[(i - 1300100) // 3] for i in ids}
    archive = tmp_path / "archive"
    split = old_split(monkeypatch, "box")
    first = make_collector(archive, api, areas=(103, 105))
    report = first.collect()
    assert report["enumeration"]["truncated"] == [((2500, 2500, 1, 105, -1), 9)]
    middle = {1300103, 1300104, 1300105}
    assert reads(api) == set(ids) - middle
    drop_band_columns(first, "box")
    first.store.close()

    monkeypatch.setattr(gs, "children", split)
    api.queries.clear()
    again = make_collector(archive, api, areas=(103, 105), reopen=True)
    assert again.run == first.run
    report = again.collect()
    assert report["invocation"]["stopped"] is None
    assert not report["enumeration"]["truncated"]
    assert sorted(t for _, t in again.tree()["leaves"]) == [3, 3, 3]
    # Every count of the reopened run is of a box in the area's band.
    counted = [q for q in api.queries if "perPage: 1," in q]
    assert counted and all("areas: [105]" in q and "boundingBox" in q for q in counted)
    assert reads(api) == middle


def test_failed_batches_split_and_single_ads_give_up(tmp_path):
    def fail(query):
        if "rentalsByListingIds" in query and "1300007" in query:
            return oxylabs("{}", status=400)

    api = make_api(fail=fail)
    c = make_collector(tmp_path / "archive", api)
    report = c.collect()

    assert report["invocation"]["stopped"] is None
    ad = c.db.execute(
        "SELECT * FROM graphql_search_ads WHERE listing_id=1300007"
    ).fetchone()
    assert ad["response_id"] is None
    tries = [q for q in api.queries if "rentalsByListingIds" in q and "1300007" in q]
    # The batch of four, its half, then three tries of the ad alone.
    assert len(tries) == 5
    errors = [
        r["error"]
        for r in c.db.execute("SELECT error FROM graphql_search_calls WHERE kind='ads'")
    ]
    assert errors.count("StreetEasy HTTP 400") == 5
    saved = {
        r["listing_id"]: r["response_id"]
        for r in c.db.execute("SELECT listing_id, response_id FROM graphql_search_ads")
    }
    assert saved[1300001] is not None and saved[1300005] is not None
    assert saved[1300007] is None


def test_six_failures_in_a_row_stop_the_run(tmp_path):
    api = make_api(fail=lambda query: oxylabs("{}", status=500))
    c = make_collector(tmp_path / "archive", api)
    report = c.collect()
    assert report["invocation"]["stopped"] == "6 requests in a row failed"
    assert len(api.queries) == gs.FAILURES_IN_A_ROW
    assert (
        c.db.execute("SELECT finished FROM graphql_search_runs").fetchone()[0] is None
    )


def client(post, max_requests=10, rate=64, *, still=False):
    """A client on a clock that moves only when it sleeps, or never when `still` is set."""
    sleeps = []
    c = Client(
        max_requests,
        rate,
        post=post,
        credentials=lambda: ("user", "secret"),
        clock=lambda: 0.0 if still else sum(sleeps),
        sleep=sleeps.append,
    )
    return c, sleeps


def sequence(*responses):
    responses = list(responses)

    def post(url, **kw):
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return post


def test_client_stops_on_refusals_and_challenges():
    for response in (
        FakeResponse(401),
        FakeResponse(402),
        oxylabs("{}", status=403),
        oxylabs("{}", status=429),
        oxylabs("<html><title>Just a moment...</title></html>"),
    ):
        c, _ = client(sequence(response))
        with pytest.raises(Stop):
            c.get(gs.API_HOST + "?query=x")


def test_client_retries_failed_posts_and_reports_failures():
    c, sleeps = client(
        sequence(
            FakeResponse(500),
            FakeResponse(429, headers={"Retry-After": "7"}),
            oxylabs('{"data": {}}'),
        )
    )
    reply = c.get(gs.API_HOST + "?query=x")
    assert reply.ok and reply.attempts == 3 and reply.body == b'{"data": {}}'
    assert sleeps == [5, 7.0] and c.calls == 3

    c, sleeps = client(sequence(requests.ConnectionError(), oxylabs("[]")))
    assert c.get(gs.API_HOST + "?query=x").ok and sleeps == [5]

    c, _ = client(sequence(FakeResponse(503), FakeResponse(503), FakeResponse(503)))
    reply = c.get(gs.API_HOST + "?query=x")
    assert not reply.ok and reply.error == "Oxylabs HTTP 503" and c.calls == 3

    empty = FakeResponse(200, {"results": [{"status_code": None}]})
    c, sleeps = client(sequence(empty, empty, oxylabs("[]")))
    reply = c.get(gs.API_HOST + "?query=x")
    assert reply.ok and reply.attempts == 3 and sleeps == [5, 10] and c.calls == 3

    c, _ = client(sequence(empty, oxylabs("{}", status=429)))
    with pytest.raises(Stop):
        c.get(gs.API_HOST + "?query=x")

    c, _ = client(sequence(*[FakeResponse(200, {"results": []})] * 3))
    reply = c.get(gs.API_HOST + "?query=x")
    assert not reply.ok and "one result" in reply.error and c.calls == 3
    assert reply.api_status == 200 and reply.attempts == 3

    c, _ = client(sequence(oxylabs("{}", status=400)))
    reply = c.get(gs.API_HOST + "?query=x")
    assert not reply.ok and reply.status == 400 and reply.error == "StreetEasy HTTP 400"


def test_client_spaces_requests_and_keeps_to_its_budget():
    c, sleeps = client(
        lambda url, **kw: oxylabs("{}"), max_requests=3, rate=30, still=True
    )
    for _ in range(3):
        c.get(gs.API_HOST + "?query=x")
    assert sleeps == [2.0, 4.0]
    with pytest.raises(Budget):
        c.get(gs.API_HOST + "?query=x")
    for rate in (0, 64.5, 100):
        with pytest.raises(ValueError):
            client(lambda url, **kw: None, rate=rate)


def test_topup_run_rereads_live_ads_and_finds_new_ones(tmp_path):
    api = make_api()
    c = make_collector(tmp_path / "archive", api)
    c.collect()
    before_12b = c.db.execute(
        "SELECT response_id, record_sha256, read FROM graphql_search_ads WHERE listing_id=1300005"
    ).fetchone()
    rented_read = c.db.execute(
        "SELECT read FROM graphql_search_ads WHERE listing_id=1300001"
    ).fetchone()[0]
    c.store.close()

    # Unit 4a is let again under a new ad, and its old ad is rented.
    api.ads["1300020"] = record(
        1300020, "4a", "ACTIVE", 2700, 0, [1300020, 1300007], 1300020
    )
    api.ads["1300007"] = record(
        1300007, "4a", "RENTED", 2500, 0, [1300020, 1300007], 1300020
    )
    api.search = search_rows(api.ads, [1300001, 1300005, 1300007, 1300010, 1300020])
    api.queries.clear()
    topup = make_collector(tmp_path / "archive", api, active_only=True, new_run=True)
    report = topup.collect()

    assert (
        report["invocation"]["stopped"] is None and report["enumeration"]["hits"] == 3
    )
    reads = [q for q in api.queries if "rentalsByListingIds" in q]
    read_ids = {int(i) for q in reads for i in re.findall(r"\d{7}", q)}
    assert read_ids == {1300005, 1300007, 1300010, 1300020}
    # The unchanged ACTIVE ad is re-read into a new response while keeping its record hash.
    after_12b = topup.db.execute(
        "SELECT response_id, record_sha256, read FROM graphql_search_ads WHERE listing_id=1300005"
    ).fetchone()
    assert after_12b["response_id"] > before_12b["response_id"]
    assert after_12b["record_sha256"] == before_12b["record_sha256"]
    assert after_12b["read"] > before_12b["read"]
    # The new ad is saved and the old one updates to RENTED with latest_id pointing to it.
    ad_4a_new = topup.db.execute(
        "SELECT status, latest_id FROM graphql_search_ads WHERE listing_id=1300020"
    ).fetchone()
    assert tuple(ad_4a_new) == ("ACTIVE", 1300020)
    ad_4a_old = topup.db.execute(
        "SELECT status, latest_id FROM graphql_search_ads WHERE listing_id=1300007"
    ).fetchone()
    assert tuple(ad_4a_old) == ("RENTED", 1300020)
    assert (
        topup.db.execute(
            "SELECT read FROM graphql_search_ads WHERE listing_id=1300001"
        ).fetchone()[0]
        == rented_read
    )
    assert_legacy_tables_empty(topup.db)


def test_two_regions_share_one_client_and_take_turns_writing(tmp_path):
    """Two regions reading one archive at once make one client's requests and their writes
    take the archive transaction lock in turn."""
    api = make_api()
    lock = threading.RLock()
    client = Client(
        100,
        64,
        post=api,
        credentials=lambda: ("user", "secret"),
        sleep=lambda s: None,
    )

    def run(region):
        with lock:
            store = ArchiveStore(tmp_path / "archive")
            gs._serialize(store, lock)
            try:
                collector = Collector(store, client, region, [103])
            except BaseException:
                store.close()
                raise
        try:
            return collector.collect()
        finally:
            store.close()

    with ThreadPoolExecutor(2) as pool:
        reports = list(pool.map(run, ["one", "two"]))
    assert [report["region"] for report in reports] == ["one", "two"]
    assert len({report["generation"] for report in reports}) == 1
    assert all(report["invocation"]["stopped"] is None for report in reports)
    # The client counted every request of both regions.
    assert client.calls == sum(
        sum(report["run_requests"].values()) for report in reports
    )
    store = ArchiveStore(tmp_path / "archive")
    try:
        regions = {
            row[0]
            for row in store.db.execute(
                "SELECT DISTINCT region FROM graphql_search_members"
            )
        }
        assert regions == {"one", "two"}
        runs = store.db.execute("SELECT count(*) FROM graphql_search_runs").fetchone()[
            0
        ]
        assert runs == 2
    finally:
        store.close()


def test_the_draft_fields_backfill_from_the_export(tmp_path):
    """A DRAFT row from before the new columns gets its ever-active mark and updated time
    from the export's stored record, once."""
    api = make_api()
    root = tmp_path / "archive"
    first = make_collector(root, api)
    first.collect()
    sha = first.db.execute(
        "SELECT record_sha256 FROM graphql_search_ads WHERE listing_id=1300001"
    ).fetchone()[0]
    with first.store._tx():
        first.db.execute(
            """UPDATE graphql_search_ads SET status='DRAFT', ever_active=NULL, updated=NULL
            WHERE listing_id=1300001"""
        )
        first.db.execute(
            "DELETE FROM metadata WHERE key LIKE 'draft_fields_backfill:%'"
        )
    first.store.close()

    record = dict(api.ads["1300001"], status="DRAFT")
    record["updatedAt"] = "2026-01-01T00:00:00Z"
    record["statusChanges"] = [{"changedAt": "2026-01-01T00:00:00Z", "status": "DRAFT"}]
    folder = root / "export" / "ads" / "run-0001"
    folder.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "listing_id": [1300001],
                "outcome": ["record"],
                "record_sha256": [sha],
                "record": [json.dumps(record)],
            }
        ),
        folder / "responses-0000001-0000001.parquet",
    )
    second = make_collector(root, api)
    try:
        row = second.db.execute(
            "SELECT ever_active, updated FROM graphql_search_ads WHERE listing_id=1300001"
        ).fetchone()
        assert row["ever_active"] == 0
        assert row["updated"] == datetime(2026, 1, 1, tzinfo=UTC).timestamp()
    finally:
        second.store.close()


def test_topup_leaves_a_stale_draft_ad_alone(tmp_path):
    """A DRAFT ad that has never been ACTIVE and has not changed in 30 days is not re-read,
    while a fresh DRAFT and a DRAFT that was ACTIVE before still are."""
    api = make_api()
    now = datetime.now(UTC)

    def draft(ad, days, statuses=("DRAFT",)):
        stamp = (now - timedelta(days=days)).isoformat()
        ad_record = record(ad, "10a", "DRAFT", 2200, 1, [ad], ad)
        ad_record["updatedAt"] = stamp
        ad_record["statusChanges"] = [
            {"changedAt": stamp, "status": status} for status in statuses
        ]
        return ad_record

    stale, fresh, revived = 1300030, 1300031, 1300032
    api.ads[str(stale)] = draft(stale, 90)
    api.ads[str(fresh)] = draft(fresh, 2)
    api.ads[str(revived)] = draft(revived, 90, ("DRAFT", "ACTIVE", "DRAFT"))
    api.search = search_rows(api.ads, [int(a) for a in api.ads])
    first = make_collector(tmp_path / "archive", api)
    first.collect()
    assert {
        r["status"]
        for r in first.db.execute(
            "SELECT status FROM graphql_search_ads WHERE listing_id>=?",
            (stale,),
        )
    } == {"DRAFT"}
    first.store.close()

    # The top-up's search finds only the ACTIVE ads; the three DRAFTs are re-read from the
    # region unless they are stale.
    api.search = search_rows(
        api.ads, [int(a) for a in api.ads if api.ads[a]["status"] == "ACTIVE"]
    )
    api.queries.clear()
    topup = make_collector(tmp_path / "archive", api, active_only=True, new_run=True)
    topup.collect()
    read_ids = reads(api)
    assert stale not in read_ids
    assert fresh in read_ids and revived in read_ids


def test_an_ad_gone_from_the_api_keeps_its_last_record(tmp_path):
    api = make_api()
    first = make_collector(tmp_path / "archive", api, active_only=True)
    first.collect()
    first.store.close()

    # Ad 1300007 drops out of the search and the API answers its read with no record.
    del api.ads["1300007"]
    api.search = search_rows(api.ads, [1300001, 1300005, 1300010])
    api.queries.clear()
    topup = make_collector(tmp_path / "archive", api, active_only=True, new_run=True)
    topup.collect()
    assert 1300007 in reads(api)
    (status,) = topup.db.execute(
        "SELECT status FROM graphql_search_ads WHERE listing_id=1300007"
    ).fetchone()
    assert status == "ACTIVE"


def test_regions_share_an_archive_and_read_only_their_own_ads(tmp_path):
    api = make_api()
    # Unit 9d's latest ad, 1300012, is missing from the search, and ad 1300003 is in the
    # search with no record in the API.
    api.ads["1300011"] = record(
        1300011, "9d", "RENTED", 3100, 1, [1300012, 1300011], 1300012
    )
    api.ads["1300012"] = record(
        1300012, "9d", "ACTIVE", 3300, 1, [1300012, 1300011], 1300012
    )
    api.search += [(1300003, 3950, 1, "RENTED"), (1300011, 3100, 1, "RENTED")]
    api.areas = {
        1300001: 103,
        1300003: 103,
        1300005: 103,
        1300010: 103,
        1300011: 103,
        1300007: 104,
    }
    archive = tmp_path / "archive"
    plain = {"region": "plain", "areas": (103,), "follow_history": False}
    full = {"region": "full", "areas": (104,), "follow_history": True}

    # The plain region's run spends its three requests on the search and its ads.
    first = make_collector(archive, api, max_requests=3, **plain)
    assert first.collect()["invocation"]["stopped"] is not None
    assert reads(api) == {1300001, 1300003, 1300005, 1300010, 1300011}
    first.store.close()

    # A history region's run leaves the plain region's units, latest ads, histories, missing
    # ads and building 17504 to the plain region, though all of them are unread.
    api.queries.clear()
    second = make_collector(archive, api, **full)
    assert second.collect()["invocation"]["stopped"] is None
    assert second.generation == first.generation
    assert reads(api) == {1300007}
    assert reads(api, "buildingsByIds") == {17503}
    second.store.close()

    api.queries.clear()
    resumed = make_collector(archive, api, **plain)
    report = resumed.collect()
    assert resumed.run == first.run and report["invocation"]["stopped"] is None
    assert reads(api) == {1300003, 1300012}
    assert reads(api, "buildingsByIds") == {17504}
    assert "write" not in report
    resumed.store.close()

    # Each top-up run re-reads its own region's live ads.
    for region, live in ((full, {1300007}), (plain, {1300005, 1300010, 1300012})):
        api.queries.clear()
        topup = make_collector(archive, api, active_only=True, new_run=True, **region)
        topup.collect()
        assert reads(api) == live
        topup.store.close()


def test_an_archive_without_members_gives_each_ad_its_last_run_region(tmp_path):
    api = make_api()
    c = make_collector(tmp_path / "archive", api)
    c.collect()
    members = c.db.execute(
        "SELECT * FROM graphql_search_members ORDER BY listing_id"
    ).fetchall()
    assert members and {m["region"] for m in members} == {"test"}
    with c.store._tx():
        c.db.execute("DELETE FROM graphql_search_members")
    c.store.close()

    again = make_collector(tmp_path / "archive", api)
    assert [
        tuple(m)
        for m in again.db.execute(
            "SELECT * FROM graphql_search_members ORDER BY listing_id"
        )
    ] == [tuple(m) for m in members]


def test_a_topup_run_of_another_region_leaves_a_backfill_its_ads(tmp_path):
    api = make_api()
    # Unit 4a has an older ad, 1300004, missing from the search.
    api.ads["1300007"] = record(
        1300007, "4a", "ACTIVE", 2500, 0, [1300007, 1300004], 1300007
    )
    api.ads["1300004"] = record(
        1300004, "4a", "RENTED", 2400, 0, [1300007, 1300004], 1300007
    )
    archive = tmp_path / "archive"
    history = {"region": "history", "areas": (103,), "follow_history": True}

    # The backfill stops after its first ad read, before it follows the units' histories.
    first = make_collector(archive, api, max_requests=3, **history)
    assert first.collect()["invocation"]["stopped"] is not None
    first.store.close()

    # A top-up run of a region over a parent area re-reads the backfill's ACTIVE ads.
    api.queries.clear()
    parent = make_collector(
        archive,
        api,
        region="parent",
        areas=(116,),
        active_only=True,
        follow_history=False,
    )
    parent.collect()
    assert reads(api) == {1300005, 1300007, 1300010}
    parent.store.close()

    # The resumed backfill still follows the histories of units 12b and 4a.
    api.queries.clear()
    resumed = make_collector(archive, api, **history)
    report = resumed.collect()
    assert resumed.run == first.run and report["invocation"]["stopped"] is None
    assert reads(api) == {1300003, 1300004}


def test_batches_fit_in_the_url(tmp_path, monkeypatch):
    c = make_collector(tmp_path / "archive", make_api())
    from collections import deque

    queue = deque(range(1_300_000, 1_300_600))
    job = c._take("ads", queue, gs.MAX_BATCH)
    assert len(job.items) == 500 and len(job.url) <= gs.MAX_URL and len(queue) == 100
    assert len(job.fields) == 5
    job = c._take("buildings", deque(str(i) for i in range(17000, 17300)), 250)
    assert len(job.items) == 250 and len(job.fields) == 5
    job = c._take(
        "count", deque([gs.FULL, *gs.children(gs.FULL, [103])]), gs.COUNTS_PER_REQUEST
    )
    assert len(job.items) == 16

    limit = len(c._job("ads", list(range(1_300_000, 1_300_010))).url)
    monkeypatch.setattr(gs, "MAX_URL", limit)
    queue = deque(range(1_300_000, 1_300_600))
    job = c._take("ads", queue, gs.MAX_BATCH)
    assert 1 <= len(job.items) <= 10 and len(queue) == 600 - len(job.items)
    monkeypatch.setattr(gs, "MAX_URL", 10)
    with pytest.raises(ValueError):
        c._take("ads", deque([1_300_000]), 1)


def test_ad_batches_follow_response_size(tmp_path):
    c = make_collector(tmp_path / "archive", make_api())
    assert c._ad_batch() == 150
    with c.store._tx():
        c.db.execute(
            "INSERT INTO graphql_search_responses(kind, entries, bytes) VALUES('ads', 100, 600000)"
        )
    assert c._ad_batch() == 500
    with c.store._tx():
        c.db.execute(
            "INSERT INTO graphql_search_responses(kind, entries, bytes) VALUES('ads', 1, 90000000)"
        )
    assert c._ad_batch() == 3


def test_a_timed_out_read_makes_later_reads_smaller(tmp_path):
    from collections import deque

    c = make_collector(tmp_path / "archive", make_api())
    with c.store._tx():
        c.db.execute(
            "INSERT INTO graphql_search_responses(kind, entries, bytes) VALUES('ads', 100, 600000)"
        )
    assert c._ad_batch() == 500
    c.retry = deque()
    job = c._job("ads", list(range(1_300_000, 1_300_400)))
    other = gs.Reply(True, 200, b'{"data": null}', {}, 0.0, 1, 200)
    assert c._handle(job, other) is False
    assert c._ad_batch() == 500
    data = {f"a{i}": None for i in range(4)}
    error = {"message": "Your request has been timed out"}
    error["extensions"] = {"code": "GATEWAY_TIMEOUT", "service": "listing"}
    body = json.dumps({"data": data, "errors": [error]}).encode()
    timed_out = gs.Reply(True, 200, body, {}, 0.0, 1, 200)
    assert c._handle(job, timed_out) is False
    assert c._ad_batch() == 300
    assert [len(j.items) for j in c.retry] == [200, 200, 200, 200]
    for job in list(c.retry):
        c._handle(job, timed_out)
    assert c._ad_batch() == 300
    c._handle(c._job("ads", list(range(1_300_000, 1_300_500))), timed_out)
    assert c._ad_batch() == 300
    c._handle(c._job("ads", [1_300_000]), timed_out)
    assert c._ad_batch() == 300
    for size in (300, 225, 168, 126, 100, 100):
        c._handle(c._job("ads", list(range(1_300_000, 1_300_000 + size))), timed_out)
    assert c._ad_batch() == 100

    c = make_collector(tmp_path / "other", make_api())
    with c.store._tx():
        c.db.execute(
            "INSERT INTO graphql_search_responses(kind, entries, bytes) VALUES('ads', 100, 840000)"
        )
    assert c._ad_batch() == 357
    c.retry = deque()
    c._handle(c._job("ads", list(range(1_300_000, 1_300_357))), timed_out)
    assert c._ad_batch() == 267


def test_search_fields_and_bands(monkeypatch):
    assert gs.search_field(
        "c0",
        [103, 104],
        (2001, 2500, 1, -1, -1),
        ids=True,
        direction="DESCENDING",
        active_only=True,
    ) == (
        "c0: searchRentals(input: {sorting: {attribute: LISTED_AT, direction: DESCENDING}, "
        "adStrategy: NONE, filters: {areas: [103, 104], price: {lowerBound: 2001, "
        "upperBound: 2500}, bedrooms: {lowerBound: 1, upperBound: 1}, rentalStatus: ACTIVE}, "
        "perPage: 1000, page: 1}) { totalCount edges { ... on OrganicRentalEdge { node { id } } } }"
    )
    assert gs.search_field("c1", [103], gs.FULL).endswith(
        "perPage: 1, page: 1}) { totalCount }"
    )
    assert "filters: {areas: [137], price:" in gs.search_field(
        "c2", [135, 139], (2500, 2500, 1, 137, -1)
    )
    assert gs.search_field("c3", [135, 139], (2500, 2500, 1, 137, 6)).startswith(
        "c3: searchRentals(input: {sorting: {attribute: LISTED_AT, direction: ASCENDING}, "
        "adStrategy: NONE, filters: {areas: [137], price: {lowerBound: 2500, upperBound: "
        "2500}, bedrooms: {lowerBound: 1, upperBound: 1}, boundingBox: {topLeft: {latitude: "
        "90.000000, longitude: -180.000000}, bottomRight: {latitude: 0.000000, longitude: "
        "0.000000}}}, perPage: 1, page: 1})"
    )
    bands = gs.children(gs.FULL, [103])
    assert bands[0] == (0, 1500, -1, -1, -1) and bands[1] == (1501, 2000, -1, -1, -1)
    assert bands[-1] == (25001, 10**8, -1, -1, -1)
    assert gs.children((2001, 2500, -1, -1, -1), [103]) == [
        (2001, 2250, -1, -1, -1),
        (2251, 2500, -1, -1, -1),
    ]
    assert gs.children((2500, 2500, -1, -1, -1), [103]) == [
        (2500, 2500, b, -1, -1) for b in range(9)
    ]
    # The top bedroom band has no upper bound.
    assert "bedrooms: {lowerBound: 8}}, perPage" in gs.search_field(
        "c4", [103], (2500, 2500, 8, -1, -1)
    )
    assert gs.children((2500, 2500, 3, -1, -1), [103, 104]) == [
        (2500, 2500, 3, 103, -1),
        (2500, 2500, 3, 104, -1),
    ]
    # A band in a region with a single area, or an area band, splits into the four boxes
    # around New York, and a box into its halves.
    assert gs.children((2500, 2500, 3, -1, -1), [103]) == [
        (2500, 2500, 3, -1, b) for b in gs.ROOTS
    ]
    assert gs.children((2500, 2500, 3, 155, -1), [135, 139, 155]) == [
        (2500, 2500, 3, 155, b) for b in gs.ROOTS
    ]
    assert gs.ROOTS == [420638, 420639, 420660, 420661]
    edges = [gs.box_edges(b) for b in gs.ROOTS]
    assert edges[0] == (40_429_687, 40_781_250, -74_531_250, -73_828_125)
    assert edges[3] == (40_781_250, 41_132_812, -73_828_125, -73_125_000)
    south, north, west, east = gs.NEW_YORK
    assert min(e[0] for e in edges) < south and max(e[1] for e in edges) > north
    assert min(e[2] for e in edges) < west and max(e[3] for e in edges) > east
    assert gs.children((2500, 2500, 3, 155, 6), [135, 139, 155]) == [
        (2500, 2500, 3, 155, 12),
        (2500, 2500, 3, 155, 13),
    ]
    assert gs.box_edges(1) == gs.WORLD
    assert gs.box_edges(2) == (-90_000_000, 0, -180_000_000, 180_000_000)
    assert gs.box_edges(6) == (0, 90_000_000, -180_000_000, 0)
    assert gs.box_edges(13) == (45_000_000, 90_000_000, -180_000_000, 0)
    # On a map two microdegrees across, box 4 is a microdegree across and stays whole.
    monkeypatch.setattr(gs, "WORLD", (0, 2, 0, 2))
    assert gs.box_edges(4) == (0, 1, 0, 1)
    assert gs.children((2500, 2500, 3, 155, 2), [155]) == [
        (2500, 2500, 3, 155, 4),
        (2500, 2500, 3, 155, 5),
    ]
    assert gs.children((2500, 2500, 3, 155, 4), [155]) == []
