"""Exercise the public rental card parsers and compare against a tiny raw export."""

import csv
import json
import os
from datetime import UTC, datetime
from decimal import Decimal

import duckdb
import httpx
import pytest
from typer.testing import CliRunner

from apartments import broker_rentals as brokers
from apartments.broker_coverage import building, compare, unit
from apartments.cli import app

MNS = b"""
<div class="listings_card" id="12" data-address="1057  Atlantic AVE"
     data-hood="Bedford-Stuyvesant" whole="House Brooklyn 11238 1057 Atlantic AVE"
     price="3406.50" bed="1.5" bath="1" sq="710">
<a href="https://www.mns.com/details/12/rental/_/_"></a>
<div class="list_bar_info"><h3>Bedford-Stuyvesant</h3>
<h3>1057 Atlantic AVE, PH03</h3></div></div>
"""
EXR = b"""
<div id="listings-cards-abc"><span>1 Month Free</span>
<a href="/listings/studio-in-chelsea/abc">
<div>525 W 28th St ##441</div>
<span>$4,423</span><span>per month</span>
<span>Studio</span><span>1 Bath</span><h3>Chelsea, Manhattan</h3>
</a></div>
"""
NEXT = b'<a href="/listings/rentals?page=2"><span>Next</span></a>'
NOW = datetime(2026, 12, 12, 15, tzinfo=UTC)


def test_mns_zip_even_without_borough_in_url():
    rows, skipped, more = brokers.parse_page("mns", MNS, NOW.isoformat(), 1)
    assert not more and not skipped
    (row,) = rows
    assert row.borough == "Brooklyn" and row.unit == "PH03"
    assert row.bedrooms == 1.5 and row.square_feet == 710
    assert row.advertised_rent == Decimal("3406.50")


def test_exr_cards_and_exclusions():
    html = (
        EXR
        + EXR.replace(b"441", b"Hold")
        + EXR.replace(b"441", b"Front commercial")
        + EXR.replace(b"Manhattan", b"Long Beach")
        + NEXT
    )
    rows, skipped, more = brokers.parse_page("exr", html, NOW.isoformat(), 1)
    (row,) = rows
    assert more and skipped == 3
    assert (row.unit, row.bedrooms, row.bathrooms, row.advertised_rent) == (
        "441",
        0,
        1,
        4423,
    )
    assert row.concession == "1 Month Free"
    assert row.url == brokers.EXR + "/listings/studio-in-chelsea/abc"


@pytest.mark.parametrize(
    "html",
    [
        b"<p>Verify you are human</p>",
        EXR.replace(b"$4,423", b"Call"),
        EXR + NEXT.replace(b"page=2", b"page=1"),
    ],
)
def test_unexpected_pages_fail_loudly(html):
    with pytest.raises(ValueError):
        brokers.parse_page("exr", html, NOW.isoformat(), 1)


def test_pagination_replay_and_limits(tmp_path, monkeypatch):
    calls = []

    def fetch(self, url):
        calls.append(url)
        body = EXR + NEXT if len(calls) == 1 else EXR + EXR.replace(b"abc", b"def")
        return httpx.Response(200, content=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.Client, "get", fetch)
    monkeypatch.setattr(brokers.time, "sleep", lambda _: None)
    snapshot = tmp_path / "run"
    result = CliRunner().invoke(
        app, ["collect-brokers", str(snapshot), "--source", "exr"]
    )
    assert result.exit_code == 0, result.output
    assert calls == [brokers.URLS["exr"], brokers.URLS["exr"] + "?page=2"]
    info = json.loads(result.output)["exr"]
    assert info["listings"] == 2 and info["duplicates"] == 1 and not info["truncated"]
    assert brokers.collect(tmp_path / "one", ["exr"], 1, replay=snapshot)["exr"][
        "truncated"
    ]
    brokers.collect(tmp_path / "two", ["exr"], 2, replay=snapshot)
    assert (snapshot / "rentals.csv").read_bytes() == (
        tmp_path / "two" / "rentals.csv"
    ).read_bytes()
    assert len(calls) == 2
    with pytest.raises(FileExistsError):
        brokers.collect(snapshot, ["exr"], 1)


def test_borough_and_unit_normalization():
    assert building("Queens", "45-45 Center Blvd") == building(
        "Queens", "4545 Center Boulevard"
    )
    assert building("Brooklyn", "85 Fourth Ave") != building(
        "Manhattan", "85 4th Avenue"
    )
    assert building("Manhattan", "375 S End Ave") == building(
        "Manhattan", "375 South End Avenue"
    )
    assert unit("N-02M") == unit("#N2M") != unit("S2M")
    assert unit("001-215") != unit("215")


def test_coverage_uses_latest_read_and_never_matches_on_price(tmp_path):
    snapshot = tmp_path / "snapshot"
    extra = b"".join(
        EXR.replace(b"441", str(n).encode()).replace(b"abc", str(n).encode())
        for n in range(442, 446)
    )
    for name, body in [("exr", EXR + extra), ("mns", MNS)]:
        path = tmp_path / f"{name}-1.html"
        path.write_bytes(body)
        os.utime(path, (NOW.timestamp(), NOW.timestamp()))
    brokers.collect(snapshot, ["exr", "mns"], 1, replay=tmp_path)
    folder = tmp_path / "ads" / "run-0001"
    folder.mkdir(parents=True)
    with duckdb.connect() as db:
        db.execute(
            "CREATE TABLE ads(listing_id BIGINT, response_id INT, fetched TIMESTAMPTZ, outcome VARCHAR, region VARCHAR, record VARCHAR)"
        )
        for n, (lid, label, status, day) in enumerate(
            [
                (1, "441", "ACTIVE", 11),
                (1, "441", "RENTED", 12),
                (1, "441", "ACTIVE", 14),  # a later export must not alter a replay
                (2, "442", "ACTIVE", 12),
                (3, "443", "IN_CONTRACT", 12),
                (4, "444", "ACTIVE", 11),
                (5, "PH3", "ACTIVE", 12),
            ]
        ):
            street, zipcode = (
                ("1057 Atlantic Avenue", "11238")
                if lid == 5
                else ("525 West 28th Street", "10001")
            )
            record = dict(
                id=str(lid),
                propertyDetails={
                    "address": dict(
                        street=street, displayUnit="#" + label, zipCode=zipcode
                    )
                },
                status=status,
                pricing={"price": 5000},
                onMarketAt="2026-11-15",
            )
            db.execute(
                "INSERT INTO ads VALUES (?,?,?,'record','nyc',?)",
                [lid, n, NOW.replace(day=day), json.dumps(record)],
            )
        db.execute("COPY ads TO ? (format parquet)", [str(folder / "batch.parquet")])
    counts = compare(snapshot, folder.parent)
    assert counts["exr"] == dict(
        previous_record=1, active=1, in_contract=1, stale_active=1, unit_not_found=1
    )
    assert counts["mns"] == dict(active=1)
    with (snapshot / "coverage.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["se_status"] == "RENTED"
    assert rows[1]["se_price"] == "5000" and rows[1]["advertised_rent"] == "4423"
    assert not rows[4]["se_url"]
    path = snapshot / "rentals.csv"
    path.write_text(path.read_text().replace("2026-12-12", "2026-12-13"))
    with pytest.raises(ValueError, match="export ends"):
        compare(snapshot, folder.parent)


COMPASS_CARD = b"""
<div class="cx-react-listingCard"><span data-testid="cx-react-listingCard-title">$4,350</span>
<dd><span class="cx-screenReaderOnly">Studio</span><span>Studio</span></dd>
<dd><span class="cx-screenReaderOnly">1</span><span>1</span></dd>
<dd><span class="cx-screenReaderOnly">1,039</span></dd>
<a href="/homedetails/16-Barrow-St-Unit-5A-Manhattan-NY-10014/213E5M_pid/">
<p>16 Barrow Street, Unit 5A</p><p>West Village</p></a></div>"""
NAV = b"""<nav aria-label="Page Navigation">
<a class="is-active" href="/for-rent/new-york-ny/">1</a>
<button aria-label="Next Page" disabled></button></nav>"""
CORCORAN_CARD = b"""<div><a href="/listing/for-rent/222-east-50th-street/1234/regionId/1"></a>
<span data-e2e-id="listing-card__street">222 East 50th Street, 2B, Manhattan, NY 10022</span>
<span data-e2e-id="listing-card__property-info-baths">1 BA</span>
<span data-e2e-id="listing-card__property-info-half-baths">1 HB</span>
<span data-e2e-id="listing-card__location">Midtown</span>
<span data-e2e-id="listing-card__price">$2,600</span></div>"""
INFO = b'<div data-e2e-id="paginator__paginator-info">1-1 of 1 items</div>'


def test_compass_skips_partial_and_checks_current_page():
    html = (
        COMPASS_CARD
        + COMPASS_CARD.replace(b"16 Barrow Street, Unit 5A", b"Barrow Street")
        + NAV
    )
    rows, skipped, more = brokers.parse_page("compass", html, NOW.isoformat(), 1)
    assert not more and skipped == 1
    (r,) = rows
    assert (r.source_listing_id, r.address, r.unit, r.borough) == (
        "213E5M_pid",
        "16 Barrow Street",
        "5A",
        "Manhattan",
    )
    assert (r.neighborhood, r.square_feet, r.bedrooms, r.bathrooms) == (
        "West Village",
        1039,
        0,
        1,
    )
    assert brokers.parse_page(
        "compass", html.replace(b" disabled", b""), NOW.isoformat(), 1
    )[2]
    with pytest.raises(ValueError, match="Expected Compass"):
        brokers.parse_page("compass", html, NOW.isoformat(), 2)


def test_corcoran_requires_full_render_and_skips_signed_leases():
    signed = CORCORAN_CARD.replace(b"/1234/", b"/vow/5678/").replace(
        b"<div>", b"<div>Lease Signed"
    )
    html = CORCORAN_CARD + signed + INFO.replace(b"1-1 of 1", b"1-2 of 2")
    rows, skipped, more = brokers.parse_page("corcoran", html, NOW.isoformat(), 1)
    (r,) = rows
    assert skipped == 1 and not more
    assert (r.source_listing_id, r.unit, r.advertised_rent, r.bathrooms) == (
        "1234",
        "2B",
        2600,
        1.5,
    )
    assert r.bedrooms is None
    with pytest.raises(ValueError, match="received 2 cards"):
        brokers.parse_page(
            "corcoran", html.replace(b"1-2 of 2", b"1-48 of 2500"), NOW.isoformat(), 1
        )


def test_paid_submission_cap_includes_retries(monkeypatch):
    from apartments import broker_oxylabs as ox

    calls = []

    def submit(request):
        calls.append(json.loads(request.content))
        return (
            httpx.Response(429)
            if len(calls) == 1
            else httpx.Response(
                200, json={"results": [{"status_code": 200, "content": "html"}]}
            )
        )

    monkeypatch.setattr(ox, "_credentials", lambda: ("user", "password"))
    monkeypatch.setattr(ox.time, "sleep", lambda _: None)
    budget = ox.RenderBudget(2)
    with httpx.Client(transport=httpx.MockTransport(submit)) as client:
        assert budget.fetch(client, "corcoran", 2) == b"html"
        with pytest.raises(RuntimeError, match="budget"):
            budget.fetch(client, "compass", 2)
    assert (
        calls
        == [
            dict(
                source="universal",
                render="html",
                url=ox.SEARCHES["corcoran"] + "&page=2",
            )
        ]
        * 2
    )
    assert ox.search_url("compass", 2).endswith("/new-york-ny/p-2/")


@pytest.mark.parametrize("fail", [False, True])
def test_daily_snapshots_are_independent_and_idempotent(tmp_path, monkeypatch, fail):
    from apartments import broker_daily as daily

    paid = []

    def fetch(self, client, source, page):
        paid.append(source)
        self.attempts += 1
        if source == "corcoran":
            return b"challenge" if fail else CORCORAN_CARD + INFO
        return COMPASS_CARD + (NAV if source == "compass" else b"")

    def direct(self, url):
        return httpx.Response(
            200,
            content=EXR if url == brokers.URLS["exr"] else MNS,
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(brokers.RenderBudget, "fetch", fetch)
    monkeypatch.setattr(httpx.Client, "get", direct)
    monkeypatch.setattr(daily, "compare", lambda snapshot, ads: {})
    assert daily.run(tmp_path) == int(fail)
    assert daily.run(tmp_path) == int(fail)
    (snapshot,) = (tmp_path / "brokers").iterdir()
    assert (snapshot / "complete.json").exists() == (not fail)
    summary = json.loads((snapshot / "summary.json").read_text())
    assert ("error" in summary["corcoran"]) == fail
    assert summary["compass-west-village-manhattan-ny"]["duplicates"] == 1
    with (snapshot / "rentals.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 4 - int(fail)
    brokers.collect(tmp_path / "replay", ["compass"], 1, replay=snapshot)
    assert paid == list(brokers.SEARCHES)
    assert (snapshot / "compass-1.html.gz").exists()


def test_default_cli_avoids_provider(tmp_path, monkeypatch):
    def direct(self, url):
        return httpx.Response(
            200,
            content=EXR if url == brokers.URLS["exr"] else MNS,
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx.Client, "get", direct)
    monkeypatch.setattr(
        brokers.RenderBudget, "fetch", lambda *args: pytest.fail("Unexpected paid call")
    )
    result = CliRunner().invoke(app, ["collect-brokers", str(tmp_path / "free")])
    assert result.exit_code == 0
    assert set(json.loads(result.output)) == {"exr", "mns"}
