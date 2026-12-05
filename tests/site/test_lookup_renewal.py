"""Tests for `/api/lookup` (StreetEasy Companion Extension) and `/renewal` (Lease Renewal Calculator)."""

from __future__ import annotations

import json

import pytest

from apartments.site import lookup
from apartments.site.web import create_app

from .test_today import write as write_today

VALIDATION = {
    "by_first_ask_place": [
        {
            "place": f"{i / 10:.1f} to {(i + 1) / 10:.1f}",
            "ads": 1000,
            "median_days_on_market": 12 + 2 * i,
            "mean_days_on_market": 20 + 3 * i,
            "share_within_14_days": max(0.2, 0.60 - 0.04 * i),
            "share_cut": 0.06 + 0.05 * i,
            "share_raised": max(0.02, 0.25 - 0.02 * i),
        }
        for i in range(10)
    ]
}


def write_deals(root):
    folder = root / "deals"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "listing_id": "2002",
            "building": "134-west-23-street-new_york",
            "address": "134 West 23rd Street",
            "unit": "7A",
            "neighbourhood": "Chelsea",
            "bedrooms": 2,
            "full_baths": 1,
            "half_baths": 0,
            "ask": 3950,
            "page_price": 3950,
            "first_ask": 4200,
            "first_day": "2026-11-05",
            "months_free": None,
            "days_on_market": 6,
            "unit_ads": 2,
            "unit_sd": 0.05,
            "below_share": 0.07,
            "discount_pct": 14,
            "model_lo95": 3680,
            "model_lo80": 4048,
            "model_lo50": 4370,
            "model_median": 4600,
            "model_hi50": 4830,
            "model_hi80": 5152,
            "model_hi95": 5520,
            "cautions": [],
            "status": "ACTIVE",
            "url": "https://streeteasy.com/rental/2002",
        }
    ]
    meta = {
        "model": "drift-building-phase-unitkn-ablate",
        "run": "test-run",
        "scoring_day": "2026-11-13",
        "published": "2026-11-13T12:00:00Z",
        "ads": 1,
        "cautions": {"ads": 0, "by_code": {}},
    }
    (folder / "deals.json").write_text(json.dumps(rows))
    (folder / "meta.json").write_text(json.dumps(meta))
    (folder / "validation.json").write_text(json.dumps(VALIDATION))


def test_interpolate_below_share_matches_published_quantiles():
    q = {
        "lo95": 3200,
        "lo80": 3520,
        "lo50": 3800,
        "median": 4000,
        "hi50": 4200,
        "hi80": 4480,
        "hi95": 4800,
    }
    assert lookup.interpolate_below_share(4000, q) == pytest.approx(0.50, abs=1e-4)
    assert lookup.interpolate_below_share(3520, q) == pytest.approx(0.10, abs=1e-4)
    assert lookup.interpolate_below_share(4480, q) == pytest.approx(0.90, abs=1e-4)
    assert lookup.interpolate_below_share(3200, q) == pytest.approx(0.025, abs=1e-4)
    assert lookup.interpolate_below_share(4800, q) == pytest.approx(0.975, abs=1e-4)
    assert lookup.interpolate_below_share(2500, q) < 0.025
    assert lookup.interpolate_below_share(6000, q) > 0.975


def test_estimate_speed_fast_slow_and_stale_warning():
    fast = lookup.estimate_speed(0.05, VALIDATION, days_on_market=4)
    assert fast is not None
    assert fast["expected_median_days"] == pytest.approx(12.0)
    assert fast["urgency_tone"] == "fast"
    assert fast["stale_warning"] is False

    stale = lookup.estimate_speed(0.05, VALIDATION, days_on_market=40)
    assert stale is not None
    assert stale["stale_warning"] is True
    assert stale["urgency_tone"] == "warn"

    slow = lookup.estimate_speed(0.92, VALIDATION, days_on_market=10)
    assert slow is not None
    assert slow["expected_median_days"] > 28.0
    assert slow["urgency_tone"] == "slow"


def test_api_lookup_and_renewal_page(tmp_path):
    root = tmp_path / "site"
    root.mkdir()
    write_today(root)
    write_deals(root)
    app = create_app(root)
    app.config["TESTING"] = True
    client = app.test_client()

    # 1. Lookup active deal by StreetEasy URL
    resp = client.get(
        "/api/lookup?url=https://streeteasy.com/rental/2002",
        headers={"Origin": "chrome-extension://abcdef"},
    )
    assert resp.status_code == 200
    assert (
        resp.headers.get("Access-Control-Allow-Origin") == "chrome-extension://abcdef"
    )
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["apartment"]["listing_id"] == "2002"
    assert data["evaluation"]["below_share"] == pytest.approx(0.07)
    assert data["evaluation"]["verdict"] == "Strong deal"
    assert data["speed"]["urgency_tone"] == "fast"
    assert data["speed"]["expected_median_days"] < 14.0

    # 2. Lookup by building URL + renewal offer override
    resp2 = client.get(
        "/api/lookup?q=https://streeteasy.com/building/134-west-23-street-new_york/6b&current=3100&offer=3900"
    )
    assert resp2.status_code == 200
    d2 = resp2.get_json()
    assert d2["status"] == "ok"
    assert d2["apartment"]["unit"] == "6B"
    assert d2["evaluation"]["hike_dollars"] == 800
    assert d2["evaluation"]["hike_pct"] == pytest.approx(25.8, abs=0.2)
    assert d2["evaluation"]["verdict"] == "Steep — worth negotiating"

    # 3. Ambiguous address returns unit picker list
    resp3 = client.get("/api/lookup?q=134+West+23rd")
    assert resp3.status_code == 200
    d3 = resp3.get_json()
    assert d3["status"] == "ambiguous"
    assert len(d3["candidates"]) == 3

    # 4. Renewal Calculator HTML page renders verdict & negotiation summary
    page = client.get("/renewal?q=2001&current=3100&offer=3900")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "NYC Lease Renewal Calculator" in html
    assert "Steep — worth negotiating" in html
    assert "Negotiation Summary" in html
    assert "+25.8%" in html
    assert "strong leverage" in html

    # 5. Malformed extension Origin is not echoed
    bad_origin = client.get(
        "/api/lookup?q=2001",
        headers={"Origin": "chrome-extension://evil.example/path"},
    )
    assert bad_origin.status_code == 200
    assert "Access-Control-Allow-Origin" not in bad_origin.headers


def test_api_lookup_handles_refused_today_table_with_cors_503(tmp_path):
    root = tmp_path / "site"
    root.mkdir()
    write_today(root, today_sha256="0" * 64)
    app = create_app(root)
    app.config["TESTING"] = True
    client = app.test_client()

    resp = client.get(
        "/api/lookup?q=2001",
        headers={"Origin": "chrome-extension://abcdef123"},
    )
    assert resp.status_code == 503
    assert resp.get_json()["status"] == "unavailable"
    assert resp.headers.get("Access-Control-Allow-Origin") == (
        "chrome-extension://abcdef123"
    )
    assert "Origin" in resp.headers.get("Vary", "")
    assert resp.headers.get("Cache-Control") == "no-store"
