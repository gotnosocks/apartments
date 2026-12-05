"""Shared lookup, lease-renewal evaluation, and days-to-lease estimation.

Powers both the JSON API (`/api/lookup`, used by the StreetEasy Companion browser
extension) and the Lease Renewal Calculator (`/renewal`) over the already-published
`today.parquet`, `deals/`, and `diagnostics/` tables.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import statistics
from pathlib import Path
from typing import Any

from . import deals, facts, today

# Quantile probabilities stored on each row of `today.parquet` and `deals.json`.
QUANTILE_PROBS: tuple[tuple[str, float], ...] = (
    ("lo95", 0.025),
    ("lo80", 0.10),
    ("lo50", 0.25),
    ("median", 0.50),
    ("hi50", 0.75),
    ("hi80", 0.90),
    ("hi95", 0.975),
)
_NORMAL = statistics.NormalDist()
STALE_DEAL_DAYS = 25


def interpolate_below_share(price: float, quantiles: dict[str, float]) -> float | None:
    """Estimate P(model ask <= price) by piecewise-linear interpolation in (log rent, probit)
    space across the published quantiles (lo95..hi95). Exact at every published quantile."""
    if not (price and math.isfinite(price) and price > 0):
        return None
    pts: list[tuple[float, float]] = []
    for key, prob in QUANTILE_PROBS:
        val = quantiles.get(key)
        if val is not None and math.isfinite(val) and val > 0:
            pts.append((math.log(float(val)), _NORMAL.inv_cdf(prob)))
    if len(pts) < 2:
        return None
    # Ensure strictly increasing x (flat quantiles fall back gracefully).
    dedup: list[tuple[float, float]] = [pts[0]]
    for x, z in pts[1:]:
        if x > dedup[-1][0] + 1e-9:
            dedup.append((x, z))
    if len(dedup) < 2:
        return 0.5
    lx = math.log(float(price))
    if lx <= dedup[0][0]:
        x0, z0 = dedup[0]
        x1, z1 = dedup[1]
        z = z0 + (lx - x0) * (z1 - z0) / (x1 - x0)
    elif lx >= dedup[-1][0]:
        x0, z0 = dedup[-2]
        x1, z1 = dedup[-1]
        z = z1 + (lx - x1) * (z1 - z0) / (x1 - x0)
    else:
        z = dedup[0][1]
        for (x0, z0), (x1, z1) in zip(dedup, dedup[1:]):
            if x0 <= lx <= x1:
                t = (lx - x0) / (x1 - x0)
                z = z0 + t * (z1 - z0)
                break
    return max(0.0001, min(0.9999, float(_NORMAL.cdf(z))))


def verdict_for(below_share: float) -> tuple[str, str]:
    """Short verdict label and tone ('good' | 'neutral' | 'warn' | 'high') for a price place."""
    if below_share <= 0.10:
        return "Strong deal", "good"
    if below_share <= 0.25:
        return "Below typical", "good"
    if below_share <= 0.70:
        return "In line with market", "neutral"
    if below_share <= 0.85:
        return "Above typical", "warn"
    return "Steep — worth negotiating", "high"


def evaluate_price(
    quantiles: dict[str, float],
    price: float,
    *,
    current_rent: float | None = None,
    exact_below_share: float | None = None,
) -> dict[str, Any] | None:
    """Compare a listing ask or renewal offer against the apartment's predictive range."""
    if not (price and math.isfinite(price) and price > 0):
        return None
    median = quantiles.get("median")
    lo80 = quantiles.get("lo80")
    hi80 = quantiles.get("hi80")
    if not (median and math.isfinite(median) and median > 0):
        return None
    bs = (
        float(exact_below_share)
        if exact_below_share is not None and math.isfinite(exact_below_share)
        else interpolate_below_share(price, quantiles)
    )
    if bs is None:
        return None
    diff_dollars = round(price - median)
    diff_pct = round(100.0 * (price / median - 1.0), 1)
    cautious_saving_dollars = (
        round(lo80 - price) if (lo80 and math.isfinite(lo80)) else None
    )
    cautious_saving_pct = (
        round(100.0 * (lo80 - price) / lo80, 1)
        if (lo80 and math.isfinite(lo80) and lo80 > 0)
        else None
    )
    over_hi80_dollars = round(price - hi80) if (hi80 and math.isfinite(hi80)) else None
    label, tone = verdict_for(bs)
    out: dict[str, Any] = {
        "price": round(float(price)),
        "below_share": round(bs, 4),
        "percentile": round(100.0 * bs, 1),
        "lower_than_pct": round(100.0 * (1.0 - bs)),
        "diff_dollars": diff_dollars,
        "diff_pct": diff_pct,
        "cautious_saving_dollars": cautious_saving_dollars,
        "cautious_saving_pct": cautious_saving_pct,
        "over_hi80_dollars": over_hi80_dollars,
        "verdict": label,
        "tone": tone,
    }
    if current_rent and math.isfinite(current_rent) and current_rent > 0:
        out["current_rent"] = round(float(current_rent))
        out["hike_dollars"] = round(float(price) - float(current_rent))
        out["hike_pct"] = round(100.0 * (float(price) / float(current_rent) - 1.0), 1)
    return out


def estimate_speed(
    below_share: float | None,
    validation: dict[str, Any] | None,
    *,
    days_on_market: float | None = None,
    months_free: float | None = None,
) -> dict[str, Any] | None:
    """Estimate how quickly a listing at `below_share` leaves StreetEasy, directly from
    the served model's closed-heldout validation deciles (`by_first_ask_place`)."""
    if below_share is None or not validation:
        return None
    buckets = validation.get("by_first_ask_place") or []
    if len(buckets) < 2:
        return None
    n = len(buckets)
    # Decile centers: 0.05, 0.15, ..., 0.95
    centers = [(i + 0.5) / n for i in range(n)]
    p = max(0.0, min(1.0, float(below_share)))

    def interp(field: str) -> float | None:
        vals = [b.get(field) for b in buckets]
        if any(v is None for v in vals):
            return None
        fvals = [float(v) for v in vals]
        if p <= centers[0]:
            return fvals[0]
        if p >= centers[-1]:
            return fvals[-1]
        for i in range(n - 1):
            if centers[i] <= p <= centers[i + 1]:
                t = (p - centers[i]) / (centers[i + 1] - centers[i])
                return fvals[i] + t * (fvals[i + 1] - fvals[i])
        return fvals[-1]

    med_days = interp("median_days_on_market")
    mean_days = interp("mean_days_on_market")
    gone_14d = interp("share_within_14_days")
    cut_share = interp("share_cut")
    raise_share = interp("share_raised")
    if med_days is None:
        return None

    dom = (
        float(days_on_market)
        if days_on_market is not None and math.isfinite(days_on_market)
        else None
    )
    stale_warning = bool(dom is not None and dom >= STALE_DEAL_DAYS and p <= 0.15)
    concession_note = bool(months_free is not None and months_free > 0)

    if stale_warning:
        urgency = "Sitting longer than expected — inspect carefully"
        urgency_tone = "warn"
    elif p <= 0.15:
        urgency = "Moves fast — tour quickly"
        urgency_tone = "fast"
    elif p <= 0.65:
        urgency = "Steady market pace"
        urgency_tone = "steady"
    else:
        urgency = "Likely to sit or take a price cut"
        urgency_tone = "slow"

    return {
        "expected_median_days": round(med_days, 1),
        "expected_mean_days": round(mean_days, 1) if mean_days is not None else None,
        "share_gone_14d_pct": round(100.0 * gone_14d) if gone_14d is not None else None,
        "share_cut_pct": round(100.0 * cut_share) if cut_share is not None else None,
        "share_raised_pct": round(100.0 * raise_share)
        if raise_share is not None
        else None,
        "days_on_market": round(dom) if dom is not None else None,
        "stale_warning": stale_warning,
        "concession_note": concession_note,
        "urgency": urgency,
        "urgency_tone": urgency_tone,
    }


def building_trend(
    building_rows: list[dict[str, Any]], as_of_day: str | None
) -> dict[str, Any] | None:
    """Compare recent (last 12 months) vs prior-year (12-24 months ago) same-bedroom asks
    in the same building for lease-renewal context."""
    if not building_rows or not as_of_day:
        return None
    try:
        ref = dt.date.fromisoformat(str(as_of_day)[:10])
    except ValueError:
        return None
    recent, prior = [], []
    for r in building_rows:
        day_s = r.get("day")
        ask = r.get("ask")
        if not day_s or not ask or not math.isfinite(float(ask)):
            continue
        try:
            d = dt.date.fromisoformat(str(day_s)[:10])
        except ValueError:
            continue
        age = (ref - d).days
        if 0 <= age <= 365:
            recent.append(float(ask))
        elif 365 < age <= 730:
            prior.append(float(ask))
    if not recent:
        return None
    rec_med = statistics.median(recent)
    out: dict[str, Any] = {
        "recent_count": len(recent),
        "recent_median": round(rec_med),
        "prior_count": len(prior),
        "prior_median": round(statistics.median(prior)) if prior else None,
        "yoy_pct": None,
    }
    if prior:
        p_med = statistics.median(prior)
        if p_med > 0:
            out["yoy_pct"] = round(100.0 * (rec_med / p_med - 1.0), 1)
    return out


def _round_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return round(f) if math.isfinite(f) else None


def _clean_quantiles(row: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out = {}
    for key, _ in QUANTILE_PROBS:
        val = row.get(f"{prefix}{key}")
        if val is None and prefix:
            val = row.get(key)
        rounded = _round_or_none(val)
        if rounded is not None:
            out[key] = rounded
    return out


def _read_validation(root: Path) -> dict[str, Any] | None:
    path = Path(root) / "deals" / "validation.json"
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _deal_cautions(deal_row: dict[str, Any]) -> list[dict[str, str]]:
    chips = deal_row.get("caution_chips")
    if isinstance(chips, list):
        return [
            {
                "code": str(c.get("code") or ""),
                "label": str(c.get("label") or c.get("code") or ""),
                "detail": str(c.get("description") or ""),
            }
            for c in chips
            if isinstance(c, dict)
        ]
    return [
        {
            "code": str(code),
            "label": deals.CAUTION_LABELS.get(str(code), str(code)),
            "detail": deals.CAUTIONS.get(str(code), ""),
        }
        for code in (deal_row.get("cautions") or ())
    ]


def _serialize_history(
    rows: list[dict[str, Any]], limit: int = 8
) -> list[dict[str, Any]]:
    out = []
    for r in rows[:limit]:
        out.append(
            {
                "listing_id": str(r.get("listing_id") or ""),
                "unit": r.get("unit") or "",
                "day": r.get("day"),
                "ask": round(float(r["ask"])) if r.get("ask") else None,
                "bedrooms": r.get("bedrooms"),
                "market": bool(r.get("market")),
            }
        )
    return out


def lookup(
    root: Path,
    *,
    query: str = "",
    unit: str = "",
    ask: float | None = None,
    current_rent: float | None = None,
) -> dict[str, Any]:
    """Look up an apartment by StreetEasy URL, listing id, or address + unit, returning
    its market range, deal/renewal evaluation, estimated days-to-lease, cautions, and comps."""
    q = (query or "").strip()
    u = (unit or "").strip()
    try:
        today_table = today.load(root)
    except today.Refused as exc:
        return {"status": "unavailable", "error": str(exc)}
    if today_table is None:
        return {"status": "unavailable", "error": "No price-now table published."}

    try:
        diag = facts.load(root)
    except facts.Refused:
        diag = None
    deals_data = deals.load(root, diag=diag)
    validation = _read_validation(root)

    named = today.parse_query(q) if q else {}
    deal_row = None
    if deals_data:
        by_id = {str(r["listing_id"]): r for r in deals_data.get("rows", ())}
        if "listing" in named and named["listing"] in by_id:
            deal_row = by_id[named["listing"]]

    # Find matching apartment(s) in `today.parquet`
    row = None
    candidates: list[dict[str, Any]] = []
    if "listing" in named:
        row = today_table.row(named["listing"])
    if row is None and q:
        c = today.Choice(q=q, unit=u, sort="address", page=1)
        rows, total, _ = today_table.page(c)
        if total == 1:
            row = rows[0]
        elif total > 1:
            # Exact unit match if one exists
            uk = today.unit_key(u or named.get("unit", ""))
            if uk:
                exact = [r for r in rows if today.unit_key(r.get("unit") or "") == uk]
                if len(exact) == 1:
                    row = exact[0]
            if row is None:
                candidates = [
                    {
                        "listing_id": str(r["listing_id"]),
                        "address": r.get("address") or r.get("building"),
                        "building": r.get("building"),
                        "unit": r.get("unit_label") or r.get("unit") or "",
                        "neighbourhood": r.get("hood_label") or r.get("neighbourhood"),
                        "bedrooms": r.get("bedrooms"),
                        "median": _round_or_none(r.get("median")),
                        "on_market": bool(r.get("on_market")),
                    }
                    for r in rows[:25]
                ]

    # If listing matched `deals.json` directly even when not the newest row in `today.parquet`:
    if row is None and deal_row is not None:
        quantiles = _clean_quantiles(deal_row, prefix="model_")
        use_ask = ask if ask is not None else deal_row.get("ask")
        exact_bs = (
            deal_row.get("below_share")
            if ask is None or abs(float(ask) - float(deal_row.get("ask") or 0)) < 1.0
            else None
        )
        evaluation = (
            evaluate_price(
                quantiles,
                float(use_ask),
                current_rent=current_rent,
                exact_below_share=exact_bs,
            )
            if use_ask
            else None
        )
        speed = estimate_speed(
            evaluation["below_share"] if evaluation else None,
            validation,
            days_on_market=deal_row.get("days_on_market"),
            months_free=deal_row.get("months_free"),
        )
        return {
            "status": "ok",
            "source": "deals",
            "scoring_day": (deals_data or {}).get("meta", {}).get("scoring_day"),
            "apartment": {
                "listing_id": str(deal_row["listing_id"]),
                "building": deal_row.get("building"),
                "address": deal_row.get("address") or deal_row.get("building"),
                "unit": deal_row.get("unit") or "",
                "neighbourhood": deal_row.get("neighbourhood"),
                "bedrooms": deal_row.get("bedrooms"),
                "baths": deal_row.get("baths"),
                "full_baths": deal_row.get("full_baths"),
                "half_baths": deal_row.get("half_baths"),
                "on_market": True,
                "unit_ads": int(deal_row.get("unit_ads") or 0),
                "last_ask": _round_or_none(deal_row.get("ask")),
                "last_day": deal_row.get("first_day"),
                "url": deal_row.get("url"),
                "quantiles": quantiles,
            },
            "deal": {
                "ask": _round_or_none(deal_row.get("ask")),
                "page_price": deal_row.get("page_price"),
                "first_ask": deal_row.get("first_ask"),
                "months_free": deal_row.get("months_free"),
                "days_on_market": deal_row.get("days_on_market"),
                "cautions": _deal_cautions(deal_row),
                "peer_count": deal_row.get("peer_count"),
                "peer_median": deal_row.get("peer_median"),
            },
            "evaluation": evaluation,
            "speed": speed,
            "unit_history": [],
            "building_comps": [],
            "building_trend": None,
        }

    if row is None:
        return {
            "status": "ambiguous" if candidates else "not_found",
            "query": q,
            "unit": u,
            "candidates": candidates,
            "scoring_day": today_table.meta.get("day"),
        }

    # Check if this apartment is also on the active Deals table
    if deal_row is None and deals_data:
        lid = str(row["listing_id"])
        deal_row = next(
            (r for r in deals_data.get("rows", ()) if str(r["listing_id"]) == lid),
            None,
        )

    quantiles = (
        _clean_quantiles(deal_row, prefix="model_")
        if deal_row is not None
        else _clean_quantiles(row, prefix="")
    )
    effective_price = ask
    if effective_price is None:
        if deal_row is not None and deal_row.get("ask"):
            effective_price = float(deal_row["ask"])
        elif row.get("on_market") and row.get("last_ask"):
            effective_price = float(row["last_ask"])
    exact_bs = (
        deal_row.get("below_share")
        if (
            deal_row is not None
            and effective_price is not None
            and deal_row.get("ask")
            and abs(float(effective_price) - float(deal_row["ask"])) < 1.0
        )
        else None
    )
    evaluation = (
        evaluate_price(
            quantiles,
            float(effective_price),
            current_rent=current_rent,
            exact_below_share=exact_bs,
        )
        if effective_price is not None
        else None
    )
    speed = estimate_speed(
        evaluation["below_share"] if evaluation else None,
        validation,
        days_on_market=(deal_row or {}).get("days_on_market"),
        months_free=(deal_row or {}).get("months_free"),
    )

    unit_hist: list[dict[str, Any]] = []
    bldg_comps: list[dict[str, Any]] = []
    trend = None
    evidence_chart = None
    if diag is not None:
        ev = diag.evidence(
            listing_id=str(row["listing_id"]),
            building=row.get("building"),
            unit_id=row.get("unit_id"),
            bedrooms=row.get("bedrooms"),
            current_day=today_table.meta.get("day"),
            current_ask=effective_price,
        )
        unit_hist = _serialize_history(ev.get("unit_rows") or [], limit=10)
        bldg_comps = _serialize_history(ev.get("building_rows") or [], limit=12)
        trend = building_trend(
            ev.get("building_rows") or [], today_table.meta.get("day")
        )
        evidence_chart = ev.get("chart")

    deal_payload = None
    if deal_row is not None:
        deal_payload = {
            "ask": _round_or_none(deal_row.get("ask")),
            "page_price": deal_row.get("page_price"),
            "first_ask": deal_row.get("first_ask"),
            "months_free": deal_row.get("months_free"),
            "days_on_market": deal_row.get("days_on_market"),
            "cautions": _deal_cautions(deal_row),
            "peer_count": deal_row.get("peer_count"),
            "peer_median": deal_row.get("peer_median"),
        }

    return {
        "status": "ok",
        "source": "deals+today" if deal_row is not None else "today",
        "scoring_day": today_table.meta.get("day"),
        "model": today_table.meta.get("model"),
        "apartment": {
            "listing_id": str(row["listing_id"]),
            "building": row.get("building"),
            "address": row.get("address") or row.get("building"),
            "unit": row.get("unit_label") or row.get("unit") or "",
            "neighbourhood": row.get("hood_label") or row.get("neighbourhood"),
            "bedrooms": row.get("bedrooms"),
            "baths": row.get("baths"),
            "on_market": bool(row.get("on_market")),
            "unit_ads": int(row.get("unit_ads") or 0),
            "last_ask": _round_or_none(row.get("last_ask")),
            "last_day": row.get("last_day"),
            "url": row.get("url"),
            "quantiles": quantiles,
        },
        "deal": deal_payload,
        "evaluation": evaluation,
        "speed": speed,
        "unit_history": unit_hist,
        "building_comps": bldg_comps,
        "building_trend": trend,
        "_chart": evidence_chart,
    }
