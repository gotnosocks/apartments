#!/usr/bin/env python3
"""Audit the live deal-finding funnel for Phase 2 readiness.

Reads the published Deals and Price-now tables, the StreetEasy scrape log, and
user systemd timer states to measure freshness, stale-listing mirage, unseen-unit
skew, filter blind spots, and fresh-deal alert volume. Zero external dependencies.

Usage:
    python3 ops/deal_funnel_audit.py
    python3 ops/deal_funnel_audit.py --json
    python3 ops/deal_funnel_audit.py --strict
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path("/data1/apartments")
TOPUP_LINE_RE = re.compile(r"^(\S+)\s+topup(?:\s+(\S+))?:\s+(.*)$")


def cautious_saving(row: dict[str, Any]) -> float:
    """Return (model_lo80 - ask) / model_lo80, matching site/deals.py."""
    lo80 = row.get("model_lo80")
    ask = row.get("ask")
    if lo80 and ask and lo80 > 0:
        return (float(lo80) - float(ask)) / float(lo80)
    return -999.0


def summarize_cohort(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute DOM, cold-start, missingness, and concession metrics for a cohort."""
    n = len(rows)
    if n == 0:
        return {"count": 0}
    doms = [
        float(r["days_on_market"]) for r in rows if r.get("days_on_market") is not None
    ]
    n_dom = len(doms) or 1
    fresh_3d = sum(1 for d in doms if d <= 3)
    fresh_7d = sum(1 for d in doms if d <= 7)
    stale_30d = sum(1 for d in doms if d >= 30)
    stale_60d = sum(1 for d in doms if d >= 60)
    unseen_unit = sum(1 for r in rows if (r.get("unit_ads") or 0) == 0)
    sqft_missing = sum(1 for r in rows if not r.get("square_feet"))
    has_free = sum(1 for r in rows if (r.get("months_free") or 0) > 0)
    price_cut = sum(
        1
        for r in rows
        if r.get("first_ask")
        and r.get("page_price")
        and float(r["page_price"]) < float(r["first_ask"])
    )
    return {
        "count": n,
        "median_dom": round(statistics.median(doms), 1) if doms else None,
        "fresh_3d": fresh_3d,
        "fresh_3d_pct": round(100.0 * fresh_3d / n_dom, 1),
        "fresh_7d": fresh_7d,
        "fresh_7d_pct": round(100.0 * fresh_7d / n_dom, 1),
        "stale_30d": stale_30d,
        "stale_30d_pct": round(100.0 * stale_30d / n_dom, 1),
        "stale_60d": stale_60d,
        "stale_60d_pct": round(100.0 * stale_60d / n_dom, 1),
        "unseen_unit": unseen_unit,
        "unseen_unit_pct": round(100.0 * unseen_unit / n, 1),
        "sqft_missing": sqft_missing,
        "sqft_missing_pct": round(100.0 * sqft_missing / n, 1),
        "free_months": has_free,
        "free_months_pct": round(100.0 * has_free / n, 1),
        "price_cut": price_cut,
        "price_cut_pct": round(100.0 * price_cut / n, 1),
    }


def check_timer(unit: str) -> str:
    """Return systemd user unit active state, or 'unavailable'."""
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "is-active", unit],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    out = proc.stdout.strip() or proc.stderr.strip()
    return out or "unknown"


def parse_last_topup(log_path: Path) -> dict[str, Any]:
    """Extract the latest completed topup export timestamp and run duration."""
    if not log_path.exists():
        return {"last_export_at": None, "duration_minutes": None}
    last_export_at: dt.datetime | None = None
    last_start_at: dt.datetime | None = None
    in_run = False
    for line in log_path.read_text(errors="replace").splitlines()[-400:]:
        match = TOPUP_LINE_RE.match(line.strip())
        if not match:
            continue
        ts_str, region, rest = match.groups()
        try:
            ts = dt.datetime.fromisoformat(ts_str)
        except ValueError:
            continue
        if region and rest.startswith("start"):
            if not in_run:
                last_start_at = ts
                in_run = True
        elif region is None and rest == "export exit 0":
            last_export_at = ts
            in_run = False
    duration_min = None
    if last_export_at and last_start_at and last_export_at >= last_start_at:
        duration_min = round((last_export_at - last_start_at).total_seconds() / 60.0, 1)
    return {
        "last_export_at": last_export_at.isoformat() if last_export_at else None,
        "duration_minutes": duration_min,
    }


def audit(root: Path, as_of: dt.date | None = None) -> dict[str, Any]:
    """Run the full live deal-funnel audit and return a structured report."""
    today = as_of or dt.date.today()
    site = root / "site"
    deals_path = site / "deals/deals.json"
    deals_meta_path = site / "deals/meta.json"
    today_meta_path = site / "today/meta.json"

    deals_rows: list[dict[str, Any]] = json.loads(deals_path.read_text())
    deals_meta: dict[str, Any] = json.loads(deals_meta_path.read_text())
    today_meta: dict[str, Any] = (
        json.loads(today_meta_path.read_text()) if today_meta_path.exists() else {}
    )

    scoring_day_str = deals_meta.get("scoring_day")
    scoring_lag_days = None
    if scoring_day_str:
        scoring_lag_days = (today - dt.date.fromisoformat(scoring_day_str)).days

    uncautioned = [r for r in deals_rows if not r.get("cautions")]
    unc_sorted = sorted(uncautioned, key=cautious_saving, reverse=True)
    ask_below_lo80 = [r for r in unc_sorted if cautious_saving(r) > 0]
    top_100 = unc_sorted[:100]
    top_50 = unc_sorted[:50]

    fresh_7d = [
        r
        for r in ask_below_lo80
        if r.get("days_on_market") is not None and float(r["days_on_market"]) <= 7
    ]
    fresh_3d = [
        r
        for r in ask_below_lo80
        if r.get("days_on_market") is not None and float(r["days_on_market"]) <= 3
    ]
    fresh_7d_by_beds = Counter(
        int(r["bedrooms"]) for r in fresh_7d if r.get("bedrooms") is not None
    )
    fresh_7d_by_hood = Counter(
        r.get("neighbourhood") or "Unknown" for r in fresh_7d
    ).most_common(10)

    topup_timer = check_timer("apartments-streeteasy-topup.timer")
    pipeline_timer = check_timer("apartments-pipeline-build.timer")
    last_topup = parse_last_topup(root / "archive/crawls/streeteasy-collect.log")

    cohorts = {
        "all_open": summarize_cohort(deals_rows),
        "uncautioned": summarize_cohort(unc_sorted),
        "ask_below_lo80": summarize_cohort(ask_below_lo80),
        "top_100": summarize_cohort(top_100),
        "top_50": summarize_cohort(top_50),
    }

    checks = {
        "freshness_le_1d": {
            "pass": scoring_lag_days is not None and scoring_lag_days <= 1,
            "value": scoring_lag_days,
            "target": "<= 1 day",
        },
        "topup_timer_active": {
            "pass": topup_timer == "active",
            "value": topup_timer,
            "target": "active",
        },
        "top50_stale30_lt_15pct": {
            "pass": cohorts["top_50"].get("stale_30d_pct", 100.0) < 15.0,
            "value": cohorts["top_50"].get("stale_30d_pct"),
            "target": "< 15%",
        },
        "top50_unseen_unit_lt_40pct": {
            "pass": cohorts["top_50"].get("unseen_unit_pct", 100.0) < 40.0,
            "value": cohorts["top_50"].get("unseen_unit_pct"),
            "target": "< 40%",
        },
        "fresh_deals_alertable": {
            "pass": len(fresh_7d) > 0,
            "value": round(len(fresh_7d) / 7.0, 1),
            "target": "> 0 / day",
        },
    }

    return {
        "audit_date": today.isoformat(),
        "live": {
            "run": deals_meta.get("run"),
            "model": deals_meta.get("model"),
            "scoring_day": scoring_day_str,
            "scoring_lag_days": scoring_lag_days,
            "published": deals_meta.get("published"),
            "today_apartments": today_meta.get("apartments", {}).get("all"),
            "cautioned_ads": deals_meta.get("cautions", {}).get("ads"),
        },
        "automation": {
            "topup_timer": topup_timer,
            "pipeline_timer": pipeline_timer,
            "last_topup_export_at": last_topup["last_export_at"],
            "last_topup_duration_min": last_topup["duration_minutes"],
        },
        "cohorts": cohorts,
        "alert_volume": {
            "fresh_7d_below_lo80": len(fresh_7d),
            "fresh_7d_per_day": round(len(fresh_7d) / 7.0, 2),
            "fresh_3d_below_lo80": len(fresh_3d),
            "fresh_3d_per_day": round(len(fresh_3d) / 3.0, 2),
            "fresh_7d_by_beds": {
                f"{b}BR": fresh_7d_by_beds.get(b, 0) for b in (0, 1, 2, 3, 4)
            },
            "fresh_7d_top_hoods": fresh_7d_by_hood,
        },
        "checks": checks,
    }


def format_text(report: dict[str, Any]) -> str:
    """Format the audit report as a concise plain-text dashboard."""
    live = report["live"]
    auto = report["automation"]
    lines = [
        f"Deal-Funnel Health Audit ({report['audit_date']})",
        "=" * 60,
        f"Live run:       {live['run']}",
        f"Scoring day:    {live['scoring_day']} (lag: {live['scoring_lag_days']}d)",
        f"Price-now pool: {live['today_apartments']:,} apartments"
        if live["today_apartments"]
        else "Price-now pool: unavailable",
        f"Timers:         topup={auto['topup_timer']}, pipeline={auto['pipeline_timer']}",
        f"Last topup:     {auto['last_topup_export_at']} ({auto['last_topup_duration_min']} min)",
        "",
        "Cohort Breakdown:",
        f"  {'Cohort':<16} {'N':>5} {'MedDOM':>6} {'<=7d':>6} {'>=30d':>6} {'u0%':>6} {'NoSqft':>7} {'Free%':>6}",
    ]
    for key in ("all_open", "uncautioned", "ask_below_lo80", "top_100", "top_50"):
        c = report["cohorts"][key]
        lines.append(
            f"  {key:<16} {c['count']:>5} {c['median_dom']:>5.1f}d"
            f" {c['fresh_7d_pct']:>5.1f}% {c['stale_30d_pct']:>5.1f}%"
            f" {c['unseen_unit_pct']:>5.1f}% {c['sqft_missing_pct']:>6.1f}%"
            f" {c['free_months_pct']:>5.1f}%"
        )
    av = report["alert_volume"]
    beds_str = ", ".join(f"{k}:{v}" for k, v in av["fresh_7d_by_beds"].items())
    lines.extend(
        [
            "",
            "Fresh Deal Alert Volume (ask < lo80, uncautioned):",
            f"  <= 7d: {av['fresh_7d_below_lo80']} ({av['fresh_7d_per_day']:.1f}/day)  |  <= 3d: {av['fresh_3d_below_lo80']} ({av['fresh_3d_per_day']:.1f}/day)",
            f"  <= 7d by beds: {beds_str}",
            "",
            "Phase-2 Readiness Gates:",
        ]
    )
    for name, chk in report["checks"].items():
        status = "PASS" if chk["pass"] else "FAIL"
        lines.append(
            f"  [{status}] {name:<28} value={chk['value']} (target: {chk['target']})"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Apartments data root (default: /data1/apartments)",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if any Phase-2 readiness gate fails",
    )
    args = parser.parse_args(argv)
    report = audit(args.root)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_text(report))
    if args.strict and not all(c["pass"] for c in report["checks"].values()):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
