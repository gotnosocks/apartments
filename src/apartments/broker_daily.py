"""Keep one NYC broker snapshot per day and compare it to the morning StreetEasy export."""

import json
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from .broker_coverage import NY, compare
from .broker_rentals import URLS, collect

CRAWLS = Path("/data1/apartments/archive/crawls")


def run(crawls: Path) -> int:
    """Run under the shared Oxylabs lock. Never rebill for a date on restart."""
    day = datetime.now(NY).date().isoformat()
    snapshot = crawls / "brokers" / day
    if snapshot.exists():
        print(f"Already attempted {snapshot}. Skipping paid requests.")
        return 0 if (snapshot / "complete.json").exists() else 1
    print(f"Collecting {snapshot}", flush=True)
    report = collect(snapshot, list(URLS), 80, daily=True)
    coverage = compare(snapshot, crawls / "api/export/ads")
    print(json.dumps(coverage), flush=True)
    failed = [k for k, v in report.items() if v["truncated"] or "error" in v]
    if failed:
        print(f"Incomplete searches: {', '.join(failed)}")
        return 1
    summary = dict(
        coverage=coverage, submissions=sum(v["submissions"] for v in report.values())
    )
    (snapshot / "complete.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    load_dotenv("/home/ben/code/apartments/.env", override=False, interpolate=False)
    raise SystemExit(run(CRAWLS))
