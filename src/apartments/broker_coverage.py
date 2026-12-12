"""Compare broker cards with StreetEasy's raw reads, before any Deals filters.

Address matches are leads for review. They never merge ads in the identity ledger.
"""

import csv
import re
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb

from .broker_rentals import borough_for_zip
from .scope import normalize_address

NY = ZoneInfo("America/New_York")
SUFFIXES = {
    "RD": "ROAD",
    "BLVD": "BOULEVARD",
    "PL": "PLACE",
    "DR": "DRIVE",
    "PKWY": "PARKWAY",
    "LN": "LANE",
    "HWY": "HIGHWAY",
    "TER": "TERRACE",
    "SQ": "SQUARE",
}
ORDINALS = "FIRST SECOND THIRD FOURTH FIFTH SIXTH SEVENTH EIGHTH NINTH TENTH ELEVENTH TWELFTH".split()


@lru_cache(maxsize=200_000)
def _street(address: str) -> str:
    street = normalize_address(address.replace(".", ""))
    words = street.split()
    if not words:
        return ""
    if len(words) > 2 and words[1] in {"N", "S"}:
        words[1] = "NORTH" if words[1] == "N" else "SOUTH"
    if words[0] == "ONE":
        words[0] = "1"
    words[-1] = SUFFIXES.get(words[-1], words[-1])
    if len(words) == 3 and words[-1] == "AVENUE" and words[1] in ORDINALS:
        words[1] = str(ORDINALS.index(words[1]) + 1)
    return " ".join(words)


def building(borough: str, address: str) -> tuple[str, str]:
    street = _street(address)
    if borough == "Queens":
        street = re.sub(r"^(\d{1,3})-(\d{2}) ", r"\1\2 ", street)
    return borough, street


def unit(label: str) -> str:
    """Ignore padding on floor numbers but preserve tower letters and numeric ranges."""
    value = re.sub(
        r"^(?:APT\.? |UNIT |RESIDENCE )", "", label.upper().strip().lstrip("#")
    )
    value = re.sub(r"(?<=[A-Z])-(?=\d)|(?<=\d)-(?=[A-Z])|\s+", "", value)
    return re.sub(r"^([A-Z]*)0+(?=\d)", r"\1", value)


# Keep the last record per ad, not just search hits. Today's top-up also reads
# status changes, while older runs tell us if a unit has ever been advertised.
_READS = """
CREATE TEMP TABLE se AS
WITH docs AS (
    SELECT listing_id, fetched, response_id, json_extract_string(record, [
        '$.propertyDetails.address.street', '$.propertyDetails.address.displayUnit',
        '$.propertyDetails.address.zipCode', '$.status', '$.pricing.price',
        '$.onMarketAt', '$.offMarketAt', '$.id'
    ]) d
    FROM read_parquet(?)
    WHERE outcome='record' AND region NOT LIKE 'nj-%' AND fetched <= ?
)
SELECT listing_id, d[1] AS address, d[2] AS label, d[3] AS zip, d[4] AS status,
       d[5] AS price, d[6] AS opened, d[7] AS closed, fetched
FROM docs WHERE d[8] = listing_id::VARCHAR
QUALIFY row_number() OVER (PARTITION BY listing_id ORDER BY fetched DESC,response_id DESC)=1
"""


def compare(snapshot: Path, ads: Path) -> dict:
    """Write coverage.csv next to rentals.csv using a graphql_export ads directory."""
    with (snapshot / "rentals.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    wanted = {(building(r["borough"], r["address"]), unit(r["unit"])) for r in rows}
    targets = {key for key, _ in wanted}
    observations = [
        datetime.fromisoformat(r["observed_at"]).astimezone(NY) for r in rows
    ]
    dates = {instant.date() for instant in observations}
    if len(dates) != 1:
        raise ValueError("Compare a single New York day's broker observations")
    day = dates.pop()
    seen = set()
    matches = {}
    # The scheduled runtime is read-only. Keep any spill files with this run.
    with duckdb.connect(
        config={
            "threads": 4,
            "memory_limit": "3GB",
            "temp_directory": str(snapshot / ".duckdb-tmp"),
        }
    ) as db:
        db.execute("SET TimeZone='America/New_York'")
        db.execute(_READS, [str(ads / "run-*/*.parquet"), max(observations)])
        latest = db.execute("SELECT max(fetched)::DATE FROM se").fetchone()[0]
        if latest != day:
            raise ValueError(
                f"StreetEasy export ends {latest}, broker snapshot is {day}"
            )
        # Filter on the small distinct-address set before reading histories into Python.
        streets = {street for _, street in targets}
        addresses = [
            a
            for (a,) in db.execute(
                "SELECT DISTINCT address FROM se WHERE address IS NOT NULL"
            ).fetchall()
            if building("Queens", a)[1] in streets or _street(a) in streets
        ]
        result = db.execute(
            """
            SELECT address, label, zip, listing_id, status, price, opened, closed,
                   fetched::VARCHAR, fetched::DATE = ? AS same_day
            FROM se WHERE address IN (SELECT unnest(?))
            ORDER BY (status='ACTIVE' AND same_day) DESC, opened DESC NULLS LAST,
                     fetched DESC, listing_id DESC
        """,
            [day, addresses],
        )
        while batch := result.fetchmany(5000):
            for (
                address,
                label,
                code,
                lid,
                status,
                price,
                opened,
                closed,
                fetched,
                fresh,
            ) in batch:
                key = building(borough_for_zip(code or ""), address)
                if key not in targets:
                    continue
                seen.add(key)
                identity = (key, unit(label or ""))
                if not label or identity not in wanted or identity in matches:
                    continue
                category = "previous_record"
                if status == "ACTIVE":
                    category = "active" if fresh else "stale_active"
                elif fresh and status == "IN_CONTRACT":
                    category = "in_contract"
                elif not opened:
                    category = "unconfirmed"
                matches[identity] = dict(
                    comparison=category,
                    se_url=f"https://streeteasy.com/rental/{lid}",
                    se_address=address,
                    se_unit=label,
                    se_status=status,
                    se_price=price,
                    se_on_market=opened,
                    se_off_market=closed,
                    se_observed_at=fetched,
                )
    counts = {}
    with (snapshot / "coverage.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                *rows[0],
                "unit_key",
                "comparison",
                "se_url",
                "se_address",
                "se_unit",
                "se_status",
                "se_price",
                "se_on_market",
                "se_off_market",
                "se_observed_at",
            ],
        )
        writer.writeheader()
        for row in rows:
            key = building(row["borough"], row["address"])
            missing = "unit_not_found" if key in seen else "address_not_found"
            match = matches.get((key, unit(row["unit"])), {"comparison": missing})
            counts.setdefault(row["source"], Counter())[match["comparison"]] += 1
            writer.writerow(
                row | {"unit_key": " | ".join((*key, unit(row["unit"])))} | match
            )
    return counts
