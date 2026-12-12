"""Capture public NYC rental cards without turning broker claims into StreetEasy ads."""

import csv
import gzip
import json
import re
import shutil
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import httpx
from bs4 import BeautifulSoup, Tag

from .broker_oxylabs import COMPASS, CORCORAN, SEARCHES, RenderBudget, search_url

EXR = "https://www.exrplatform.com"
DIRECT = {
    "exr": EXR + "/listings/rentals",
    "mns": "https://www.mns.com/mns_listings/rent",
}
URLS = DIRECT | SEARCHES
BOROUGHS = {"Manhattan", "Brooklyn", "Queens", "The Bronx", "Staten Island"}


@dataclass(frozen=True)
class Rental:
    source: str
    source_listing_id: str
    url: str
    address: str
    unit: str
    borough: str
    neighborhood: str
    advertised_rent: Decimal
    bedrooms: float | None
    bathrooms: float | None
    observed_at: str
    page: int
    concession: str = ""
    square_feet: int | None = None
    search: str = ""


def borough_for_zip(code: str) -> str:
    prefix = code[:3]
    if prefix in {"100", "101", "102"}:
        return "Manhattan"
    if prefix in {"110", "111", "113", "114", "116"}:
        return "Queens"
    return {"112": "Brooklyn", "104": "The Bronx", "103": "Staten Island"}.get(
        prefix, ""
    )


def _rent(value: str) -> Decimal:
    price = value.removeprefix("$").replace(",", "")
    if not re.fullmatch(r"\d+(?:\.\d{1,2})?", price) or Decimal(price) <= 0:
        raise ValueError(f"Invalid advertised rent {value!r}")
    return Decimal(price)


def _mns(card: Tag, observed_at: str, page: int) -> Rental | None:
    # The URL sometimes omits the borough. The search text still includes the ZIP.
    link = card.select_one("a[href*='/details/']")
    label = card.select(".list_bar_info h3")
    code = re.search(r"\b\d{5}\b", card["whole"])
    if not link or len(label) < 2 or not code:
        raise ValueError("Missing MNS detail link, address or ZIP")
    url = link["href"]
    if not url.startswith(f"https://www.mns.com/details/{card['id']}/rental/"):
        raise ValueError("Unexpected MNS rental link")
    address, sep, unit = label[1].get_text(strip=True).rpartition(",")
    address = " ".join(address.split())
    borough = borough_for_zip(code[0])
    if not sep or not address.strip() or not unit.strip() or not borough:
        return None
    if address != " ".join(card["data-address"].split()):
        raise ValueError("MNS card addresses disagree")
    return Rental(
        "mns",
        card["id"],
        url,
        address,
        unit.strip(),
        borough,
        card["data-hood"],
        _rent(card["price"]),
        float(card["bed"]),
        float(card["bath"]),
        observed_at,
        page,
        square_feet=int(card["sq"]) if card.get("sq") else None,
    )


def _exr(card: Tag, observed_at: str, page: int) -> Rental | None:
    anchor = card.select_one("a[href^='/listings/']")
    if not anchor:
        raise ValueError("Missing EXR detail link")
    path = anchor["href"]
    listing_id = card["id"].removeprefix("listings-cards-")
    if not listing_id or path.rsplit("/", 1)[-1] != listing_id:
        raise ValueError("EXR listing ID disagrees with detail link")
    fields = list(anchor.stripped_strings)
    if len(fields) < 4 or fields[2] != "per month":
        raise ValueError("Unrecognized EXR rent card")
    label, price, _, *rooms, area = fields
    address, _, unit = label.partition("#")
    unit = unit.lstrip("#").strip()
    neighborhood, _, borough = area.rstrip(",").rpartition(", ")
    if borough.title() == "New York":
        borough = "Manhattan"
    # EXR also advertises storefronts, placeholders and addresses outside NYC.
    if (
        borough not in BOROUGHS
        or not address.strip()
        or not unit
        or re.search(
            r"\b(hold|store|commercial|retail|office|parking|garage)\b", unit, re.I
        )
    ):
        return None
    beds = baths = None
    for field in rooms:
        if field == "Studio":
            beds = 0.0
        elif field.endswith((" Bed", " Beds")):
            beds = float(field.split()[0])
        elif field.endswith((" Bath", " Baths")):
            baths = float(field.split()[0])
        else:
            raise ValueError(f"Unrecognized EXR room count {field!r}")
    deal = card.find(string=re.compile(r"months? free", re.I))
    return Rental(
        "exr",
        listing_id,
        EXR + path,
        address.strip(),
        unit,
        borough,
        neighborhood,
        _rent(price),
        beds,
        baths,
        observed_at,
        page,
        concession=deal.strip() if deal else "",
    )


def _text(card: Tag, selector: str) -> str:
    tag = card.select_one(selector)
    return tag.get_text(" ", strip=True) if tag else ""


def _number(value: str) -> float | None:
    if value == "Studio":
        return 0.0
    match = re.match(r"^([\d,]+(?:\.\d+)?)\b", value)
    return float(match[1].replace(",", "")) if match else None


def _residential(address: str, label: str, borough: str) -> bool:
    # A street-only teaser cannot be used to infer an absent StreetEasy unit.
    return bool(
        borough in BOROUGHS
        and re.match(r"^\d[\dA-Za-z-]*\s+\S", address)
        and label.strip("# ")
        and not re.search(
            r"\b(comm|commercial|medical|office|store|retail|garage|parking)\b",
            label,
            re.I,
        )
    )


def _compass(card: Tag, observed_at: str, page: int) -> Rental | None:
    if re.search(
        r"\b(lease signed|in contract|rented)\b", card.get_text(" ", strip=True), re.I
    ):
        return None
    anchor = card.select_one('a[href^="/homedetails/"]')
    if not anchor or not anchor.p:
        raise ValueError("Missing Compass address or listing link")
    path = anchor["href"]
    match = re.fullmatch(r"/homedetails/[^/]+/([a-zA-Z0-9]+_[pl]id)/?", path)
    if not match:
        raise ValueError("Unknown Compass detail URL")
    address, _, unit = anchor.p.get_text(" ", strip=True).partition(", Unit ")
    zipcode = re.search(r"-NY-(\d{5})/", path)
    borough = borough_for_zip(zipcode[1]) if zipcode else ""
    if not _residential(address, unit, borough):
        return None
    price = _text(card, '[data-testid="cx-react-listingCard-title"]')
    if price in {"-", "Price Upon Request"}:
        return None
    stats = [
        _number(x.get_text(strip=True)) for x in card.select("dd .cx-screenReaderOnly")
    ]
    beds, baths, area = (stats + [None] * 3)[:3]
    return Rental(
        "compass",
        match[1],
        COMPASS + path,
        address,
        unit,
        borough,
        _text(anchor, "p + p"),
        _rent(price),
        beds,
        baths,
        observed_at,
        page,
        square_feet=int(area) if area else None,
    )


def _corcoran(anchor: Tag, observed_at: str, page: int) -> Rental | None:
    card = anchor.parent

    def field(name: str) -> str:
        return _text(card, f'[data-e2e-id="listing-card__{name}"]')

    path = anchor["href"]
    match = re.fullmatch(r"/listing/for-rent/[^/]+/(?:vow/)?(\d+)/regionId/1/?", path)
    if not match:
        raise ValueError("Unknown Corcoran detail URL")
    if re.search(
        r"\b(lease signed|in contract|rented)\b", card.get_text(" ", strip=True), re.I
    ):
        return None
    if field("property-info-summary") in {
        "Professional",
        "Healthcare",
        "Commercial",
        "Retail",
        "Office",
    }:
        return None
    street = field("street")
    if not street:
        raise ValueError("Missing Corcoran address")
    parts = street.rsplit(", ", 2)
    if len(parts) != 3:
        return None
    address, _, unit = parts[0].partition(", ")
    borough = "The Bronx" if parts[1] == "Bronx" else parts[1]
    price = field("price")
    if not _residential(address, unit, borough) or price in {"Price Upon Request", "-"}:
        return None
    baths = _number(field("property-info-baths"))
    half = _number(field("property-info-half-baths"))
    if half:
        baths = (baths or 0) + half / 2
    area = _number(field("property-info-units-of-measure"))
    return Rental(
        "corcoran",
        match[1],
        CORCORAN + path,
        address,
        unit,
        borough,
        field("location"),
        _rent(price),
        _number(field("property-info-bedrooms")),
        baths,
        observed_at,
        page,
        square_feet=int(area) if area else None,
    )


def _has_next(soup: BeautifulSoup, source: str, page: int, cards: int) -> bool:
    if source == "corcoran":
        info = _text(soup, '[data-e2e-id="paginator__paginator-info"]')
        match = re.fullmatch(r"(\d+)-(\d+) of (\d+) items", info.replace(",", ""))
        if not match:
            raise ValueError("Missing Corcoran page range")
        start, end, total = map(int, match.groups())
        # Unrendered HTML contains only the first six cards.
        if (
            start != (page - 1) * 48 + 1
            or end != min(page * 48, total)
            or cards != end - start + 1
        ):
            raise ValueError(
                f"Expected Corcoran page {page}, received {cards} cards for {info}"
            )
        return end < total
    if source.startswith("compass"):
        nav = soup.select_one('nav[aria-label="Page Navigation"]')
        if not nav and page == 1 and source != "compass":
            return False
        active = nav.select_one("a.is-active") if nav else None
        button = nav.select_one('[aria-label="Next Page"]') if nav else None
        if (
            not active
            or active.get("href") != search_url(source, page).removeprefix(COMPASS)
            or not button
        ):
            raise ValueError(f"Expected Compass page {page} for {source}")
        return not button.has_attr("disabled")
    if source == "exr":
        links = [
            a["href"]
            for a in soup.select("a[href]")
            if a.get_text(strip=True) == "Next"
        ]
        if links and set(links) != {f"/listings/rentals?page={page + 1}"}:
            raise ValueError(f"Unexpected EXR next page: {links}")
        return bool(links)
    return False


def parse_page(
    source: str, html: bytes, observed_at: str, page: int
) -> tuple[list[Rental], int, bool]:
    """Return in-scope ads, skipped cards and whether the site offers another page."""
    soup = BeautifulSoup(html, "lxml")
    selector, parse = {
        "exr": ("[id^=listings-cards-]", _exr),
        "mns": (".listings_card", _mns),
        "compass": (".cx-react-listingCard", _compass),
        "corcoran": ('a[href^="/listing/for-rent/"]', _corcoran),
    }[source.split("-")[0]]
    cards = soup.select(selector)
    if not cards:
        raise ValueError(
            f"No {source} cards on page {page}. Check response and markup."
        )
    rows = []
    for card in cards:
        try:
            row = parse(card, observed_at, page)
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"{source} page {page}, card {card.get('id')}: {exc}"
            ) from exc
        if row:
            rows.append(replace(row, search=source))
    return rows, len(cards) - len(rows), _has_next(soup, source, page, len(cards))


def _capture(
    client: httpx.Client,
    source: str,
    page: int,
    output: Path,
    replay: Path | None,
    budget: RenderBudget,
    compress: bool,
) -> tuple[bytes, str]:
    name = f"{source}-{page}.html"
    if replay:
        path = replay / name
        if not path.exists():
            path = replay / (name + ".gz")
        shutil.copy2(path, output / path.name)
        body = path.read_bytes()
        if path.suffix == ".gz":
            body = gzip.decompress(body)
    else:
        if page > 1:
            time.sleep(2)
        if source in SEARCHES:
            body = budget.fetch(client, source, page)
        else:
            response = client.get(URLS[source] + (f"?page={page}" if page > 1 else ""))
            response.raise_for_status()
            body = response.content
        path = output / (name + ".gz" if compress else name)
        path.write_bytes(gzip.compress(body, compresslevel=3) if compress else body)
    return body, datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()


def collect(
    output: Path,
    sources: list[str],
    max_pages: int,
    *,
    replay: Path | None = None,
    daily: bool = False,
) -> dict:
    """Keep a new snapshot. Daily runs retain successful pages if another feed fails."""
    if not sources or set(sources) - URLS.keys() or max_pages < 1:
        raise ValueError(f"Choose from {', '.join(URLS)} and a positive page limit")
    output.mkdir(parents=True, exist_ok=False)
    listings = {}
    report = {}
    budget = RenderBudget(100)
    with httpx.Client(timeout=30) as client:
        for source in dict.fromkeys(sources):
            counts = Counter(pages=0, listings=0, skipped=0, duplicates=0)
            limit = max_pages
            if daily:
                limit = min(
                    limit, {"exr": 80, "corcoran": 70, "compass": 12}.get(source, 3)
                )
            before = budget.attempts
            more = True
            seen = set()
            error = None
            try:
                for page in range(1, limit + 1):
                    body, observed = _capture(
                        client, source, page, output, replay, budget, daily
                    )
                    rows, skipped, more = parse_page(source, body, observed, page)
                    ids = {r.source_listing_id for r in rows}
                    if ids and ids <= seen:
                        raise ValueError(f"{source} repeated an entire page")
                    seen.update(ids)
                    size = len(listings)
                    for row in rows:
                        listings.setdefault((row.source, row.source_listing_id), row)
                    added = len(listings) - size
                    counts.update(
                        pages=1,
                        skipped=skipped,
                        duplicates=len(rows) - added,
                        listings=added,
                    )
                    if not more:
                        break
                if not seen and source in {"exr", "mns", "compass", "corcoran"}:
                    raise ValueError(f"No usable {source} rentals")
            except (ValueError, RuntimeError, httpx.HTTPError, OSError) as exc:
                if not daily:
                    raise
                error = f"{type(exc).__name__}: {exc}"
            info = dict(
                counts,
                truncated=more,
                search_url=URLS[source],
                submissions=budget.attempts - before,
            )
            if error:
                info["error"] = error
            report[source] = info
            if daily:
                print(source, json.dumps(info), flush=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if not listings:
        raise ValueError("No usable broker rentals")
    with (output / "rentals.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=Rental.__dataclass_fields__)
        writer.writeheader()
        writer.writerows(asdict(r) for r in listings.values())
    return report
