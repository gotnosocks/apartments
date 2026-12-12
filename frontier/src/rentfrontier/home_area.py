"""Conservative, row-local interior area claims for source-quality experiments.

The parser does not see the listing price, its model rank or any other ad.
The caller must preserve structured sizes and keep these claims out of all
historical and cross-apartment fills.
"""

import html
import math
import re

from .interior_area import AFTER, APPROX, BED, BEFORE, HOME, MULTI, OTHER

MEASURE = re.compile(
    r"(?<![\w.,$])([1-9]\d{0,2},\d{3}|[1-9]\d{1,5})"
    r"\s*(\+?)\s*-?\s*(?:sq(?:uare)?[. -]*f(?:ee|oo)?t|s\.?\s?f|ft²)\b"
)
EXTERNAL = re.compile(
    r"\b(?:roof[ -]?top|back[ -]?yard|terraces?|gardens?|balconies|decks?|yards?|"
    r"verandas?|porch|patios?|loggia|landscap\w*|greenspace|residents?|resident.s|skyline lounge|"
    r"supermarket|grocery|concierge desk|wellness|co-?working|yoga|workout|barbecue|cabanas?|"
    r"community|dog run|facilities|clubhouse|communal|squash|basketball|spa|entertainment center|"
    r"play area|multipurpose|entire building|storefront|retail|amenity|amenities|common areas?|"
    r"shared|public|tenants|tenant.s|sports|art studio|dance studio|club room|media room|"
    r"attic|additional|extra space|rec(?:reation)? room|lower floor|loft space|bonus space|"
    r"indoor and outdoor|rear court|roof[ -]?deck|basements?|lower level|storage|ballroom)\b"
)
MULTIPLE = re.compile(
    r"\b(?:starting (?:from|at)|ranging|several (?:layouts|units)|various (?:layouts|units)|"
    r"availability varies|multiple (?:apartments|layouts)|spaces? available|individual rooms?|"
    r"also available as|ask about|separate entrance for|room for rent|room share|per person|private rooms?|per bedroom|shared kitchen)\b"
)
ANCHOR = re.compile(
    rf"\b(?:{HOME}|{BED}|bedrooms?|floor ?plan|interior|living (?:space|area)|"
    r"sprawling|spacious|layout|pre[ -]?war|one[ -]?br|two[ -]?br|loft[ -]?like)\b"
)
NONHOME = re.compile(
    r"\b(?:bedroom|living room|dining room|kitchen|bathroom|closet|office|rec room|den|mezzanine)"
    r"\s*(?:is|of|measures|measuring|with|has|offers|:|at)?[ (:=-]*$"
)
ONE_ROOM = re.compile(
    r"^[ .,:()/-]*(?:(?:primary|master|main|second|first|spacious|large|convertible|2nd|3rd|1st) )*(?:bedroom|living room|dining room|eat.in kitchen|kitchen|closet|office|private room|mezzanine)\b"
)
LIMIT = re.compile(
    r"(?:[<>~+]|\b(?:min(?:imum)?|max(?:imum)?|close to|or more|around|from|approx(?:imately)?\.?|about)|\d+[,.]?\d*\s*(?:and|or|to|[-/]))\s*$"
)


def home_area(text: str | None, bedrooms: float | None) -> int | None:
    """Return one exact interior claim in square feet or abstain."""
    if not text or bedrooms is None or not math.isfinite(bedrooms) or bedrooms < 0:
        return None
    s = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).lower().split())
    s = re.sub("[‐‑‒–—―]", "-", s)
    matches = list(MEASURE.finditer(s))
    if len(matches) != 1 or MULTI.search(s) or MULTIPLE.search(s):
        return None
    m = matches[0]
    value = int(m[1].replace(",", ""))
    if m[2] or not max(250, 160 * bedrooms) <= value <= min(
        4000, 1250 + 650 * bedrooms
    ):
        return None
    before = s[max(0, m.start() - 95) : m.start()]
    after = s[m.end() : m.end() + 95]
    if (
        APPROX.search(before)
        or LIMIT.search(before)
        or re.match(r"^\s*(?:\+|or (?:more|less)|to \d)", after)
    ):
        return None
    if (
        OTHER.search(before[-48:])
        or OTHER.search(after[:62])
        or EXTERNAL.search(before[-60:])
        or EXTERNAL.search(after[:66])
    ):
        return None
    if re.search(
        r"\b(?:primary|master|second|third|main|kids?) bedroom.{0,18}$", before
    ):
        return None
    if ONE_ROOM.search(after) or (NONHOME.search(before) and not BEFORE.search(before)):
        return None
    if (
        AFTER.search(after)
        or BEFORE.search(before)
        or ANCHOR.search(before[-56:])
        or ANCHOR.search(after[:52])
    ):
        return value
    return None
