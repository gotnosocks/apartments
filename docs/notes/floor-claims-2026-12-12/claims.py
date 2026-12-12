"""Look for the advertised floor of one apartment. Never infer from flights alone."""

from __future__ import annotations

import html
import re

ORDINALS = (
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
)
ORD = re.compile(
    r"(?<![\d.#/-])\b(?P<n>[1-9][0-9]?(?P<suffix>st|nd|rd|th)|"
    + "|".join(ORDINALS)
    + r")[- ]+floor\b"
)
FLIGHT = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine)[- ]+flights?\b"
)
OTHER = re.compile(
    r"\b(?:duplex|triplex|multi[- ]?(?:level|unit)|two[- ]levels?|floor[s]? (?:are|available)|ground[- ]floor|basement|cellar|mezzanine|live[ /-]work|also available|other (?:units?|apartments?)|penthouse|commercial|office space|garden unit|roommate|room for rent|several (?:units?|apartments?)|\d+[ -]?story (?:walk|building))\b"
)
OBJECT = r"(?:apartment|apt\.?|unit|residence|loft|flat|home|condo|studio|one[- ]bedroom|two[- ]bedroom|three[- ]bedroom|[1-5][ -]?(?:bed(?:room)?|br))"
AMENITY = re.compile(
    r"\b(?:gym|fitness|lounge|deck|pool|rooftop|roof|terrace|garden|playroom|laundry|bike|bicycle|amenit\w*|storage|parking|elevator|courtyard|garage|retail|gallery|conference|landscaped|doorman|concierge|shared|common|outdoor|grill|recreation|level|club|pet|treatment|office|commercial|sunroom|skyline|lobby)\b"
)
PLACED = re.compile(
    r"\b(?:located|situated|perched|nestled|positioned|set|sitting|residing|found|sits|resides|occupies|occupying|located high|positioned high|tucked away) (?:on |at )?(?:(?:the|a|an) )?(?:entire )?$"
)
SUBJECT = re.compile(
    r"\b"
    + OBJECT
    + r" (?:is |located |is located |sits |nestled |perched )?(?:on |at )?(?:the |a |an )?(?:entire )?$"
)
DIRECT = re.compile(
    r"^[ -]+(?:walk[- ]?up |front |rear |spacious |renovated |floor[- ]?through |corner |sunny |bright |luxury |full[- ]floor )?"
    + OBJECT
    + r"\b"
)
WALK = re.compile(r"^[- ,]+(?:walk[- ]?up|walkup)\b")
DIRECT_TAIL = re.compile(
    r"^ *(?:[.,:!()\-/]|$|of (?:a |an |this |the )|with |in (?:a |an |this |the )|and |walk[- ]?up|facing )"
)
MULTI = re.compile(
    r"\b(?:floor (?:no\.? |number |#)?\d{1,2}|\d+(?:st|nd|rd|th)?[- ]+floors|(?:first|second|third|fourth|fifth|\d+(?:st|nd|rd|th)) (?:and|or|&|to) (?:the )?(?:first|second|third|fourth|fifth|\d+(?:st|nd|rd|th)))\b"
)


def plain(text):
    return " ".join(
        html.unescape(re.sub(r"<[^>]{1,300}>", " ", text))
        .lower()
        .replace("–", "-")
        .replace("—", "-")
        .split()
    )


def number(m):
    n = m["n"]
    if n in ORDINALS:
        return ORDINALS.index(n) + 1
    value = int(n[:-2])
    suffix = (
        "th"
        if 10 < value % 100 < 14
        else {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")
    )
    return value if m["suffix"] == suffix and value <= 80 else None


def stated(text):
    if not text:
        return
    s = plain(text)
    matches = list(ORD.finditer(s))
    if len(matches) != 1 or OTHER.search(s) or MULTI.search(s):
        return
    m = matches[0]
    level = number(m)
    if not level:
        return
    before = s[max(0, m.start() - 100) : m.start()]
    after = s[m.end() : m.end() + 95]
    # Never read "forty second floor" as 2. Treat flights as a veto, not a source.
    if re.search(
        r"\b(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[ -]$", before
    ):
        return
    if FLIGHT.search(s):
        return
    if re.search(
        r"\b(?:units|apartments|amenities|facilities) (?:are |is )?(?:all )?(?:located |situated )?on (?:the )?$",
        before,
    ):
        return
    clause = re.split(r"[.!?;]", before)[-1]
    if AMENITY.search(clause) or re.search(
        r"\b(?:views? (?:from|of)|access to|leads? to|steps? (?:to|from)|from|up to|use of|on each|reaches) (?:the |a )?$",
        before,
    ):
        return
    if DIRECT.match(after):
        return level, "direct"
    if not DIRECT_TAIL.match(after):
        return
    if (
        WALK.match(after)
        and level >= 2
        and not re.match(r"^[- ,]+walk[- ]?up (?:building|house)\b", after)
    ):
        return level, "walk"
    if AMENITY.search(re.split(r"[.,!?;]", after)[0][:28]):
        return
    if SUBJECT.search(before):
        return level, "subject"
    if PLACED.search(before):
        return level, "placed"
