"""Detect an explicitly advertised half bedroom below an integer listing count.

Opt-in research feature. Keep the source bedroom count and set the existing
smaller-layout indicator only when the text describes one unambiguous layout.
"""

from __future__ import annotations

import html
import re

from . import b0bedtext

BEDROOM = r"(?:bed(?:[ -]?rooms?)?s?|brs?|bds?|bdrms?|bedrms?)\b"
HALF = re.compile(rf"(?<![\w.$,/#-])([1-4])(?:\.5|\s*½|\s+1/2)[ -]*{BEDROOM}")
INTEGER = re.compile(rf"(?<![\w./])(?:[0-6]|one|two|three|four|five|six)[ -]*{BEDROOM}")
INVENTORY = re.compile(
    r"\b(?:choose from|floor plans|units available|apartments available|several units|other apartments|"
    r"multiple (?:units|layouts|apartments)|starting (?:at|from)|various (?:sizes|layouts)|"
    r"ranging from|available units|room for rent|per room|shared apartment|looking for (?:a )?roommate)\b"
)
BEFORE = re.compile(
    r"(?:\b(?:not|no|without|up to|from|other|another|bath(?:room)?s?|ba)\s*[:=-]?|"
    r"(?:\b[0-6]|\bone|\btwo|\bthree|\bfour|\bfive)(?:\.5)?\s*(?:to|through|or|and|[-/,;&+])|[$#])\s*$"
)


def stated_half(text: str | None, bedrooms: float) -> float | None:
    if not text:
        return None
    clean = b0bedtext.plain(html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()
    hits = list(HALF.finditer(clean))
    if not hits or INVENTORY.search(clean):
        return None
    if any(
        int(m[1]) + 1 != bedrooms or BEFORE.search(clean[: m.start()]) for m in hits
    ):
        return None
    rest = HALF.sub(" ", clean)
    if INTEGER.search(rest) or re.search(
        r"\bstudios?\b|\b(?:flex|convertible|junior)\s*\d", rest
    ):
        return None
    return bedrooms - 0.5
