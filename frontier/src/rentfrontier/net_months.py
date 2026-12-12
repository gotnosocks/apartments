"""Find a single explicit free-rent amount tied to a net-effective claim.

This reads the description alone. It cannot establish the net amount due
or whether a page price is gross. Use only as supplementary metadata where
structured terms are absent. It must never trigger a second discount.
"""

import html
import math
import re

from . import b0freetext

# Broad DuckDB prefilter shared by the archive checks and the dataset builder.
PREFILTER = r"(?i)\b(?:nett?[ -]*(?:effective|rent|price|rate|pricing)|ner)\b"
OFFER = r"(?i)\b(?:free|concessions?|complimentary|waived|abatement|on\s+us)\b"
MONEY = re.compile(
    r"(?i)(?:\$\s*|USD\s*)\d[\d,]*(?:\.\d+)?k?|(?<![\d.])\b(?:\d{1,3},\d{3}|\d{3,}|\d+(?:\.\d+)?k)\b"
)
EXCLUDE = re.compile(
    r"\b(?:no longer|not available|expired|not applicable|exclud(?:es|ed|ing)|"
    r"up to|as much as|select (?:units|apartments|homes|residences|layouts)|"
    r"qualif(?:ying|ied) applicants|other (?:units|apartments|layouts) available|"
    r"terms (?:may )?vary|multiple (?:units|apartments)|subject to (?:change|approval)|"
    r"not (?:included|reflected|factored|calculated)|in lieu of|"
    r"(?:sign|move[ -]?in|lease|rent|apply)(?:ing|ed|s)? (?:before|by|prior to)|"
    r"must (?:sign|move|take)|if you (?:sign|lease|rent|move)|"
    r"(?:price|rent|rate|pricing) (?:shown|listed|advertised|displayed) (?:is )?(?:the )?gross)\b",
    re.I,
)


def masked(text: str) -> str:
    """Replace amounts before offer parsing. Keep month counts and lease terms."""
    clean = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return MONEY.sub("$0", clean)


def net_months(text: str | None, *, annual_only: bool = False) -> float | None:
    """Advertised free months, in half-month steps. Never infer a missing term."""
    if not text or not re.search(PREFILTER, text) or not re.search(OFFER, text):
        return None
    s = masked(text)
    if EXCLUDE.search(s) or not b0freetext.NET.search(s):
        return None
    offers = b0freetext.statements(s)
    if len(offers) != 1 or b0freetext.basis_stated(s, offers) != "net":
        return None
    months, term, kind, _ = b0freetext.parse(s, offers)
    if kind != "exact" or not 0.5 <= months <= 4 or not (2 * months).is_integer():
        return None
    if annual_only and term != 12:
        return None
    if math.isfinite(term) and not 12 <= term <= 24:
        return None
    return months
