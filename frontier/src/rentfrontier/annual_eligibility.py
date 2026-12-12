"""Stricter source gate after a failed review of apparent 12-month incentives.

False negatives are intentional. Do not interpret dated advertising as an
unconditional offer. Stated conditions may be far from the words 'free rent'.
"""

import re

from .net_months import masked

CALENDAR = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DATE = re.compile(
    rf"\b(?:0?[1-9]|1[012])[/.-](?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\b|"
    rf"\b{CALENDAR}[. ,/-]*\d|\b(?:by|until|in|for|before|prior to|through|on)\s+{CALENDAR}\b|"
    r"\b\d{1,2}(?:st|nd|rd|th)\s+(?:or (?:earlier|sooner|prior|before)|move|start)",
    re.I,
)
CONDITION = re.compile(
    r"\b(?:asap|immediat\w*|commenc\w*|limited[ -]time|offer (?:ends|valid)|expir\w*|"
    r"subject to|contingent|deadline|earlier|sooner|or before|move[ -]?in only|"
    r"select(?:ed)? (?:lease|terms?|units?|apartments?|layouts?|buildings?|residences?|homes?)|"
    r"new (?:residents?|tenants?|leases?|renters?|customers?|applicants?)|"
    r"eligible|qualified (?:renters?|tenants?|applicants?)|qualifying|restrictions apply|"
    r"leases? (?:starting|beginning|signed)|start date|(?:only )?if (?:leased|signed|rented)|"
    r"month[ -]to[ -]month|flexible (?:lease|term)|13th month|thirteenth month)\b",
    re.I,
)
ANNUAL = re.compile(
    r"\b(?:(?:12|twelve)[ -]*(?:mo(?:nth)?s?)|(?:1|one)[ -]*(?:year|yr))\b", re.I
)


def eligible(text: str | None) -> bool:
    """An additional veto only. Require the independent exact amount parser first."""
    if not text:
        return False
    s = " ".join(re.sub("[‐‑‒–—―]", "-", masked(text)).split())
    return bool(ANNUAL.search(s) and not DATE.search(s) and not CONDITION.search(s))
