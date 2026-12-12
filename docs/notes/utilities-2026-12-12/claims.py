"""Identify explicit recurring responsibilities in a single rental advertisement.

Return at most one claim. No interpretation of rent or undocumented charges.
"""

import html
import re

CONNECT = r"(?: *, *(?:(?:&|and) )?| (?:&|and|plus|\+) | */ *)"
ITEM = r"(?:heat(?:ing)?|hot water|cold water|water|cooking gas|gas|electricity|electric|internet|cable)"
SERVICES = rf"{ITEM}(?:{CONNECT}{ITEM}){{0,6}}"
INCLUDED = re.compile(rf"\b(?P<list>all utilities|{SERVICES}) (?:is |are )?included\b")
INCLUDES = re.compile(
    rf"\b(?:rent(?:al price)?|monthly payment|monthly price) includes? (?:the cost of )?(?P<list>all utilities|{SERVICES})\b"
)
TENANT = re.compile(
    r"\b(?:tenants?|renters?|lessees?) (?:(?:will |must |shall )?(?:pay[s]?|cover[s]?) |(?:is |are |will be )?responsible )(?:(?:separately )?for )?(?:(?:their |the )?(?:own )?)all (?:their |own )?utilities\b|\bno utilities (?:are )?included\b|\ball utilities (?:are )?not included\b"
)
LIMIT = re.compile(
    r"\b(?:additional.{0,35}(?:electric|utilities)|electric(?:ity)? (?:bill|charge|fee|surcharge)|all utilities (?:but|apart)|excepting|excluding|excludes?|except(?:ions?)?|credit for|capped|surcharge|allowance|for (?:the )?first|for (?:one|two|three|six|\d+) months?|subject to|up to|additional (?:cost|fee|charge)|utility (?:package|fee|surcharge|charges?)|utilities (?:package|fee|surcharge|charges?)|utilities for|utilities extra|separate (?:monthly )?(?:fee|charge)|usage fee|included for|included at|included with (?:a |an )?fee|roommate|room for rent|per room)\b"
)
NEGATIVE = re.compile(
    r"\b(?:not included|no utilities|not including|utilities? (?:are )?(?:separate|paid|not)|pays? (?:for )?(?:your |their |own |the )?(?:heat|electric|utilities)|responsible for (?:the |their |own )?(?:heat|electric|utilities)|(?:heat|electricity|electric|utilities) (?:is |are )?(?:additional|separate|extra|not|excluded)|plus utilities|metered separately|separately metered)\b"
)
BAD_PREFIX = re.compile(
    r"\b(?:not|no|never|excludes?|except|without|plus|only|no (?:gas|heat|electricity) or|may be|may|can be|can|does not|doesn't|separate|additional|extra|if|isn't) *$"
)
BAD_SUFFIX = re.compile(
    r"^ *(?:\b(?:stoves?|ranges?|ovens?|fireplaces?|heaters?|flooring|on select|only if|unless|up to|at|for|except|excluding|with (?:a|an) (?:separate|monthly)|in (?:the )?(?:maintenance|common|fee|charge|utility|monthly fee))\b|\$)"
)
ONLY_HEAT = re.compile(r"\bheat(?:ing)?\b")
POWER = re.compile(r"\belectric(?:ity)?\b")


def classify(text):
    if not text:
        return None
    s = " ".join(html.unescape(re.sub(r"<[^>]{1,250}>", " ", text)).lower().split())
    if LIMIT.search(s):
        return None
    own = TENANT.search(s)
    claims = []
    for pattern in (INCLUDED, INCLUDES):
        for m in pattern.finditer(s):
            before = s[max(0, m.start() - 44) : m.start()]
            after = s[m.end() : m.end() + 60]
            if BAD_PREFIX.search(before) or BAD_SUFFIX.search(after):
                return None
            item = m["list"]
            if item == "all utilities" or POWER.search(item):
                claims.append("power")
            elif ONLY_HEAT.search(item):
                claims.append("heat")
            else:
                claims.append("other")
    if own:
        if re.search(
            r"\b(?:except|but|excluding|besides|other than|minus|save for|free gas|free heat|free electricity)\b",
            s[own.start() : own.end() + 45],
        ):
            return None
        if claims or re.search(
            r"\binclud(?:es?|ed|ing)\b.{0,25}\b(?:heat|electricity|gas|water)\b", s
        ):
            return None
        return "separate"
    if not claims or NEGATIVE.search(s):
        return None
    if "power" in claims:
        return "power"
    if "heat" in claims:
        return "heat"
    return None
