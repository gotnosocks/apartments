"""Mark only ads that explicitly include heat without an all-utilities or power claim.

False includes unknown, unsupported and conflicting terms. This is a feature
of the offer text, never an estimate of what a tenant pays for heating.
"""

import html
import re

POSSIBLE = (
    r"(?i)\b(?:heating|heat|hot water|gas|electricity|electric|utilities|utility)\b"
)
BILL = r"(?i)\b(?:includ(?:e[ds]?|ing)|pay(?:s|ing)?|responsible|covered|extra|separate(?:ly)?|own|plus|additional|excluding|except|free)\b"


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


def heat_included(text: str | None) -> bool:
    if not text or "includ" not in text.lower():
        return False
    s = " ".join(html.unescape(re.sub(r"<[^>]{1,250}>", " ", text)).lower().split())
    if LIMIT.search(s):
        return False
    if TENANT.search(s) or NEGATIVE.search(s):
        return False
    found = False
    for pattern in (INCLUDED, INCLUDES):
        for m in pattern.finditer(s):
            before = s[max(0, m.start() - 44) : m.start()]
            after = s[m.end() : m.end() + 60]
            if BAD_PREFIX.search(before) or BAD_SUFFIX.search(after):
                return False
            item = m["list"]
            if item == "all utilities" or POWER.search(item):
                return False
            if ONLY_HEAT.search(item):
                found = True
    return found
