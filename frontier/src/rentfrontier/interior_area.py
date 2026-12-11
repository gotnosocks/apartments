"""Read a single, explicitly attributed apartment area, without price or history.

For retrospective feature experiments only. Never overwrite an observed size.
"""

import html
import re

UNIT = r"(?:sq(?:uare)?[. ]*(?:ft|feet|foot)|sf)\b"
AREA = re.compile(rf"(?<![\w.,$])([1-9]\d{{0,2}},\d{{3}}|[1-9]\d{{1,5}})\s*{UNIT}")
HOME = r"(?:apartment|apt\.?|home|residence|unit|loft|duplex|condo(?:minium)?|studio|penthouse|townhouse|flat)"
BED = r"(?:(?:[1-5]|one|two|three|four|five)[ -]*(?:br|bed(?:room)?s?))"
AFTER = re.compile(
    rf"^[ .,:()/-]*(?:{HOME}\b|{BED}\b|(?:of )?(?:interior|indoor|livable|living|usable|interior living|indoor living) (?:space|area)\b)"
)
BEFORE = re.compile(
    rf"\b(?:{HOME}|{BED}|interior(?: area| space)?|living (?:area|space))\s*(?:(?:is|has|offers|features|measures|with|boasts|spans|of|at|totaling|measuring|featuring|spanning|approximately|approx\.?|about)\s+){{0,3}}[ (:=,-]*$"
)
OTHER = re.compile(
    r"\b(?:terrace|outdoor|exterior|balcon(?:y|ies)|yard|garden|roof(?:top|deck)?|patio|deck|courtyard|amenit(?:y|ies)|lobby|fitness|gym|club|lounge|pool|spa|playroom|playground|retail|park|storage|basement|cellar|garage|commercial|lot|backyard|recreation|office space|shared space|building area|combined|common space|indoor/outdoor|sundeck|recreational)\b"
)
APPROX = re.compile(
    r"(?:\b(?:more than|less than|up to|over|nearly|at least|from|between|under|almost|above|exceeding|starting at)|\d[\d,]*\s*(?:to|[-–—/])|\$)\s*$"
)
MULTI = re.compile(
    r"\b(?:floor plans|units available|apartments available|different layouts|ranging from|per floor|multiple units|various layouts|choose from|room for rent|private room in|roommates? wanted|per room|room only|shared apartment)\b"
)


def interior_area(text: str | None, bedrooms: float) -> int | None:
    """Square feet claimed for this home. Abstain on competing measurements."""
    if not text:
        return None
    s = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).lower().split())
    matches = list(AREA.finditer(s))
    if len(matches) != 1 or MULTI.search(s):
        return None
    m = matches[0]
    value = int(m[1].replace(",", ""))
    if not (max(250, 150 * bedrooms) <= value <= min(4000, 1250 + 650 * bedrooms)):
        return None
    before = s[max(0, m.start() - 75) : m.start()]
    after = s[m.end() : m.end() + 75]
    if APPROX.search(before) or OTHER.search(before[-38:]) or OTHER.search(after[:44]):
        return None
    if not (AFTER.search(after) or BEFORE.search(before)):
        return None
    return value
