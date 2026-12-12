"""Explicitly advertised in-home laundry. This never infers absence of equipment."""

import re

_PAIR = r"(?:w\s*[/&]\s*d|washer\s*(?:and|&|/|\+|-)\s*dryer)"
_HOME = r"(?:unit|apartment|apt|home|suite|residence)"
_MACHINE = rf"(?:{_PAIR}|laundry)"
_MOD = r"(?:full[- ]size[d]?|stacked|stackable|bosch|premium|brand new|new|personal|vented)"
_PLACEMENT = re.compile(
    rf"\b(?:in[- ]{_HOME} (?:{_MOD} ){{0,2}}{_MACHINE}|"
    rf"{_MACHINE} (?:is |located |right )?in[- ](?:the |this |your |each )?{_HOME})\b"
)
_BLOCK = re.compile(
    r"\b(?:shared|communal|laundromat|common laundry|each floor|every floor|down the hall|"
    r"basement laundry|(?:some|most|many|certain|select(?:ed)?|other) (?:of (?:the |our )?)?"
    r"(?:unit|residence|apartment|home)s?|hook[ -]?ups?|connections?|option\w*|"
    r"[a-z-]*install[a-z]*|plumb\w*|coming soon|extra (?:fee|cost|charge)|for a fee|additional|"
    r"rent[a-z]* separately|can be added|available in some|space for|ready for|"
    r"bring your own|your own machine|upon request|at a cost|for rent separately)\b"
)
_CONTRADICTION = re.compile(
    rf"\b(?:not|no|without|except|unless|exclud[a-z]*|lack[a-z]*|doesn.t|isn.t|won.t|non)\b"
    rf"[^.!?;]{{0,55}}\b(?:{_MACHINE}|washer|dryer)\b|"
    rf"\b{_MACHINE}(?: (?:room|facilities))? (?:is |are |located )?"
    r"(?:not|unavailable|excluded|avail\w*|on (?:site|premises|every|each)|"
    r"in (?:the )?(?:building|bldg|basement|hallway|cellar|lobby))\b|"
    r"\b(?:on[- ]site|in[- ]building) laundry\b"
)
_AFTER = re.compile(
    r"^\W*(?:(?:is|are) )?(?:avail\w*|not|for (?:a |an )?(?:fee|extra)|building|service\w*|room for|possible|permitted|allowed|upon request)\b"
)


def candidate(description: str | None) -> str | None:
    """December audit candidate before the fee and invitation checks."""
    if not description:
        return None
    text = " ".join(description.lower().split())
    m = _PLACEMENT.search(text)
    if (
        not m
        or _BLOCK.search(text)
        or _CONTRADICTION.search(text)
        or _AFTER.match(text[m.end() :])
    ):
        return None
    return m.group()


# Two listings put the fee after a period. A third suggests asking how to get
# the equipment. Ignore the amount itself, including in rent-masked copies.
_CONDITIONAL = re.compile(
    rf"\b(?:ask|inquire|enquire|call|contact)\b.{{0,45}}\b(?:get|have|add|about)\b.{{0,25}}\b{_MACHINE}\b"
    rf"|\b{_MACHINE}\b.{{0,45}}\b(?:extra|monthly fee|surcharge|per month|at cost)\b"
    rf"|\b{_MACHINE}\b.{{0,45}}/\s*(?:mo|month)\b"
)


def placement(description: str | None) -> str | None:
    """Research only. Return an explicit placement, never evidence of absence."""
    claim = candidate(description)
    if not claim or _CONDITIONAL.search(" ".join(description.lower().split())):
        return None
    return claim
