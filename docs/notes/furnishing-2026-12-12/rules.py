"""Frozen, conservative routes for furnished outdoor amenities and mandatory unit offers."""

import re

AMENITY = re.compile(
    r"\bfully[ -]furnished(?:,? (?:and )?landscaped)? "
    r"(?:(?:\d{1,2}(?:st|nd|rd|th)[ -]floor|[\d,]{3,6} ?sf) )?"
    r"(?:(?:communal|shared|outdoor|private|common) )?"
    r"(?:roof[ -]?(?:top[ -]?)?(?:decks?|terraces?|gardens?|patios?|lounges?)|"
    r"roof[ -]?top|sun[ -]?decks?|decks?|terraces?|patios?|courtyards?)\b"
    r"(?![ -]+(?:apartments?|studios?|lofts?|homes?|condos?|units?|residences?|penthouses?|duplex|[0-9]|one|two|three|bedrooms?|suites?)\b)"
)
MORE = re.compile(r"\b(?:blueground|furnish\w*|furniture)\b")
REQUIRED = re.compile(
    r"\b(?:furnished[ -]+only|only (?:(?:available|offered|rented|as|comes|being offered|being rented|fully) ){0,3}furnished|must be (?:rented )?furnished)\b"
)


def scope(text):
    text = text.lower()
    rest, n = AMENITY.subn(" ", text)
    return bool(n) and not MORE.search(rest)
