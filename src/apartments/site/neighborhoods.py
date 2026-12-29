"""StreetEasy's neighborhood areas, as `ops/streeteasy-areas.py` wrote them for the map page."""

import functools
import json
from pathlib import Path

PATH = Path(__file__).parent / "static" / "streeteasy-areas.json"
BOROUGH_ORDER = (
    "Manhattan",
    "Brooklyn",
    "Queens",
    "Bronx",
    "Staten Island",
    "New Jersey",
)


@functools.cache
def load() -> dict:
    return json.loads(PATH.read_text())


def by_borough() -> list[tuple[str, list[dict]]]:
    """Each borough with its areas in name order, for the page's list."""
    areas = sorted(load()["areas"], key=lambda a: a["name"])
    return [(b, [a for a in areas if a["borough"] == b]) for b in BOROUGH_ORDER]
