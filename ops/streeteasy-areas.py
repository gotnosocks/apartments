# /// script
# requires-python = ">=3.12"
# dependencies = ["shapely>=2.1"]
# ///
"""Write the Neighborhoods page's file of StreetEasy area boundaries.

    uv run ops/streeteasy-areas.py RESPONSE.json --fetched YYYY-MM-DD

RESPONSE.json is api-v6.streeteasy.com's answer to

    { areas { id name numericId parentId geometry { encodedBoundary } } }

Each boundary is one ring in Google's encoded polyline format (5 decimals), which the page
decodes itself, so the output keeps StreetEasy's string untouched. This script adds what needs
geometry: a point to hang the label on (inside the area, and outside its child areas unless they
cover it) and a color index that differs from every area it touches.
"""

import argparse
import json
from pathlib import Path

import shapely
from shapely.geometry import Polygon

OUT = Path(__file__).parents[1] / "src/apartments/site/static/streeteasy-areas.json"
ROOTS = {
    100: "Manhattan",
    300: "Brooklyn",
    400: "Queens",
    200: "Bronx",
    500: "Staten Island",
    1000000: "New Jersey",
}
# Search groupings that hold neighborhoods and are not one: StreetEasy's "All Downtown" and the
# like, and Staten Island's shores.
GROUPS = {102, 119, 135, 139, 144, 501, 502, 503, 504, 505}
COLORS = 7
COVERED = 0.1  # an area with less than this of itself outside its child areas
TOUCH_DEG = 0.0003  # about 30 m: neighbors' borders do not always meet exactly
LABEL_TOLERANCE_DEG = 0.0002


def decode(encoded: str) -> list[tuple[float, float]]:
    """An encoded polyline as (longitude, latitude) points."""
    points, at, lat, lon = [], 0, 0, 0
    while at < len(encoded):
        steps = []
        for _ in range(2):
            value = shift = 0
            while True:
                byte = ord(encoded[at]) - 63
                at += 1
                value |= (byte & 31) << shift
                shift += 5
                if byte < 32:
                    break
            steps.append(~(value >> 1) if value & 1 else value >> 1)
        lat, lon = lat + steps[0], lon + steps[1]
        points.append((lon / 1e5, lat / 1e5))
    return points


def convert(areas: list[dict], fetched: str) -> dict:
    by_id = {a["numericId"]: a for a in areas}

    def ancestors(area: dict) -> list[int]:
        out = []
        while (parent := area["parentId"]) is not None:
            out.append(parent)
            area = by_id[parent]
        return out

    shapes, kept = {}, []
    for a in areas:
        key, above = a["numericId"], ancestors(a)
        root = next((r for r in above if r in ROOTS), None)
        if root is None or key in GROUPS:
            continue
        shapes[key] = Polygon(decode(a["geometry"]["encodedBoundary"]))
        inside = [p for p in above if p not in ROOTS and p not in GROUPS and p != 1]
        kept.append((a, ROOTS[root], inside))
    # Parents first, so the page paints a child area over the area it lies in.
    kept.sort(key=lambda k: (len(k[2]), -shapes[k[0]["numericId"]].area, k[0]["id"]))

    colors: dict[int, int] = {}
    out = []
    for a, borough, inside in kept:
        key = a["numericId"]
        near = {
            colors[k] for k in colors if shapes[k].distance(shapes[key]) < TOUCH_DEG
        }
        used = list(colors.values())
        free = [c for c in range(COLORS) if c not in near] or list(range(COLORS))
        colors[key] = min(free, key=lambda c: (used.count(c), c))
        own = shapes[key]
        for other, _, above in kept:
            if key in above:
                own = own.difference(shapes[other["numericId"]])
        covered = own.area < COVERED * shapes[key].area
        if covered:
            own = shapes[key]
        largest = max(getattr(own, "geoms", [own]), key=lambda g: g.area)
        label = shapely.maximum_inscribed_circle(
            largest, tolerance=LABEL_TOLERANCE_DEG
        ).coords[0]
        out.append(
            {
                "id": key,
                "name": a["name"],
                "borough": borough,
                "inside": inside[0] if inside else None,
                "color": colors[key],
                "covered": covered,
                "label": [round(label[0], 5), round(label[1], 5)],
                "boundary": a["geometry"]["encodedBoundary"],
            }
        )
    return {"source": "api-v6.streeteasy.com", "fetched": fetched, "areas": out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("response", type=Path)
    parser.add_argument("--fetched", required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    areas = json.loads(args.response.read_text())["data"]["areas"]
    data = convert(areas, args.fetched)
    args.out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"{len(data['areas'])} areas, {args.out.stat().st_size:,} bytes: {args.out}")


if __name__ == "__main__":
    main()
