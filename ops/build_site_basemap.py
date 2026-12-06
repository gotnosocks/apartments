#!/usr/bin/env python3
"""Build the Deals map's compact offline basemap, `src/apartments/site/static/nyc-basemap.json`.

The map draws its own vector basemap from local NYC data, so the site's strict
Content-Security-Policy stays intact (no external tiles, no CDN). This script projects
every shape into the exact SVG pixel grid that `static/deals-map.js` uses for the deal
pins, and stores each layer compactly:

* `coastlines`: the five borough shorelines, Douglas-Peucker simplified at 0.0009 deg,
  with islets smaller than 0.003 deg dropped.
* `parks`: parks of 15 acres or more, simplified at 0.0006 deg.
* `streets`: major avenues and crosstown streets (`rw_type = '1'`, width >= 48 ft) as
  start-to-end segments of at least 0.8 SVG px, joined into one path string.
* `subways`: MTA subway complexes, deduplicated by `complex_id` as `[x, y, name, routes]`.

`proj` carries the projection constants (`lat0`, the bounding box, `w`, `h`,
`px_per_lon`, `px_per_lat`), so the page can project any `(lat, lon)` into the same
pixels with no drift: `x = (lon - lon_min) * px_per_lon`,
`y = (lat_max - lat) * px_per_lat`.

Usage:
    .venv/bin/python ops/build_site_basemap.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import duckdb

BOROUGHS_JSON = Path(
    "/data1/apartments/external/building-parks/20261022-ec936683/boroughs.json"
)
PARKS_PARQUET = Path("/data1/apartments/external/parks/20261022-ec93668/parks.parquet")
BASEMAP_PARQUET = Path(
    "/data1/apartments/external/basemap/20261016-5f07157-all/basemap.parquet"
)
SUBWAY_PARQUET = Path(
    "/data1/apartments/external/subway/20260929-8e7c364/subway.parquet"
)
OUT = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "apartments"
    / "site"
    / "static"
    / "nyc-basemap.json"
)

# Exact metric equirectangular grid at lat0: one pixel scale per axis, chosen so the
# viewport is exactly `w` by `h` px. deals-map.js reads these same numbers from `proj`.
LAT0 = 40.71
LON_MIN, LON_MAX = -74.265, -73.695
LAT_MIN, LAT_MAX = 40.490, 40.920
W, H = 820.0, 815.1
PX_PER_LON = W / (LON_MAX - LON_MIN)
PX_PER_LAT = H / (LAT_MAX - LAT_MIN)

SHORE_TOL = 0.0009
ISLET_TOL = 0.003
PARK_TOL = 0.0006
PARK_MIN_ACRES = 15.0
STREET_MIN_WIDTH = 48.0
STREET_MIN_PX = 0.8


def project(lon: float, lat: float) -> tuple[float, float]:
    """Project a longitude and latitude into the basemap's SVG pixel grid."""
    return (lon - LON_MIN) * PX_PER_LON, (LAT_MAX - lat) * PX_PER_LAT


def douglas_peucker(
    points: list[tuple[float, float]], tol: float
) -> list[tuple[float, float]]:
    """Simplify a polyline, keeping the points that hold its shape within `tol`."""
    if len(points) <= 2:
        return points
    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    tol2 = tol * tol
    stack = [(0, len(points) - 1)]
    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue
        ax, ay = points[start]
        bx, by = points[end]
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        best, index = -1.0, -1
        for i in range(start + 1, end):
            px, py = points[i]
            if denom == 0:
                dist2 = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
                dist2 = (px - (ax + t * dx)) ** 2 + (py - (ay + t * dy)) ** 2
            if dist2 > best:
                best, index = dist2, i
        if best > tol2:
            keep[index] = True
            stack.append((start, index))
            stack.append((index, end))
    return [point for point, kept in zip(points, keep) if kept]


def clean_ring(ring: list[list[float]]) -> list[tuple[float, float]]:
    """Drop repeated points and close the ring, or return an empty ring."""
    out: list[tuple[float, float]] = []
    for lon, lat in ring:
        point = (float(lon), float(lat))
        if not out or point != out[-1]:
            out.append(point)
    if len(out) < 3:
        return []
    if out[0] != out[-1]:
        out.append(out[0])
    return out


def extent(ring: list[tuple[float, float]]) -> float:
    """The longer side of a ring's bounding box, in degrees."""
    lons = [p[0] for p in ring]
    lats = [p[1] for p in ring]
    return max(max(lons) - min(lons), max(lats) - min(lats))


def ring_path(ring: list[tuple[float, float]], tol: float) -> str:
    """Simplify one closed ring and write it as a compact SVG path."""
    simplified = douglas_peucker(ring, tol)
    if len(simplified) < 3:
        return ""
    parts = [f"M{project(*simplified[0])[0]:.1f} {project(*simplified[0])[1]:.1f}"]
    for lon, lat in simplified[1:-1]:
        x, y = project(lon, lat)
        parts.append(f"L{x:.1f} {y:.1f}")
    parts.append("Z")
    return "".join(parts)


def polygons(geometry: dict) -> list[list[list[float]]]:
    """Every ring of a (Multi)Polygon geometry."""
    kind = geometry.get("type")
    coords = geometry.get("coordinates") or []
    if kind == "Polygon":
        return list(coords)
    if kind == "MultiPolygon":
        return [ring for polygon in coords for ring in polygon]
    return []


def lines(geometry: dict) -> list[list[list[float]]]:
    """Every line of a (Multi)LineString geometry."""
    kind = geometry.get("type")
    coords = geometry.get("coordinates") or []
    if kind == "LineString":
        return [coords]
    if kind == "MultiLineString":
        return list(coords)
    return []


def build_coastlines() -> list[str]:
    """Borough shorelines as simplified, projected path strings."""
    shapes = json.loads(BOROUGHS_JSON.read_text())
    paths: list[str] = []
    for shape in shapes:
        for ring in polygons(shape):
            cleaned = clean_ring(ring)
            if not cleaned or extent(cleaned) < ISLET_TOL:
                continue
            path = ring_path(cleaned, SHORE_TOL)
            if path:
                paths.append(path)
    return paths


def build_parks() -> list[str]:
    """Major parks as simplified, projected path strings."""
    con = duckdb.connect()
    try:
        rows = con.execute(
            "SELECT geometry FROM read_parquet(?) WHERE acres >= ?",
            [str(PARKS_PARQUET), PARK_MIN_ACRES],
        ).fetchall()
    finally:
        con.close()
    paths: list[str] = []
    for (geometry,) in rows:
        shape = json.loads(geometry)
        for ring in polygons(shape):
            cleaned = clean_ring(ring)
            if not cleaned:
                continue
            path = ring_path(cleaned, PARK_TOL)
            if path:
                paths.append(path)
    return paths


def build_streets() -> str:
    """Major streets as one compact SVG path string."""
    con = duckdb.connect()
    try:
        rows = con.execute(
            """
            SELECT geometry FROM read_parquet(?)
            WHERE layer = 'street'
              AND json_extract_string(attributes, '$.rw_type') = '1'
              AND TRY_CAST(json_extract_string(attributes, '$.streetwidth') AS DOUBLE) >= ?
            """,
            [str(BASEMAP_PARQUET), STREET_MIN_WIDTH],
        ).fetchall()
    finally:
        con.close()
    parts: list[str] = []
    for (geometry,) in rows:
        for line in lines(json.loads(geometry)):
            if len(line) < 2:
                continue
            x1, y1 = project(line[0][0], line[0][1])
            x2, y2 = project(line[-1][0], line[-1][1])
            if math.hypot(x2 - x1, y2 - y1) < STREET_MIN_PX:
                continue
            parts.append(f"M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}")
    return "".join(parts)


def build_subways() -> list[list]:
    """Deduplicated subway complexes as `[x, y, name, routes]`."""
    con = duckdb.connect()
    try:
        rows = con.execute(
            """
            SELECT complex_id, stop_name, daytime_routes, gtfs_latitude, gtfs_longitude
            FROM read_parquet(?)
            ORDER BY complex_id, gtfs_stop_id
            """,
            [str(SUBWAY_PARQUET)],
        ).fetchall()
    finally:
        con.close()
    by_complex: dict[str, dict] = {}
    for complex_id, name, routes, lat, lon in rows:
        if lat is None or lon is None:
            continue
        entry = by_complex.setdefault(
            complex_id,
            {"name": name or "", "routes": [], "lat": float(lat), "lon": float(lon)},
        )
        for route in str(routes or "").split():
            if route not in entry["routes"]:
                entry["routes"].append(route)
    out: list[list] = []
    for entry in by_complex.values():
        x, y = project(entry["lon"], entry["lat"])
        out.append(
            [
                round(x, 1),
                round(y, 1),
                entry["name"][:40],
                " ".join(entry["routes"])[:40],
            ]
        )
    out.sort(key=lambda item: (item[2], item[0]))
    return out


def main() -> None:
    basemap = {
        "proj": {
            "lat0": LAT0,
            "lon_min": LON_MIN,
            "lon_max": LON_MAX,
            "lat_min": LAT_MIN,
            "lat_max": LAT_MAX,
            "w": W,
            "h": H,
            "px_per_lon": round(PX_PER_LON, 6),
            "px_per_lat": round(PX_PER_LAT, 6),
        },
        "coastlines": build_coastlines(),
        "parks": build_parks(),
        "streets": build_streets(),
        "subways": build_subways(),
    }
    text = json.dumps(basemap, ensure_ascii=False, separators=(",", ":"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(
        f"wrote {OUT} ({OUT.stat().st_size:,} bytes): "
        f"{len(basemap['coastlines'])} coasts, {len(basemap['parks'])} parks, "
        f"{len(basemap['streets']):,} street chars, {len(basemap['subways'])} subways"
    )


if __name__ == "__main__":
    main()
