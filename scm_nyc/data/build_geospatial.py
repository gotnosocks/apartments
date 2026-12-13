"""From-scratch geospatial, transit, and municipal building feature builder for all MBQ buildings.

Builds `mbq_buildings.parquet` (143,151 Manhattan, Brooklyn, Queens buildings) exclusively from raw
pipeline registry + NYC municipal datasets (PLUTO, Building Footprints, LPC Landmarks, MTA Subway +
GTFS schedules, NYC Parks, Waterfront Coastline, NYC DOT Truck Routes, LODES Jobs, and Manhattan
Rent Stabilization records).
"""
from __future__ import annotations

import csv
import heapq
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from scm_nyc.config import (
    BASEMAP_PATH,
    DATA_OUT_DIR,
    FOOTPRINTS_PATH,
    GTFS_DIR,
    KM_PER_DEG_LAT,
    KM_PER_DEG_LON,
    LODES_PATH,
    LPC_PATH,
    ORIGIN_LAT,
    ORIGIN_LON,
    PARKS_PATH,
    PLUTO_PATH,
    RAW_ROWS_PATH,
    REGISTRY_PATH,
    RENTSTAB_PATH,
    RIVERPARKS_PATH,
    SUBWAY_PATH,
    TRUCK_GEOJSON_PATH,
    ensure_output_dirs,
)


def latlon_to_xy_km(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 lat/lon to local NYC Cartesian kilometers centered at Midtown."""
    x = (lon - ORIGIN_LON) * KM_PER_DEG_LON
    y = (lat - ORIGIN_LAT) * KM_PER_DEG_LAT
    return x, y


def densify_linestring_xy(coords: list[list[float]], step_km: float = 0.015) -> list[tuple[float, float]]:
    """Densify a GeoJSON coordinate sequence [(lon, lat), ...] into local (x_km, y_km) points."""
    pts: list[tuple[float, float]] = []
    if not coords:
        return pts
    prev_x = (coords[0][0] - ORIGIN_LON) * KM_PER_DEG_LON
    prev_y = (coords[0][1] - ORIGIN_LAT) * KM_PER_DEG_LAT
    pts.append((prev_x, prev_y))
    for c in coords[1:]:
        x = (c[0] - ORIGIN_LON) * KM_PER_DEG_LON
        y = (c[1] - ORIGIN_LAT) * KM_PER_DEG_LAT
        dist = math.hypot(x - prev_x, y - prev_y)
        if dist > step_km:
            n_seg = int(math.ceil(dist / step_km))
            for k in range(1, n_seg + 1):
                frac = k / n_seg
                pts.append((prev_x + frac * (x - prev_x), prev_y + frac * (y - prev_y)))
        else:
            pts.append((x, y))
        prev_x, prev_y = x, y
    return pts


def extract_geojson_boundary_pts(geoms: Iterable[str | dict], step_km: float = 0.015) -> np.ndarray:
    """Extract densified boundary/line points in local km from GeoJSON geometries."""
    all_pts: list[tuple[float, float]] = []
    for g in geoms:
        if g is None:
            continue
        obj = json.loads(g) if isinstance(g, str) else g
        gtype = obj.get("type")
        coords = obj.get("coordinates")
        if not coords:
            continue
        if gtype == "LineString":
            all_pts.extend(densify_linestring_xy(coords, step_km))
        elif gtype == "MultiLineString":
            for line in coords:
                all_pts.extend(densify_linestring_xy(line, step_km))
        elif gtype == "Polygon":
            for ring in coords:
                all_pts.extend(densify_linestring_xy(ring, step_km))
        elif gtype == "MultiPolygon":
            for poly in coords:
                for ring in poly:
                    all_pts.extend(densify_linestring_xy(ring, step_km))
        elif gtype == "Point":
            all_pts.append(((coords[0] - ORIGIN_LON) * KM_PER_DEG_LON, (coords[1] - ORIGIN_LAT) * KM_PER_DEG_LAT))
    if not all_pts:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(all_pts, dtype=np.float64)


def _parse_gtfs_seconds(tstr: str) -> int:
    parts = tstr.split(":")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def compute_gtfs_rail_times() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build weekday AM peak (7:30-9:30) MTA subway travel-time graph and compute shortest times to Midtown & FiDi.

    Returns:
        station_xy: (S, 2) array of parent station coordinates in local km
        t_midtown_min: (S,) minutes from each station to nearest Midtown hub
        t_fidi_min: (S,) minutes from each station to nearest FiDi hub
        wait_min: (S,) estimated half-headway waiting time in minutes
        station_ids: (S,) array of GTFS parent station IDs
    """
    stops_path = GTFS_DIR / "stops.txt"
    trips_path = GTFS_DIR / "trips.txt"
    stop_times_path = GTFS_DIR / "stop_times.txt"
    transfers_path = GTFS_DIR / "transfers.txt"

    parent_coords: dict[str, tuple[float, float]] = {}
    parent_names: dict[str, str] = {}
    child_to_parent: dict[str, str] = {}
    with open(stops_path, newline="") as f:
        for row in csv.DictReader(f):
            sid = row["stop_id"]
            parent = row.get("parent_station") or sid
            child_to_parent[sid] = parent
            if row.get("location_type") == "1" or not row.get("parent_station"):
                parent_coords[sid] = (float(row["stop_lat"]), float(row["stop_lon"]))
                parent_names[sid] = row["stop_name"]

    # Identify weekday service trips
    weekday_trips: set[str] = set()
    with open(trips_path, newline="") as f:
        for row in csv.DictReader(f):
            svc = (row.get("service_id") or "").lower()
            if "weekday" in svc or ("sat" not in svc and "sun" not in svc):
                weekday_trips.add(row["trip_id"])

    # Scan stop_times for AM peak (07:30 to 09:30 -> 27000 to 34200 sec)
    edge_durs: dict[tuple[str, str], list[float]] = defaultdict(list)
    station_departures: dict[str, int] = defaultdict(int)
    prev_trip = None
    prev_parent = None
    prev_sec = None

    with open(stop_times_path, newline="") as f:
        for row in csv.DictReader(f):
            tid = row["trip_id"]
            if tid not in weekday_trips:
                continue
            arr = _parse_gtfs_seconds(row["arrival_time"])
            dep = _parse_gtfs_seconds(row["departure_time"])
            p = child_to_parent.get(row["stop_id"], row["stop_id"])
            if 27000 <= dep <= 34200:
                station_departures[p] += 1
            if tid == prev_trip and prev_parent is not None and prev_sec is not None:
                if 26000 <= prev_sec <= 35000 and p != prev_parent:
                    dt = (arr - prev_sec) / 60.0
                    if 0.25 <= dt <= 25.0:
                        edge_durs[(prev_parent, p)].append(dt)
            prev_trip = tid
            prev_parent = p
            prev_sec = dep

    # Build directed adjacency list (in reverse for multi-source Dijkstra from destinations!)
    rev_adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (u, v), durs in edge_durs.items():
        med = float(np.median(durs))
        rev_adj[v].append((u, med))
        # Ensure bidirectional symmetry if any direction lacked peak records
        if (v, u) not in edge_durs:
            rev_adj[u].append((v, med))

    # Add transfers (with 3.5-minute transfer wait + walk penalty)
    if transfers_path.exists():
        with open(transfers_path, newline="") as f:
            for row in csv.DictReader(f):
                u = child_to_parent.get(row["from_stop_id"], row["from_stop_id"])
                v = child_to_parent.get(row["to_stop_id"], row["to_stop_id"])
                if u != v:
                    t_min = max(float(row.get("min_transfer_time") or 180.0) / 60.0, 2.0) + 2.0
                    rev_adj[v].append((u, t_min))
                    rev_adj[u].append((v, t_min))

    # Also add short walking transfers between nearby stations (< 250m)
    pids = sorted(parent_coords.keys())
    lats = np.array([parent_coords[p][0] for p in pids])
    lons = np.array([parent_coords[p][1] for p in pids])
    sx, sy = latlon_to_xy_km(lats, lons)
    sxy = np.column_stack([sx, sy])
    stree = cKDTree(sxy)
    for i, j in stree.query_pairs(r=0.25):
        d_km = math.hypot(sxy[i, 0] - sxy[j, 0], sxy[i, 1] - sxy[j, 1])
        walk_xfer = d_km * 15.0 + 3.5  # walk + wait
        rev_adj[pids[j]].append((pids[i], walk_xfer))
        rev_adj[pids[i]].append((pids[j], walk_xfer))

    def dijkstra_to_targets(target_xy: list[tuple[float, float]], radius_km: float = 0.45) -> np.ndarray:
        dist = {p: math.inf for p in pids}
        pq: list[tuple[float, str]] = []
        for tx, ty in target_xy:
            idxs = stree.query_ball_point([tx, ty], r=radius_km)
            for idx in idxs:
                d_walk = math.hypot(sxy[idx, 0] - tx, sxy[idx, 1] - ty) * 15.0
                p = pids[idx]
                if d_walk < dist[p]:
                    dist[p] = d_walk
                    heapq.heappush(pq, (d_walk, p))
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in rev_adj.get(u, ()):
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return np.array([dist[p] for p in pids], dtype=np.float64)

    # Midtown hubs: Grand Central (40.7527, -73.9772), Times Sq (40.7559, -73.9871), Herald Sq (40.7496, -73.9879), 53rd/Lex (40.7575, -73.9691)
    midtown_pts = [
        ((lon - ORIGIN_LON) * KM_PER_DEG_LON, (lat - ORIGIN_LAT) * KM_PER_DEG_LAT)
        for lat, lon in [(40.7527, -73.9772), (40.7559, -73.9871), (40.7496, -73.9879), (40.7575, -73.9691)]
    ]
    # FiDi hubs: Fulton St (40.7102, -74.0079), Wall St (40.7068, -74.0091), WTC (40.7118, -74.0122)
    fidi_pts = [
        ((lon - ORIGIN_LON) * KM_PER_DEG_LON, (lat - ORIGIN_LAT) * KM_PER_DEG_LAT)
        for lat, lon in [(40.7102, -74.0079), (40.7068, -74.0091), (40.7118, -74.0122)]
    ]

    t_midtown = dijkstra_to_targets(midtown_pts)
    t_fidi = dijkstra_to_targets(fidi_pts)

    # Half-headway wait time (2 hours = 120 min, 2 directions -> headway ~ 240 / departures)
    wait_min = np.array(
        [np.clip(120.0 / max(station_departures.get(p, 8), 4), 1.5, 8.0) for p in pids],
        dtype=np.float64,
    )
    # Keep only connected stations (reachable within 90 min)
    valid = np.isfinite(t_midtown) & np.isfinite(t_fidi) & (t_midtown < 95.0)
    return sxy[valid], t_midtown[valid], t_fidi[valid], wait_min[valid], np.array(pids)[valid]


def compute_elevated_track_points(sub_df: pd.DataFrame) -> np.ndarray:
    """Identify elevated/viaduct rail corridors from MTA GTFS shapes.txt + subway station structure."""
    elev = sub_df[sub_df["structure"].isin(["Elevated", "Viaduct"])]
    ex, ey = latlon_to_xy_km(elev["gtfs_latitude"].to_numpy(), elev["gtfs_longitude"].to_numpy())
    exy = np.column_stack([ex, ey])
    ug = sub_df[sub_df["structure"].isin(["Subway", "Open Cut"])]
    ux, uy = latlon_to_xy_km(ug["gtfs_latitude"].to_numpy(), ug["gtfs_longitude"].to_numpy())
    uxy = np.column_stack([ux, uy])

    etree = cKDTree(exy)
    utree = cKDTree(uxy)

    shapes_path = GTFS_DIR / "shapes.txt"
    shape_pts: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    with open(shapes_path, newline="") as f:
        for row in csv.DictReader(f):
            shape_pts[row["shape_id"]].append(
                (int(row["shape_pt_sequence"]), float(row["shape_pt_lon"]), float(row["shape_pt_lat"]))
            )

    # Deduplicate shapes by selecting shapes whose vertices lie near elevated stations
    raw_pts: list[tuple[float, float]] = []
    seen_grid: set[tuple[int, int]] = set()
    for pts in shape_pts.values():
        pts.sort(key=lambda t: t[0])
        coords = [[p[1], p[2]] for p in pts]
        dense = densify_linestring_xy(coords, step_km=0.025)
        if not dense:
            continue
        arr = np.asarray(dense, dtype=np.float64)
        de, _ = etree.query(arr, k=1)
        du, _ = utree.query(arr, k=1)
        # Keep track points within 750m of an elevated station and closer to elevated than underground
        mask = (de < 0.75) & (de < du * 0.95)
        for x, y in arr[mask]:
            gk = (int(round(x * 50)), int(round(y * 50)))  # ~20m grid dedup
            if gk not in seen_grid:
                seen_grid.add(gk)
                raw_pts.append((float(x), float(y)))

    # Always include the elevated stations themselves
    for x, y in exy:
        raw_pts.append((float(x), float(y)))
    return np.asarray(raw_pts, dtype=np.float64)


def build_geospatial_table() -> Path:
    t0 = time.time()
    ensure_output_dirs()
    con = duckdb.connect()
    con.execute("PRAGMA disable_progress_bar")

    print("[1/7] Loading MBQ buildings + PLUTO + Footprints + LPC + RentStab...")
    df = con.execute(f"""
        WITH mbq_bldgs AS (
            SELECT DISTINCT
                r.building,
                any_value(r.neighbourhood) AS neighbourhood,
                reg.bbl,
                reg.bin,
                reg.latitude,
                reg.longitude,
                substr(reg.bbl, 1, 1) AS boro_code
            FROM read_parquet('{RAW_ROWS_PATH}') r
            JOIN read_parquet('{REGISTRY_PATH}') reg USING (building)
            WHERE substr(reg.bbl, 1, 1) IN ('1', '3', '4')
            GROUP BY r.building, reg.bbl, reg.bin, reg.latitude, reg.longitude
        ),
        fp_by_bin AS (
            SELECT bin,
                   max(TRY_CAST(height_roof AS DOUBLE)) AS fp_height_roof,
                   max(TRY_CAST(construction_year AS INTEGER)) AS fp_const_year
            FROM read_parquet('{FOOTPRINTS_PATH}')
            WHERE bin IS NOT NULL
            GROUP BY bin
        ),
        fp_by_bbl AS (
            SELECT base_bbl AS bbl,
                   max(TRY_CAST(height_roof AS DOUBLE)) AS fp_height_roof_bbl,
                   max(TRY_CAST(construction_year AS INTEGER)) AS fp_const_year_bbl
            FROM read_parquet('{FOOTPRINTS_PATH}')
            WHERE base_bbl IS NOT NULL
            GROUP BY base_bbl
        ),
        lpc_agg AS (
            SELECT bbl,
                   1 AS lpc_designated,
                   max(CASE WHEN lower(coalesce(lm_type, '')) LIKE '%historic%' OR lower(coalesce(hist_distr, '')) NOT IN ('', 'no', 'none') THEN 1 ELSE 0 END) AS lpc_historic_district,
                   max(CASE WHEN lower(coalesce(lm_type, '')) LIKE '%individual%' THEN 1 ELSE 0 END) AS lpc_individual,
                   min(TRY_CAST(substr(desdate, 1, 4) AS INTEGER)) AS lpc_des_year
            FROM read_parquet('{LPC_PATH}')
            WHERE upper(coalesce(status, '')) = 'DESIGNATED'
            GROUP BY bbl
        ),
        rs_agg AS (
            SELECT bbl,
                   max(units) FILTER (WHERE year = 2018) AS rs_units_2018,
                   max(units) FILTER (WHERE year = 2019) AS rs_units_2019,
                   max(units) FILTER (WHERE year = 2022) AS rs_units_2022,
                   max(units) FILTER (WHERE year = 2024) AS rs_units_2024,
                   max(units) AS rs_units_max,
                   min(year) AS rs_first_year,
                   max(year) AS rs_last_year
            FROM read_parquet('{RENTSTAB_PATH}')
            GROUP BY bbl
        )
        SELECT
            b.building,
            b.neighbourhood,
            b.bbl,
            b.bin,
            b.boro_code,
            CASE b.boro_code WHEN '1' THEN 'MN' WHEN '3' THEN 'BK' WHEN '4' THEN 'QN' END AS boro,
            b.latitude,
            b.longitude,
            -- PLUTO structural capital
            TRY_CAST(p.yearbuilt AS INTEGER) AS pluto_year_built,
            TRY_CAST(p.yearalter1 AS INTEGER) AS pluto_year_alter1,
            TRY_CAST(p.yearalter2 AS INTEGER) AS pluto_year_alter2,
            TRY_CAST(p.numfloors AS DOUBLE) AS pluto_floors,
            TRY_CAST(p.unitsres AS INTEGER) AS pluto_units_res,
            TRY_CAST(p.unitstotal AS INTEGER) AS pluto_units_total,
            TRY_CAST(p.lotarea AS DOUBLE) AS pluto_lot_area,
            TRY_CAST(p.bldgarea AS DOUBLE) AS pluto_bldg_area,
            TRY_CAST(p.resarea AS DOUBLE) AS pluto_res_area,
            TRY_CAST(p.comarea AS DOUBLE) AS pluto_com_area,
            TRY_CAST(p.retailarea AS DOUBLE) AS pluto_retail_area,
            TRY_CAST(p.builtfar AS DOUBLE) AS pluto_built_far,
            TRY_CAST(p.residfar AS DOUBLE) AS pluto_resid_far,
            TRY_CAST(p.lotfront AS DOUBLE) AS pluto_lot_front,
            TRY_CAST(p.lotdepth AS DOUBLE) AS pluto_lot_depth,
            TRY_CAST(p.bldgfront AS DOUBLE) AS pluto_bldg_front,
            TRY_CAST(p.bldgdepth AS DOUBLE) AS pluto_bldg_depth,
            p.bldgclass AS pluto_bldg_class,
            substr(p.bldgclass, 1, 1) AS pluto_bldg_class_prefix,
            p.landuse AS pluto_landuse,
            p.zonedist1 AS pluto_zone_dist,
            p.schooldist AS pluto_school_dist,
            p.policeprct AS pluto_police_prct,
            CASE WHEN p.histdist IS NOT NULL AND trim(p.histdist) <> '' THEN 1 ELSE 0 END AS pluto_hist_dist,
            p.histdist AS pluto_hist_dist_name,
            CASE WHEN p.landmark IS NOT NULL AND trim(p.landmark) <> '' THEN 1 ELSE 0 END AS pluto_landmark,
            CASE WHEN p.pfirm15_flag = '1' OR p.firm07_flag = '1' THEN 1 ELSE 0 END AS pluto_flood_zone,
            -- Footprints
            coalesce(fb.fp_height_roof, fl.fp_height_roof_bbl) AS fp_height_roof,
            coalesce(fb.fp_const_year, fl.fp_const_year_bbl) AS fp_const_year,
            -- LPC
            coalesce(l.lpc_designated, 0) AS lpc_designated,
            coalesce(l.lpc_historic_district, 0) AS lpc_historic_district,
            coalesce(l.lpc_individual, 0) AS lpc_individual,
            l.lpc_des_year,
            -- Manhattan Rent Stabilization (ONLY valid coverage for Manhattan boro_code='1'!)
            rs.rs_units_2018,
            rs.rs_units_2019,
            rs.rs_units_2022,
            rs.rs_units_2024,
            rs.rs_units_max
        FROM mbq_bldgs b
        LEFT JOIN read_parquet('{PLUTO_PATH}') p ON b.bbl = p.bbl
        LEFT JOIN fp_by_bin fb ON b.bin = fb.bin
        LEFT JOIN fp_by_bbl fl ON b.bbl = fl.bbl
        LEFT JOIN lpc_agg l ON b.bbl = l.bbl
        LEFT JOIN rs_agg rs ON b.bbl = rs.bbl
    """).fetchdf()

    n_b = len(df)
    print(f"    Loaded {n_b:,} MBQ buildings in {time.time() - t0:.1f}s")

    # Local metric coordinates
    bx, by = latlon_to_xy_km(df["latitude"].to_numpy(dtype=np.float64), df["longitude"].to_numpy(dtype=np.float64))
    df["x_km"] = bx.astype(np.float32)
    df["y_km"] = by.astype(np.float32)
    bxy = np.column_stack([bx, by])

    # Straight-line distances to Midtown (Times Sq / Grand Central) and FiDi
    midtown_xy = np.array([(-73.9815 - ORIGIN_LON) * KM_PER_DEG_LON, (40.7540 - ORIGIN_LAT) * KM_PER_DEG_LAT])
    fidi_xy = np.array([(-74.0095 - ORIGIN_LON) * KM_PER_DEG_LON, (40.7085 - ORIGIN_LAT) * KM_PER_DEG_LAT])
    df["dist_midtown_km"] = np.hypot(bx - midtown_xy[0], by - midtown_xy[1]).astype(np.float32)
    df["dist_fidi_km"] = np.hypot(bx - fidi_xy[0], by - fidi_xy[1]).astype(np.float32)
    df["dist_cbd_km"] = np.minimum(df["dist_midtown_km"], df["dist_fidi_km"]).astype(np.float32)

    # Clean year_built (combining PLUTO and Footprints)
    yb = df["pluto_year_built"].to_numpy(dtype=np.float64)
    fp_yb = df["fp_const_year"].to_numpy(dtype=np.float64)
    yb_clean = np.where((yb >= 1800) & (yb <= 2026), yb, np.where((fp_yb >= 1800) & (fp_yb <= 2026), fp_yb, np.nan))
    df["year_built"] = yb_clean.astype(np.float32)
    ya1 = df["pluto_year_alter1"].to_numpy(dtype=np.float64)
    ya2 = df["pluto_year_alter2"].to_numpy(dtype=np.float64)
    last_alter = np.maximum(np.where(ya1 >= 1900, ya1, 0), np.where(ya2 >= 1900, ya2, 0))
    df["last_alter_year"] = np.where(last_alter >= 1900, last_alter, np.nan).astype(np.float32)

    # Derived PLUTO structural capital features
    floors = df["pluto_floors"].to_numpy(dtype=np.float64)
    floors = np.where((floors > 0) & (floors <= 120), floors, np.nan)
    df["pluto_floors_clean"] = floors.astype(np.float32)
    hroof = df["fp_height_roof"].to_numpy(dtype=np.float64)
    hroof = np.where((hroof > 8) & (hroof <= 1600), hroof, np.nan)
    df["height_roof_ft"] = hroof.astype(np.float32)
    df["avg_floor_height_ft"] = np.clip(hroof / np.where(floors > 0, floors, np.nan), 7.0, 22.0).astype(np.float32)

    ures = df["pluto_units_res"].to_numpy(dtype=np.float64)
    rarea = df["pluto_res_area"].to_numpy(dtype=np.float64)
    barea = df["pluto_bldg_area"].to_numpy(dtype=np.float64)
    larea = df["pluto_lot_area"].to_numpy(dtype=np.float64)
    retarea = df["pluto_retail_area"].to_numpy(dtype=np.float64)
    comarea = df["pluto_com_area"].to_numpy(dtype=np.float64)

    df["res_area_per_unit"] = np.where((ures > 0) & (rarea > 100), np.clip(rarea / ures, 200.0, 6000.0), np.nan).astype(np.float32)
    df["retail_share"] = np.where(barea > 100, np.clip(np.nan_to_num(retarea) / barea, 0.0, 1.0), 0.0).astype(np.float32)
    df["com_share"] = np.where(barea > 100, np.clip(np.nan_to_num(comarea) / barea, 0.0, 1.0), 0.0).astype(np.float32)
    df["has_ground_retail"] = ((np.nan_to_num(retarea) > 0) | (df["pluto_bldg_class_prefix"] == "S")).astype(np.int8)
    bf = df["pluto_bldg_front"].to_numpy(dtype=np.float64)
    bd = df["pluto_bldg_depth"].to_numpy(dtype=np.float64)
    df["lot_coverage"] = np.where((larea > 100) & (bf > 0) & (bd > 0), np.clip((bf * bd) / larea, 0.05, 1.0), np.nan).astype(np.float32)

    # Statutory Rent Stabilization Eligibility (NY ETPA 1974: built < 1974 AND >= 6 residential units AND rental class)
    bcp = df["pluto_bldg_class_prefix"].fillna("")
    df["statutory_rs_eligible"] = (
        (yb_clean < 1974) & (ures >= 6) & bcp.isin(["C", "D", "S"])
    ).astype(np.int8)
    # Manhattan RS share (2018 pre-HSTPA baseline)
    rs18 = df["rs_units_2018"].to_numpy(dtype=np.float64)
    rs24 = df["rs_units_2024"].to_numpy(dtype=np.float64)
    df["rs_share_2018_mn"] = np.where(
        (df["boro_code"] == "1") & (ures > 0),
        np.clip(np.nan_to_num(rs18, nan=0.0) / ures, 0.0, 1.0),
        np.nan,
    ).astype(np.float32)
    df["rs_share_2024_mn"] = np.where(
        (df["boro_code"] == "1") & (ures > 0),
        np.clip(np.nan_to_num(rs24, nan=0.0) / ures, 0.0, 1.0),
        np.nan,
    ).astype(np.float32)

    # Combined Historic District / Landmark indicator (PLUTO + LPC)
    df["in_historic_district"] = ((df["pluto_hist_dist"] == 1) | (df["lpc_historic_district"] == 1)).astype(np.int8)
    df["is_individual_landmark"] = ((df["pluto_landmark"] == 1) | (df["lpc_individual"] == 1)).astype(np.int8)

    # Distance to nearest Historic District boundary (for Spatial Boundary RDD!)
    hd_mask = df["in_historic_district"].to_numpy() == 1
    if hd_mask.sum() > 0 and (~hd_mask).sum() > 0:
        tree_in = cKDTree(bxy[hd_mask])
        tree_out = cKDTree(bxy[~hd_mask])
        signed_hd_m = np.empty(n_b, dtype=np.float32)
        d_in_to_out, _ = tree_out.query(bxy[hd_mask], k=1)
        d_out_to_in, _ = tree_in.query(bxy[~hd_mask], k=1)
        signed_hd_m[hd_mask] = (d_in_to_out * 1000.0).astype(np.float32)
        signed_hd_m[~hd_mask] = (-d_out_to_in * 1000.0).astype(np.float32)
        df["hd_signed_dist_m"] = signed_hd_m

    # [2/7] Subway stations + Second Ave Subway geometry + Elevated corridors
    print("[2/7] Computing MTA Subway proximity, route counts, SAS dosage & elevated rail exposure...")
    sub_df = con.execute(f"SELECT * FROM read_parquet('{SUBWAY_PATH}')").fetchdf()
    sub_x, sub_y = latlon_to_xy_km(sub_df["gtfs_latitude"].to_numpy(), sub_df["gtfs_longitude"].to_numpy())
    sub_xy = np.column_stack([sub_x, sub_y])
    sub_tree = cKDTree(sub_xy)
    d_sub, idx_sub = sub_tree.query(bxy, k=1)
    df["dist_subway_km"] = d_sub.astype(np.float32)
    df["nearest_station_name"] = sub_df["stop_name"].to_numpy()[idx_sub]

    # Distinct subway routes within 400m and 800m
    route_sets = [set((r or "").split()) for r in sub_df["daytime_routes"].fillna("")]
    for rad_label, rad_km in [("400m", 0.4), ("800m", 0.8)]:
        nbrs = sub_tree.query_ball_point(bxy, r=rad_km)
        counts = np.empty(n_b, dtype=np.int16)
        for i, idxs in enumerate(nbrs):
            if not idxs:
                counts[i] = 0
            else:
                rs = set()
                for j in idxs:
                    rs.update(route_sets[j])
                counts[i] = len(rs)
        df[f"subway_routes_{rad_label}"] = counts

    # Second Ave Subway (opened Jan 1, 2017): Q03 (72 St), Q04 (86 St), Q05 (96 St)
    sas_mask = sub_df["gtfs_stop_id"].isin(["Q03", "Q04", "Q05"]).to_numpy()
    print(f"    Identified {sas_mask.sum()} Second Ave Subway stations: {sub_df.loc[sas_mask, ['gtfs_stop_id', 'stop_name']].to_dict('records')}")
    pre_sas_tree = cKDTree(sub_xy[~sas_mask])
    d_pre_sas, _ = pre_sas_tree.query(bxy, k=1)
    df["dist_subway_pre_sas_km"] = d_pre_sas.astype(np.float32)
    df["sas_dist_reduction_km"] = np.maximum(d_pre_sas - d_sub, 0.0).astype(np.float32)
    sas_tree = cKDTree(sub_xy[sas_mask])
    d_sas, _ = sas_tree.query(bxy, k=1)
    df["dist_sas_station_km"] = d_sas.astype(np.float32)

    # Elevated subway stations & track corridors
    elev_mask = sub_df["structure"].isin(["Elevated", "Viaduct"]).to_numpy()
    elev_st_tree = cKDTree(sub_xy[elev_mask])
    d_elev_st, _ = elev_st_tree.query(bxy, k=1)
    df["dist_elevated_station_m"] = (d_elev_st * 1000.0).astype(np.float32)
    elev_track_pts = compute_elevated_track_points(sub_df)
    elev_track_tree = cKDTree(elev_track_pts)
    d_elev_trk, _ = elev_track_tree.query(bxy, k=1)
    df["dist_elevated_track_m"] = (d_elev_trk * 1000.0).astype(np.float32)
    print(f"    Elevated corridor points: {len(elev_track_pts):,}, bldgs < 50m: {(d_elev_trk < 0.05).sum():,}")

    # [3/7] GTFS Weekday AM Peak Transit Travel Times to Midtown & FiDi
    print("[3/7] Building MTA GTFS weekday peak rail graph & shortest commute times...")
    g_xy, g_mid, g_fidi, g_wait, _ = compute_gtfs_rail_times()
    g_tree = cKDTree(g_xy)
    # Query k=6 nearest stations so express/direct stations slightly further away win if faster!
    d_k, idx_k = g_tree.query(bxy, k=6)
    # Walk time: Euclidean * 1.25 Manhattan grid factor / (4.8 km/h) = 15.625 min/km
    walk_k = d_k * 15.625
    mid_k = walk_k + g_wait[idx_k] + g_mid[idx_k]
    fidi_k = walk_k + g_wait[idx_k] + g_fidi[idx_k]
    # Also allow direct walking to Midtown/FiDi if closer than taking subway
    direct_mid_walk = df["dist_midtown_km"].to_numpy(dtype=np.float64) * 15.625
    direct_fidi_walk = df["dist_fidi_km"].to_numpy(dtype=np.float64) * 15.625
    df["gtfs_midtown_min"] = np.minimum(mid_k.min(axis=1), direct_mid_walk).astype(np.float32)
    df["gtfs_fidi_min"] = np.minimum(fidi_k.min(axis=1), direct_fidi_walk).astype(np.float32)
    df["gtfs_cbd_min"] = np.minimum(df["gtfs_midtown_min"], df["gtfs_fidi_min"]).astype(np.float32)
    print(
        f"    GTFS median Midtown commute: MN={df.loc[df.boro=='MN','gtfs_midtown_min'].median():.1f}m, "
        f"BK={df.loc[df.boro=='BK','gtfs_midtown_min'].median():.1f}m, "
        f"QN={df.loc[df.boro=='QN','gtfs_midtown_min'].median():.1f}m"
    )

    # [4/7] Parks, Flagship Parks, Park Frontage & Waterfront Coastline
    print("[4/7] Computing exact distances to Central/Prospect/major/all parks & NYC waterfront...")
    parks_df = con.execute(f"SELECT name, typecategory, acres, geometry FROM read_parquet('{PARKS_PATH}')").fetchdf()
    rp_df = con.execute(f"SELECT name, geometry FROM read_parquet('{RIVERPARKS_PATH}')").fetchdf()

    cp_pts = extract_geojson_boundary_pts(parks_df.loc[parks_df["name"] == "Central Park", "geometry"], step_km=0.015)
    pp_pts = extract_geojson_boundary_pts(parks_df.loc[parks_df["name"] == "Prospect Park", "geometry"], step_km=0.015)
    major_mask = (parks_df["acres"].fillna(0) >= 8.0) | (parks_df["name"].isin(["Washington Square Park", "Madison Square Park", "Gramercy Park", "Bryant Park", "Union Square Park", "Tompkins Square Park", "McCarren Park", "Fort Greene Park", "Domino Park", "Brooklyn Bridge Park"]))
    major_pts = extract_geojson_boundary_pts(parks_df.loc[major_mask, "geometry"], step_km=0.015)
    any_park_pts = extract_geojson_boundary_pts(parks_df.loc[parks_df["acres"].fillna(0) >= 0.3, "geometry"], step_km=0.02)
    rp_pts = extract_geojson_boundary_pts(rp_df["geometry"], step_km=0.02)

    df["dist_central_park_km"] = cKDTree(cp_pts).query(bxy, k=1)[0].astype(np.float32)
    df["dist_prospect_park_km"] = cKDTree(pp_pts).query(bxy, k=1)[0].astype(np.float32)
    df["dist_major_park_km"] = cKDTree(major_pts).query(bxy, k=1)[0].astype(np.float32)
    df["dist_any_park_km"] = cKDTree(any_park_pts).query(bxy, k=1)[0].astype(np.float32)
    df["dist_river_park_km"] = cKDTree(rp_pts).query(bxy, k=1)[0].astype(np.float32)
    df["major_park_front_50m"] = (df["dist_major_park_km"] <= 0.050).astype(np.int8)
    df["any_park_front_50m"] = (df["dist_any_park_km"] <= 0.050).astype(np.int8)

    # Waterfront coastline from basemap land polygons
    land_geoms = [r[0] for r in con.execute(f"SELECT geometry FROM read_parquet('{BASEMAP_PATH}') WHERE layer = 'land'").fetchall()]
    coast_pts = extract_geojson_boundary_pts(land_geoms, step_km=0.025)
    df["dist_waterfront_km"] = cKDTree(coast_pts).query(bxy, k=1)[0].astype(np.float32)
    print(f"    Major park front (<50m): {df['major_park_front_50m'].sum():,}, Waterfront (<150m): {(df['dist_waterfront_km'] < 0.15).sum():,}")

    # [5/7] NYC DOT Truck Routes (Through vs Local)
    print("[5/7] Computing NYC DOT Truck Route proximity (Through vs Local)...")
    with open(TRUCK_GEOJSON_PATH) as f:
        tgj = json.load(f)
    through_geoms = [ft["geometry"] for ft in tgj["features"] if ft["properties"].get("routetype") == "Through"]
    local_geoms = [ft["geometry"] for ft in tgj["features"] if ft["properties"].get("routetype") in ("Local", "Limited Local")]
    through_pts = extract_geojson_boundary_pts(through_geoms, step_km=0.02)
    local_pts = extract_geojson_boundary_pts(local_geoms, step_km=0.02)
    df["dist_through_truck_m"] = (cKDTree(through_pts).query(bxy, k=1)[0] * 1000.0).astype(np.float32)
    df["dist_local_truck_m"] = (cKDTree(local_pts).query(bxy, k=1)[0] * 1000.0).astype(np.float32)
    df["on_through_truck_35m"] = (df["dist_through_truck_m"] <= 35.0).astype(np.int8)
    df["on_local_truck_35m"] = (df["dist_local_truck_m"] <= 35.0).astype(np.int8)
    print(f"    On Through Truck (<35m): {df['on_through_truck_35m'].sum():,}, Local Truck (<35m): {df['on_local_truck_35m'].sum():,}")

    # [6/7] LODES Gravity-Weighted Employment Accessibility (2019 & 2023)
    print("[6/7] Computing LODES gravity-weighted job accessibility (2019 & 2023)...")
    lodes_df = con.execute(f"""
        SELECT latitude, longitude,
               coalesce(jobs_2019, 0)::DOUBLE AS jobs_2019,
               coalesce(jobs_2023, 0)::DOUBLE AS jobs_2023
        FROM read_parquet('{LODES_PATH}')
        WHERE latitude IS NOT NULL AND longitude IS NOT NULL
          AND (coalesce(jobs_2019, 0) > 0 OR coalesce(jobs_2023, 0) > 0)
    """).fetchdf()
    # Aggregate LODES blocks onto a 250m grid for fast exact Gaussian/exponential gravity sum across 143k buildings
    lx, ly = latlon_to_xy_km(lodes_df["latitude"].to_numpy(), lodes_df["longitude"].to_numpy())
    lodes_df["gx"] = np.round(lx * 4.0) / 4.0
    lodes_df["gy"] = np.round(ly * 4.0) / 4.0
    lgrid = lodes_df.groupby(["gx", "gy"], as_index=False)[["jobs_2019", "jobs_2023"]].sum()
    gxy = lgrid[["gx", "gy"]].to_numpy(dtype=np.float64)
    j19 = lgrid["jobs_2019"].to_numpy(dtype=np.float64)
    j23 = lgrid["jobs_2023"].to_numpy(dtype=np.float64)

    # Batch gravity computation (scale = 3.0 km) in chunks of 10,000 buildings
    acc19 = np.empty(n_b, dtype=np.float64)
    acc23 = np.empty(n_b, dtype=np.float64)
    acc19_1km = np.empty(n_b, dtype=np.float64)
    chunk = 8000
    for start in range(0, n_b, chunk):
        end = min(start + chunk, n_b)
        dx = bxy[start:end, 0:1] - gxy[:, 0][None, :]
        dy = bxy[start:end, 1:2] - gxy[:, 1][None, :]
        dist = np.hypot(dx, dy)
        w3 = np.exp(-dist / 3.0)
        w1 = np.exp(-dist / 1.0)
        acc19[start:end] = w3 @ j19
        acc23[start:end] = w3 @ j23
        acc19_1km[start:end] = w1 @ j19
    df["log_jobs_access_3km_2019"] = np.log1p(acc19).astype(np.float32)
    df["log_jobs_access_3km_2023"] = np.log1p(acc23).astype(np.float32)
    df["log_jobs_access_1km_2019"] = np.log1p(acc19_1km).astype(np.float32)
    df["jobs_growth_19_23"] = (np.log1p(acc23) - np.log1p(acc19)).astype(np.float32)

    # [7/7] Save geospatial master table
    out_path = DATA_OUT_DIR / "mbq_buildings.parquet"
    df.to_parquet(out_path, index=False, compression="zstd")
    print(f"[7/7] Saved {out_path} ({len(df):,} buildings, {len(df.columns)} cols) in {time.time() - t0:.1f}s")
    return out_path


if __name__ == "__main__":
    build_geospatial_table()
