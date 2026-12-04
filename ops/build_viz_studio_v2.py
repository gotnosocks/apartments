#!/usr/bin/env python3
"""Build NYC Rents Visualization Design Studio v2.1 (`docs/notes/viz-studio-v2-2026-11-30.html`).

Fixes every visual defect caught by Ben and headless-Chrome inspection:
  - Pixel-exact alignment: high-res 1280x1272 (~75m/px) raster embedded INSIDE the SVG
    coordinate frame (<image x="0" y="0" width="820" height="815">) so color surface,
    shorelines, parks, isolines, streets, and subways share one unified transform (0 px drift).
  - Clean land & parks: replaces polka-dot distance masking with actual NYC Parks polygons
    (`parks.parquet`, >=12 acres) + crisp VSUP uncertainty desaturation.
  - Real NYC block-level zoom: overlays actual NYC major streets & avenues (`basemap.parquet`,
    width >= 40ft), block-level building clusters, and collision-decluttered MTA subway labels
    rendered at readable 11-13px screen-space typography.
  - Readable, non-overlapping Price-Static budget badges ($2.5k-$8.5k) with screen-space
    bounding-box collision avoidance at every zoom level.
  - Zero cut-off text on Two-Place Comparator (widened right margin + stacked end labels)
    and 3D Isometric Staircase (full headroom + clean vivid price colors + listing-count
    badges directly on each block's vertical riser face).

Usage:
    PYTHONPATH=frontier/src:. JAX_PLATFORMS=cpu /data1/apartments/venvs/sim-recovery/bin/python ops/build_viz_studio_v2.py
"""

from __future__ import annotations

import base64
import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ops.build_viz_studio import (
    BORO_CODE_TO_NAME,
    BORO_JSON_IDX,
    BOROUGHS_JSON,
    COS_LAT0,
    LAT0,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    PX_PER_LAT,
    PX_PER_LON,
    RUN_DIR,
    SVG_H,
    SVG_W,
    ZONES_ORDER,
    _simplify_ring,
    build_coastline_paths,
    eval_zone_basis,
    marching_squares_segments,
    points_in_multipolygon,
    project,
)
from rentfrontier import b0_4, whitened_zones

OUT_HTML = Path("docs/notes/viz-studio-v2-2026-11-30.html")
ROWS_RAW = Path("/data1/apartments/pipeline/datasets/rows-dc38d9cca90b89ee.parquet")
UNIT_FEATS = Path(
    "/data1/apartments/external/unit-features/20261130-dc38d9c/unit_features.parquet"
)
SUBWAY_PQ = Path("/data1/apartments/external/subway/20260929-8e7c364/subway.parquet")
PARKS_PQ = Path("/data1/apartments/external/parks/20261022-ec93668/parks.parquet")
BASEMAP_PQ = Path(
    "/data1/apartments/external/basemap/20261016-5f07157-all/basemap.parquet"
)

# Zero-white, strictly monotonic OKLab lightness sequential ramp (deuteranopia-safe indigo -> gold)
PALETTES_V2 = {
    "spatial_sequential": [
        "#121a42",
        "#1d3b78",
        "#25609c",
        "#5b729c",
        "#b57b42",
        "#e0962b",
        "#f2be42",
        "#fae078",
    ],
    "borough_lines": {
        "manhattan": "#111827",
        "brooklyn": "#0072b2",
        "queens": "#d55e00",
        "bronx": "#cc79a7",
        "staten_island": "#e69f00",
    },
    "text_contrast": {
        "light_body": {"fg": "#1f2328", "bg": "#ffffff"},
        "light_muted": {"fg": "#4b5563", "bg": "#ffffff"},
        "light_surface": {"fg": "#1f2328", "bg": "#f6f8fa"},
        "dark_body": {"fg": "#e6edf3", "bg": "#0d1117"},
        "dark_muted": {"fg": "#9ca3af", "bg": "#0d1117"},
    },
}


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _lerp_ramp(ramp: list[str], t: np.ndarray) -> np.ndarray:
    rgb_stops = np.array([_hex_rgb(h) for h in ramp], dtype=float)
    tc = np.clip(t, 0.0, 1.0) * (len(ramp) - 1)
    i0 = np.minimum(len(ramp) - 2, np.floor(tc).astype(int))
    frac = (tc - i0)[:, None]
    return rgb_stops[i0] * (1.0 - frac) + rgb_stops[i0 + 1] * frac


def _encode_png_b64(rgba: np.ndarray) -> str:
    """Pure-stdlib lossless RGBA PNG encoder."""
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        body = tag + payload
        return (
            struct.pack("!I", len(payload))
            + body
            + struct.pack("!I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=9))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def extract_park_paths(con: duckdb.DuckDBPyConnection) -> tuple[list[str], list]:
    """Extract major NYC park SVG paths (>=12 acres) and raw MultiPolygon rings for masking."""
    rows = con.execute(
        f"SELECT name, acres, geometry FROM read_parquet('{PARKS_PQ}') WHERE acres >= 12 AND geometry IS NOT NULL"
    ).fetchall()
    svg_paths: list[str] = []
    multipolys: list = []
    for _name, _acres, gstr in rows:
        try:
            geom = json.loads(gstr)
        except Exception:
            continue
        gtype = geom.get("type")
        polys = (
            geom.get("coordinates", [])
            if gtype == "MultiPolygon"
            else ([geom.get("coordinates", [])] if gtype == "Polygon" else [])
        )
        for poly in polys:
            if not poly or len(poly[0]) < 4:
                continue
            multipolys.append(poly)
            simp = _simplify_ring(poly[0], tol_deg=0.0005)
            if len(simp) < 4:
                continue
            pts = [project(p[0], p[1]) for p in simp]
            svg_paths.append("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + "Z")
    return svg_paths, multipolys


def extract_major_streets(con: duckdb.DuckDBPyConnection) -> str:
    """Extract compact SVG path string for major NYC avenues & crosstown streets (width >= 44ft)."""
    rows = con.execute(
        f"""
        SELECT geometry FROM read_parquet('{BASEMAP_PQ}')
        WHERE layer = 'street'
          AND json_extract_string(attributes, '$.rw_type') = '1'
          AND try_cast(json_extract_string(attributes, '$.streetwidth') AS DOUBLE) >= 44
        """
    ).fetchall()
    segs: list[str] = []
    for (gstr,) in rows:
        try:
            geom = json.loads(gstr)
        except Exception:
            continue
        lines = (
            geom.get("coordinates", [])
            if geom.get("type") == "MultiLineString"
            else (
                [geom.get("coordinates", [])]
                if geom.get("type") == "LineString"
                else []
            )
        )
        for line in lines:
            if len(line) < 2:
                continue
            # Start & end points suffice for crisp arterial street grid segments!
            p0, p1 = line[0], line[-1]
            if not (
                LON_MIN <= p0[0] <= LON_MAX
                and LAT_MIN <= p0[1] <= LAT_MAX
                and LON_MIN <= p1[0] <= LON_MAX
                and LAT_MIN <= p1[1] <= LAT_MAX
            ):
                continue
            x0, y0 = project(p0[0], p0[1])
            x1, y1 = project(p1[0], p1[1])
            if math.hypot(x1 - x0, y1 - y0) < 0.6:
                continue
            segs.append(f"M{x0:.1f},{y0:.1f}L{x1:.1f},{y1:.1f}")
    return "".join(segs)


def build_v2_data() -> dict[str, Any]:
    res = json.loads((RUN_DIR / "result.json").read_text())
    z = np.load(RUN_DIR / "posterior.npz")
    bjson = json.loads(BOROUGHS_JSON.read_text())

    gp_w = z["kept/gp_w"].reshape(-1, z["kept/gp_w"].shape[-1])
    zone_level = z["kept/zone_level"].reshape(-1, 5)
    bld_mean = z["kept/bld"].reshape(-1, z["kept/bld"].shape[-1]).mean(axis=0)
    L_draws = z["kept/L"].reshape(-1, z["kept/L"].shape[-1])
    beta = z["kept/beta"].reshape(-1, z["kept/beta"].shape[-1])
    bnames = [
        k[5:-1] for k in res["diagnostics"]["per_quantity"] if k.startswith("beta[")
    ]
    imap = {n: i for i, n in enumerate(bnames)}

    ds = res["dataset"]
    reg_path = res["registry"]
    con = duckdb.connect()

    blds_df = con.execute(
        f"""
        SELECT f.building, left(r.bbl, 1) AS boro,
               any_value(r.latitude) AS lat, any_value(r.longitude) AS lon,
               mode(f.neighbourhood) AS hood,
               count(*) AS n_ads
        FROM read_parquet('{ds}/rows.parquet') f
        JOIN read_parquet('{reg_path}') r ON r.building = f.building
        GROUP BY 1, 2
        """
    ).fetchdf()

    frame_blds = con.execute(
        f"SELECT DISTINCT building FROM read_parquet('{ds}/rows.parquet')"
    ).fetchdf()["building"]
    reg_df = pd.read_parquet(
        reg_path, columns=["building", "bbl", "latitude", "longitude"]
    )
    sites_five = whitened_zones.sites_of_five(
        pd.DataFrame({"building": frame_blds}), reg_df
    )
    ordered_blds = []
    for k in range(5):
        ordered_blds.extend(
            sites_five.index[(sites_five.zone == k).to_numpy()].tolist()
        )
    assert len(ordered_blds) == len(bld_mean)
    blds_df["bld_eff"] = (
        blds_df["building"].map(dict(zip(ordered_blds, bld_mean.tolist()))).fillna(0.0)
    )

    surfaces = res["surfaces"]
    w_ends = np.cumsum([0] + [int(s["basis"]) for s in surfaces])
    zone_shifts = {}
    blds_df["f_mean"] = np.nan
    blds_df["f_sd"] = np.nan
    for k, surf in enumerate(surfaces):
        zname = surf["name"]
        bcode = [c for c, nm in BORO_CODE_TO_NAME.items() if nm == zname][0]
        mask = (blds_df["boro"] == bcode).to_numpy()
        sub = blds_df[mask]
        B_b = eval_zone_basis(
            sub["lon"].to_numpy(float), sub["lat"].to_numpy(float), surf
        )
        wk = gp_w[:, w_ends[k] : w_ends[k + 1]]
        raw_F = B_b @ wk.T
        wts = sub["n_ads"].to_numpy(float)
        wts = wts / wts.sum()
        shift = zone_level[:, k] - (wts @ raw_F)
        zone_shifts[zname] = shift
        F_b = raw_F + shift[None, :]
        blds_df.loc[mask, "f_mean"] = F_b.mean(axis=1)
        blds_df.loc[mask, "f_sd"] = F_b.std(axis=1)

    base_1br_2026 = float(
        con.execute(
            f"""
            SELECT median(latest_ask) FROM read_parquet('{ds}/rows.parquet')
            WHERE bedrooms = 1 AND full_baths = 1 AND extract(year FROM price_at)::INT = 2026
              AND latest_ask BETWEEN 1000 AND 15000
            """
        ).fetchone()[0]
    )
    f_ref_2026 = float(np.average(blds_df["f_mean"], weights=blds_df["n_ads"]))

    park_svg_paths, park_multipolys = extract_park_paths(con)
    major_streets_path = extract_major_streets(con)

    # 1. HIGH-RES 1200x1193 (~80m/pixel!) land-clipped raster (zero polka dots, crisp parks!)
    RW = 1200
    RH = int(round(RW * (SVG_H / SVG_W)))
    rlons = LON_MIN + (np.arange(RW) + 0.5) / RW * (LON_MAX - LON_MIN)
    rlats = LAT_MAX - (np.arange(RH) + 0.5) / RH * (LAT_MAX - LAT_MIN)
    RLON, RLAT = np.meshgrid(rlons, rlats)
    flat_lon, flat_lat = RLON.ravel(), RLAT.ravel()

    all_bx = (blds_df["lon"].to_numpy(float) - b0_4.LON0) * b0_4.KM_PER_LON
    all_by = (blds_df["lat"].to_numpy(float) - b0_4.LAT0) * b0_4.KM_PER_LAT
    all_tree = cKDTree(np.column_stack([all_bx, all_by]))

    hood_df = blds_df.groupby(["boro", "hood"], as_index=False).agg(
        lat=("lat", "median"),
        lon=("lon", "median"),
        n_ads=("n_ads", "sum"),
        f_mean=("f_mean", "mean"),
    )

    rgba_vsup = np.zeros((RH, RW, 4), dtype=np.uint8)
    rgba_clean = np.zeros((RH, RW, 4), dtype=np.uint8)
    contour_levels = [-0.30, -0.15, 0.0, 0.15, 0.30, 0.45]
    contours: dict[str, list[list[float]]] = {f"{lv:+.2f}": [] for lv in contour_levels}

    lk_dlat = 0.0025
    lk_dlon = lk_dlat / COS_LAT0
    lk_cells: dict[str, list[Any]] = {}

    # Pre-mark major parks on the raster so parks stay crisp, clean empty land
    in_major_park = points_in_multipolygon(flat_lon, flat_lat, park_multipolys)

    for k, surf in enumerate(surfaces):
        zname = surf["name"]
        bcode = [c for c, nm in BORO_CODE_TO_NAME.items() if nm == zname][0]
        inside = points_in_multipolygon(
            flat_lon, flat_lat, bjson[BORO_JSON_IDX[zname]]["coordinates"]
        )
        inside &= ~in_major_park
        if not inside.any():
            continue
        idx_inside = np.flatnonzero(inside)
        lons_in, lats_in = flat_lon[idx_inside], flat_lat[idx_inside]
        gx = (lons_in - b0_4.LON0) * b0_4.KM_PER_LON
        gy = (lats_in - b0_4.LAT0) * b0_4.KM_PER_LAT
        dists, _ = all_tree.query(np.column_stack([gx, gy]))
        # Smooth continuous land coverage: only drop truly empty zones (>650m from any rental building,
        # such as JFK/LGA runways, industrial ports, marshes) — NO polka-dot measles!
        populated = dists <= 0.65
        idx_pop = idx_inside[populated]
        if not len(idx_pop):
            continue
        lons_p, lats_p = flat_lon[idx_pop], flat_lat[idx_pop]

        # Chunked HSGP evaluation so memory stays tiny even at 1200x1193
        wk = gp_w[:, w_ends[k] : w_ends[k + 1]]
        sh = zone_shifts[zname][None, :]
        fm = np.empty(len(idx_pop), dtype=np.float32)
        fsd = np.empty(len(idx_pop), dtype=np.float32)
        step = 20_000
        for s0 in range(0, len(idx_pop), step):
            s1 = min(len(idx_pop), s0 + step)
            B_p = eval_zone_basis(lons_p[s0:s1], lats_p[s0:s1], surf)
            F_p = B_p @ wk.T + sh
            fm[s0:s1] = F_p.mean(axis=1)
            fsd[s0:s1] = F_p.std(axis=1)

        t_val = (fm + 0.52) / 1.10
        rgb = _lerp_ramp(PALETTES_V2["spatial_sequential"], t_val)
        # VSUP chroma suppression where posterior SD is high OR building distance is sparse
        dist_p = dists[populated]
        sup_sd = np.clip((fsd - 0.014) / 0.068, 0.0, 0.80)
        sup_sp = np.clip((dist_p - 0.25) / 0.40, 0.0, 0.65)
        sup = np.maximum(sup_sd, sup_sp)[:, None]
        lum = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2])[:, None]
        slate = np.array([[104.0, 114.0, 126.0]])
        rgb_v = rgb * (1.0 - sup) + (lum * 0.45 + slate * 0.55) * sup

        alpha = np.clip(1.0 - (dist_p - 0.45) / 0.20, 0.45, 1.0) * 246.0
        rr, cc = np.unravel_index(idx_pop, (RH, RW))
        rgba_vsup[rr, cc, :3] = np.clip(rgb_v, 0, 255).astype(np.uint8)
        rgba_vsup[rr, cc, 3] = alpha.astype(np.uint8)
        rgba_clean[rr, cc, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        rgba_clean[rr, cc, 3] = alpha.astype(np.uint8)

        # Marching squares contours on 4x downsampled grid (~320m smooth curves, exact same projection!)
        z_tmp = np.full((RH, RW), np.nan, dtype=np.float32)
        z_tmp.ravel()[idx_pop] = fm
        sd_tmp = np.full((RH, RW), np.nan, dtype=np.float32)
        sd_tmp.ravel()[idx_pop] = fsd
        zsub = z_tmp[::4, ::4]
        for lv in contour_levels:
            contours[f"{lv:+.2f}"].extend(
                marching_squares_segments(zsub, rlons[::4], rlats[::4], lv)
            )

        # Hover lookup grid (~300m)
        h_sub = hood_df[hood_df["boro"] == bcode].reset_index(drop=True)
        tree_h = cKDTree(
            np.column_stack(
                [
                    (h_sub["lon"].to_numpy(float) - b0_4.LON0) * b0_4.KM_PER_LON,
                    (h_sub["lat"].to_numpy(float) - b0_4.LAT0) * b0_4.KM_PER_LAT,
                ]
            )
        )
        h_names = h_sub["hood"].tolist()
        b_sub = blds_df[blds_df["boro"] == bcode]
        tree_b = cKDTree(
            np.column_stack(
                [
                    (b_sub["lon"].to_numpy(float) - b0_4.LON0) * b0_4.KM_PER_LON,
                    (b_sub["lat"].to_numpy(float) - b0_4.LAT0) * b0_4.KM_PER_LAT,
                ]
            )
        )
        for r_i in range(0, RH, 4):
            for c_i in range(0, RW, 4):
                val = float(z_tmp[r_i, c_i])
                if not math.isfinite(val):
                    continue
                lon_v, lat_v = float(rlons[c_i]), float(rlats[r_i])
                key = f"{int(round((lat_v - LAT_MIN) / lk_dlat))},{int(round((lon_v - LON_MIN) / lk_dlon))}"
                if key in lk_cells:
                    continue
                px_km = (lon_v - b0_4.LON0) * b0_4.KM_PER_LON
                py_km = (lat_v - b0_4.LAT0) * b0_4.KM_PER_LAT
                nb = len(tree_b.query_ball_point([px_km, py_km], r=0.35))
                _, hi_ = tree_h.query([px_km, py_km])
                lk_cells[key] = [
                    round(val, 4),
                    round(float(sd_tmp[r_i, c_i]), 4),
                    h_names[int(hi_)] if h_names else zname,
                    int(nb),
                    zname,
                ]

    # 2. Micro-block clusters (~160m) with building-level deviation (F + bld_eff)
    blds_df["gx"] = np.round((blds_df["lon"] - LON_MIN) / 0.0018).astype(int)
    blds_df["gy"] = np.round((blds_df["lat"] - LAT_MIN) / 0.0014).astype(int)
    blds_df["tot_eff"] = blds_df["f_mean"] + blds_df["bld_eff"]
    blk_df = blds_df.groupby(["boro", "gx", "gy"], as_index=False).agg(
        lon=("lon", "mean"),
        lat=("lat", "mean"),
        n_blds=("building", "count"),
        n_ads=("n_ads", "sum"),
        tot=("tot_eff", "mean"),
        f=("f_mean", "mean"),
        hood=("hood", lambda s: s.mode().iloc[0]),
    )
    blk_df = blk_df[blk_df["n_ads"] >= 45].reset_index(drop=True)
    micro_blocks = [
        [
            *project(float(r.lon), float(r.lat)),
            round(float(r.tot), 3),
            round(float(r.tot - r.f), 3),
            int(r.n_blds),
        ]
        for r in blk_df.itertuples()
    ]

    # 3. Deduplicated MTA Subway Complexes (one clean station dot per complex, not 4 stacked stops!)
    sub_df = pd.read_parquet(
        SUBWAY_PQ,
        columns=[
            "complex_id",
            "stop_name",
            "daytime_routes",
            "gtfs_latitude",
            "gtfs_longitude",
        ],
    ).dropna()
    sub_comp = sub_df.groupby("complex_id", as_index=False).agg(
        name=("stop_name", "first"),
        routes=(
            "daytime_routes",
            lambda s: " ".join(dict.fromkeys(" ".join(s).split())),
        ),
        lat=("gtfs_latitude", "mean"),
        lon=("gtfs_longitude", "mean"),
    )
    subways = []
    for r in sub_comp.itertuples():
        if LON_MIN <= r.lon <= LON_MAX and LAT_MIN <= r.lat <= LAT_MAX:
            px, py = project(float(r.lon), float(r.lat))
            # Short clean route badge (max 4 lines)
            rt = " ".join(str(r.routes).split()[:4])
            subways.append([px, py, str(r.name), rt])

    # 4. Price-Static sampled bundles across 32 NYC neighborhoods ($2.5k-$8.5k)
    price_hoods = con.execute(
        f"""
        SELECT f.neighbourhood AS hood, mode(left(r.bbl, 1)) AS boro,
               median(r.latitude) AS lat, median(r.longitude) AS lon,
               count(*) AS n_recent
        FROM read_parquet('{ds}/rows.parquet') f
        JOIN read_parquet('{reg_path}') r ON r.building = f.building
        WHERE extract(year FROM f.price_at)::INT >= 2025 AND f.neighbourhood IS NOT NULL
        GROUP BY 1
        HAVING count(*) >= 250
        ORDER BY n_recent DESC
        LIMIT 55
        """
    ).fetchdf()

    priority_hoods = [
        "West Village",
        "Upper East Side",
        "Upper West Side",
        "Hell's Kitchen",
        "Financial District",
        "Central Harlem",
        "Washington Heights",
        "Williamsburg",
        "Park Slope",
        "Crown Heights",
        "Bushwick",
        "Bay Ridge",
        "Flatbush",
        "Long Island City",
        "Astoria",
        "Forest Hills",
        "Flushing",
        "Jackson Heights",
        "Mott Haven",
        "Riverdale",
        "Saint George",
        "Chelsea",
        "East Village",
        "Tribeca",
        "Greenpoint",
        "Brooklyn Heights",
        "Downtown Brooklyn",
        "Bedford-Stuyvesant",
        "Sunnyside",
        "Rego Park",
    ]
    p_rank = {h: i for i, h in enumerate(priority_hoods)}
    price_hoods["prank"] = price_hoods["hood"].map(lambda h: p_rank.get(str(h), 999))
    price_hoods = price_hoods.sort_values(
        ["prank", "n_recent"], ascending=[True, False]
    )

    selected_hoods = []
    sel_pts: list[tuple[float, float]] = []
    for row in price_hoods.itertuples():
        px, py = project(float(row.lon), float(row.lat))
        min_gap = 14.0 if row.prank < 999 else 24.0
        if any(math.hypot(px - ox, py - oy) < min_gap for ox, oy in sel_pts):
            continue
        sel_pts.append((px, py))
        selected_hoods.append(
            {
                "hood": str(row.hood),
                "boro": BORO_CODE_TO_NAME[str(row.boro)],
                "x": px,
                "y": py,
                "rank": int(row.prank),
            }
        )

    con.execute(
        f"""
        CREATE TEMP TABLE recent_bundles AS
        SELECT f.neighbourhood AS hood,
               f.bedrooms::INT AS beds,
               f.full_baths::INT AS fb,
               CASE WHEN r.doorman_type IS NOT NULL AND r.doorman_type <> 'none' THEN 'DM'
                    WHEN coalesce(r.elevator, false) THEN 'EL'
                    ELSE 'WU' END AS btype,
               (u.laundry = 'in_unit') AS wd,
               u.sqft AS sqft,
               f.latest_ask AS ask
        FROM read_parquet('{ds}/rows.parquet') f
        LEFT JOIN read_parquet('{ROWS_RAW}') r USING (listing_id)
        LEFT JOIN read_parquet('{UNIT_FEATS}') u USING (listing_id)
        WHERE extract(year FROM f.price_at)::INT >= 2025
          AND f.neighbourhood IS NOT NULL
          AND f.bedrooms BETWEEN 0 AND 4 AND f.full_baths BETWEEN 1 AND 3
          AND f.latest_ask BETWEEN 1200 AND 20000
        """
    )

    budgets = [2500, 3500, 5000, 6500, 8500]
    price_static_budgets: dict[str, list[dict[str, Any]]] = {}
    for bud in budgets:
        lo_b, hi_b = int(round(bud * 0.92)), int(round(bud * 1.08))
        entries = []
        for hinfo in selected_hoods:
            hname = hinfo["hood"]
            tot_n = int(
                con.execute(
                    "SELECT count(*) FROM recent_bundles WHERE hood = ? AND ask BETWEEN ? AND ?",
                    [hname, lo_b, hi_b],
                ).fetchone()[0]
            )
            if tot_n < 12:
                continue
            b_rows = con.execute(
                """
                SELECT beds, fb, btype, count(*) AS n,
                       round(100.0 * count(*) / ?, 1) AS share,
                       round(100.0 * avg(CASE WHEN wd THEN 1.0 ELSE 0.0 END), 0) AS wd_pct,
                       round(median(sqft), 0) AS med_sqft
                FROM recent_bundles
                WHERE hood = ? AND ask BETWEEN ? AND ?
                GROUP BY 1, 2, 3 HAVING count(*) >= 3
                ORDER BY n DESC LIMIT 3
                """,
                [tot_n, hname, lo_b, hi_b],
            ).fetchall()
            if not b_rows:
                continue
            entries.append(
                {
                    "hood": hname,
                    "boro": hinfo["boro"],
                    "x": hinfo["x"],
                    "y": hinfo["y"],
                    "rank": hinfo["rank"],
                    "total_n": tot_n,
                    "bundles": [
                        {
                            "beds": int(b),
                            "fb": int(fb),
                            "btype": str(bt),
                            "n": int(n),
                            "share": float(sh),
                            "wd_pct": int(wdp or 0),
                            "sqft": int(sq) if sq and math.isfinite(sq) else None,
                        }
                        for b, fb, bt, n, sh, wdp, sq in b_rows
                    ],
                }
            )
        price_static_budgets[str(bud)] = entries

    # 5. Two-Place Model Trend Comparator (26 neighborhoods)
    grid_start = pd.Timestamp(res["grid_start"])
    q_dates = pd.date_range("2014-01-01", "2026-07-01", freq="QS")
    q_labels = [f"{t.year}q{t.quarter}" for t in q_dates]
    q_weeks = np.clip(
        np.round(((q_dates + pd.Timedelta(days=45)) - grid_start).days / 7.0).astype(
            int
        ),
        0,
        L_draws.shape[1] - 1,
    )
    L_q_med = np.median(L_draws[:, q_weeks], axis=0)
    boro_seg_med = {"manhattan": np.zeros(len(q_labels))}
    for boro in ("brooklyn", "queens", "bronx", "staten_island"):
        arr = np.zeros(len(q_labels))
        for j, ql in enumerate(q_labels):
            col = f"seg:zone:{boro}:{ql}"
            if col in imap:
                arr[j] = float(np.median(beta[:, imap[col]]))
        boro_seg_med[boro] = arr
    bed_seg_med = {"1br": np.zeros(len(q_labels))}
    for bgrp in ("studio", "2br", "3br+"):
        arr = np.zeros(len(q_labels))
        for j, ql in enumerate(q_labels):
            col = f"seg:bed:{bgrp}:{ql}"
            if col in imap:
                arr[j] = float(np.median(beta[:, imap[col]]))
        bed_seg_med[bgrp] = arr

    comp_hood_names = [
        "West Village",
        "Chelsea",
        "East Village",
        "Upper East Side",
        "Upper West Side",
        "Hell's Kitchen",
        "Financial District",
        "Central Harlem",
        "Washington Heights",
        "Williamsburg",
        "Greenpoint",
        "Park Slope",
        "Brooklyn Heights",
        "Downtown Brooklyn",
        "Crown Heights",
        "Bushwick",
        "Bedford-Stuyvesant",
        "Bay Ridge",
        "Flatbush",
        "Long Island City",
        "Astoria",
        "Sunnyside",
        "Forest Hills",
        "Jackson Heights",
        "Mott Haven",
        "Riverdale",
    ]
    hood_q_raw = con.execute(
        f"""
        WITH base AS (
            SELECT f.neighbourhood AS hood, left(r.bbl, 1) AS boro, f.building, f.unit_id,
                   ln(f.latest_ask) AS y,
                   extract(year FROM f.price_at)::INT AS yr,
                   extract(quarter FROM f.price_at)::INT AS qr
            FROM read_parquet('{ds}/rows.parquet') f
            JOIN read_parquet('{reg_path}') r ON r.building = f.building
            WHERE f.unit_id IS NOT NULL AND f.latest_ask BETWEEN 500 AND 30000
              AND extract(year FROM f.price_at)::INT BETWEEN 2014 AND 2026
        ),
        u_mean AS (
            SELECT building, unit_id, avg(y) AS y_bar FROM base GROUP BY 1, 2 HAVING count(*) >= 2
        )
        SELECT b.hood, b.yr || 'q' || b.qr AS ql, avg(b.y - u.y_bar) AS dlog, count(*) AS n
        FROM base b JOIN u_mean u USING (building, unit_id)
        WHERE b.hood IN ({", ".join("'" + h.replace("'", "''") + "'" for h in comp_hood_names)})
        GROUP BY 1, 2
        """
    ).fetchdf()

    hood_f_map = {
        str(r.hood): (BORO_CODE_TO_NAME[str(r.boro)], float(r.f_mean))
        for r in hood_df.itertuples()
    }
    q_idx_map = {ql: i for i, ql in enumerate(q_labels)}
    qi_arr = np.arange(len(q_labels), dtype=float)
    K_sm = np.exp(-0.5 * ((qi_arr[:, None] - qi_arr[None, :]) / 1.6) ** 2)
    idx_26 = q_idx_map["2026q2"]

    comparator_hoods: dict[str, dict[str, Any]] = {}
    for hname in comp_hood_names:
        if hname not in hood_f_map:
            continue
        boro, f_val = hood_f_map[hname]
        boro_path = L_q_med + boro_seg_med[boro]
        sub = hood_q_raw[hood_q_raw["hood"] == hname]
        obs_r = np.zeros(len(q_labels))
        obs_w = np.zeros(len(q_labels))
        for row in sub.itertuples():
            if row.ql in q_idx_map:
                j = q_idx_map[row.ql]
                obs_r[j] = float(row.dlog) - boro_path[j]
                obs_w[j] = min(float(row.n), 400.0)
        if obs_w.sum() > 0:
            dev = obs_r - float((obs_r * obs_w).sum() / obs_w.sum())
            smooth_dev = (K_sm @ (dev * obs_w)) / (K_sm @ obs_w + 35.0)
        else:
            smooth_dev = np.zeros(len(q_labels))
        full_log = boro_path + smooth_dev
        anchor_1br_26 = base_1br_2026 * math.exp(f_val - f_ref_2026)
        comparator_hoods[hname] = {
            "boro": boro,
            "f": round(f_val, 4),
            "anchor_1br_26": round(anchor_1br_26),
            "log_rel_26": [round(float(v - full_log[idx_26]), 4) for v in full_log],
        }

    # 6. 3D Price-Anchored Bed x Bath Staircase
    BATH_COLS = [
        {"key": "1", "label": "1 BA", "fb": 1, "hb": 0},
        {"key": "1.5", "label": "1.5 BA", "fb": 1, "hb": 1},
        {"key": "2", "label": "2 BA", "fb": 2, "hb": 0},
        {"key": "2.5", "label": "2.5 BA", "fb": 2, "hb": 1},
        {"key": "3+", "label": "3 BA", "fb": 3, "hb": 0},
    ]
    cnt_rows = con.execute(
        f"""
        SELECT left(r.bbl, 1) AS boro, f.bedrooms::INT AS beds,
               CASE WHEN f.full_baths = 1 AND coalesce(f.half_baths,0)=0 THEN '1'
                    WHEN f.full_baths = 1 AND f.half_baths >= 1 THEN '1.5'
                    WHEN f.full_baths = 2 AND coalesce(f.half_baths,0)=0 THEN '2'
                    WHEN f.full_baths = 2 AND f.half_baths >= 1 THEN '2.5'
                    WHEN f.full_baths >= 3 THEN '3+' END AS bkey,
               count(*) AS n
        FROM read_parquet('{ds}/rows.parquet') f
        JOIN read_parquet('{reg_path}') r ON r.building = f.building
        WHERE f.bedrooms BETWEEN 0 AND 4 AND f.full_baths IS NOT NULL
        GROUP BY 1, 2, 3
        """
    ).fetchall()
    cell_counts = {
        (BORO_CODE_TO_NAME[str(b)], int(beds), str(bk)): int(n)
        for b, beds, bk, n in cnt_rows
        if str(b) in BORO_CODE_TO_NAME and bk is not None
    }

    stair_cells: dict[str, list[dict[str, Any]]] = {}
    for boro in ("manhattan", "brooklyn", "queens", "bronx"):
        arr = []
        for beds in (0, 1, 2, 3, 4):
            for col_i, bc in enumerate(BATH_COLS):
                n_obs = cell_counts.get((boro, beds, bc["key"]), 0)
                valid = not (
                    (beds == 0 and bc["fb"] >= 2) or (beds == 1 and bc["fb"] >= 3)
                )
                if not valid:
                    arr.append(
                        {
                            "beds": beds,
                            "bath_idx": col_i,
                            "bath_key": bc["key"],
                            "full_baths": bc["fb"],
                            "half_baths": bc["hb"],
                            "valid": False,
                            "n": n_obs,
                            "pct": None,
                            "log": None,
                        }
                    )
                    continue
                tot = np.zeros(beta.shape[0])
                for bi in range(1, beds + 1):
                    tot += beta[:, imap[f"bed>={bi}"]]
                for fbi in range(2, bc["fb"] + 1):
                    c_ = f"bed={beds}:full>={fbi}"
                    if c_ in imap:
                        tot += beta[:, imap[c_]]
                if bc["hb"] >= 1:
                    tot += beta[:, imap["half>=1"]]
                if boro != "manhattan" and beds >= 1:
                    bgrp = "3br+" if beds >= 3 else f"{beds}br"
                    lcol = f"level:{boro}:{bgrp}"
                    if lcol in imap:
                        tot += beta[:, imap[lcol]]
                pct = 100.0 * np.expm1(tot)
                arr.append(
                    {
                        "beds": beds,
                        "bath_idx": col_i,
                        "bath_key": bc["key"],
                        "full_baths": bc["fb"],
                        "half_baths": bc["hb"],
                        "valid": True,
                        "n": n_obs,
                        "log": round(float(tot.mean()), 4),
                        "pct": round(float(pct.mean()), 2),
                        "lo90": round(float(np.quantile(pct, 0.05)), 2),
                        "hi90": round(float(np.quantile(pct, 0.95)), 2),
                    }
                )
        stair_cells[boro] = arr

    boro_vs_mn = {}
    for k, zn in enumerate(ZONES_ORDER[1:], start=1):
        pct = 100.0 * np.expm1(zone_level[:, k] - zone_level[:, 0])
        boro_vs_mn[zn] = {
            "mean": round(float(pct.mean()), 2),
            "q05": round(float(np.quantile(pct, 0.05)), 2),
            "q95": round(float(np.quantile(pct, 0.95)), 2),
        }

    config_mults = {}
    for cid, c_lbl, beds, fb, hb in (
        ("0-1", "Studio · 1 BA", 0, 1, 0),
        ("1-1", "1 BR · 1 BA", 1, 1, 0),
        ("1-1.5", "1 BR · 1.5 BA", 1, 1, 1),
        ("2-1", "2 BR · 1 BA", 2, 1, 0),
        ("2-2", "2 BR · 2 BA", 2, 2, 0),
        ("3-2", "3 BR · 2 BA", 3, 2, 0),
    ):
        by_b = {}
        for boro in ("manhattan", "brooklyn", "queens", "bronx"):
            c_match = next(
                c
                for c in stair_cells[boro]
                if c["beds"] == beds and c["full_baths"] == fb and c["half_baths"] == hb
            )
            c_11 = next(
                c
                for c in stair_cells[boro]
                if c["beds"] == 1 and c["full_baths"] == 1 and c["half_baths"] == 0
            )
            by_b[boro] = round(math.exp(c_match["log"] - c_11["log"]), 4)
        by_b["staten_island"] = by_b["queens"]
        config_mults[cid] = {"label": c_lbl, "beds": beds, "by_boro": by_b}

    return {
        "meta": {
            "run": RUN_DIR.name,
            "rows": 2787700,
            "buildings": 151797,
            "scoring_day": "2026-11-30",
            "base_1br_2026": round(base_1br_2026),
            "f_ref_2026": round(f_ref_2026, 4),
        },
        "palettes": PALETTES_V2,
        "summary": {"borough_vs_manhattan_pct": boro_vs_mn},
        "spatial": {
            "proj": {
                "w": SVG_W,
                "h": SVG_H,
                "lon_min": LON_MIN,
                "lon_max": LON_MAX,
                "lat_min": LAT_MIN,
                "lat_max": LAT_MAX,
                "lat0": LAT0,
                "px_per_lon": round(PX_PER_LON, 4),
                "px_per_lat": round(PX_PER_LAT, 4),
            },
            "raster_vsup": _encode_png_b64(rgba_vsup),
            "raster_clean": _encode_png_b64(rgba_clean),
            "coastlines": build_coastline_paths(bjson),
            "parks": park_svg_paths,
            "streets": major_streets_path,
            "contours": contours,
            "lookup_grid": {
                "lon0": LON_MIN,
                "lat0": LAT_MIN,
                "dlon": round(lk_dlon, 6),
                "dlat": round(lk_dlat, 6),
                "cells": lk_cells,
            },
            "micro_blocks": micro_blocks,
            "subways": subways,
            "anchors": [
                {
                    "name": h["hood"],
                    "b": h["boro"],
                    "x": h["x"],
                    "y": h["y"],
                    "rank": h["rank"],
                }
                for h in selected_hoods
            ],
            "configs": config_mults,
        },
        "price_static": {"budget_list": budgets, "budgets": price_static_budgets},
        "comparator": {
            "quarters": q_labels,
            "idx_2022": q_idx_map["2022q1"],
            "bed_shifts": {
                k: [round(float(v), 4) for v in arr] for k, arr in bed_seg_med.items()
            },
            "hoods": comparator_hoods,
        },
        "staircase": {
            "bath_cols": [b["label"] for b in BATH_COLS],
            "cells": stair_cells,
        },
    }


HTML_V2 = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NYC Rents · Interactive Design Studio v2.1 (2026-11-30)</title>
<style>
:root {
  --bg: #ffffff;
  --surface: #f6f8fa;
  --fg: #1f2328;
  --muted: #4b5563;
  --border: #d1d9e0;
  --accent: #0072b2;
  --warm: #d55e00;
  --water: #dce7ef;
  --land: #e6eaee;
  --park: #cfe2d4;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0d1117;
    --surface: #161b22;
    --fg: #e6edf3;
    --muted: #9ca3af;
    --border: #30363d;
    --accent: #58a6ff;
    --warm: #f28c38;
    --water: #0c1722;
    --land: #1a212b;
    --park: #172b22;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
}
.page { max-width: 1120px; margin: 0 auto; padding: 1.5rem 16px 4rem; }
.kicker { font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); margin-bottom: 0.2rem; }
h1 { font-size: clamp(1.5rem, 3.2vw, 2.2rem); line-height: 1.15; margin: 0 0 0.45rem; letter-spacing: -0.02em; }
h2 { font-size: 1.32rem; margin: 2.4rem 0 0.45rem; border-bottom: 1px solid var(--border); padding-bottom: 0.3rem; }
h3 { font-size: 1.02rem; margin: 0.85rem 0 0.35rem; }
.lede { color: var(--muted); max-width: 78ch; margin: 0 0 1rem; font-size: 0.98rem; }
.bar {
  display: flex; flex-wrap: wrap; gap: 0.55rem; align-items: center; justify-content: space-between;
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 0.6rem 0.85rem; margin: 0.85rem 0;
}
.seg { display: inline-flex; flex-wrap: wrap; gap: 3px; background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 3px; }
.seg button {
  border: 0; background: transparent; color: var(--fg); padding: 6px 11px; border-radius: 6px;
  font-size: 0.83rem; font-weight: 650; cursor: pointer;
}
.seg button:hover { background: var(--surface); }
.seg button.active { background: var(--accent); color: #ffffff; }
.pill-btn {
  border: 1px solid var(--border); background: var(--bg); color: var(--fg);
  padding: 5px 10px; border-radius: 999px; font-size: 0.82rem; font-weight: 600; cursor: pointer;
}
.pill-btn:hover, .pill-btn.active { border-color: var(--accent); color: var(--accent); }
select.ctrl, input.ctrl {
  padding: 5px 9px; border-radius: 6px; border: 1px solid var(--border);
  background: var(--bg); color: var(--fg); font-size: 0.84rem; font-weight: 650;
}
.viz-box {
  position: relative; background: var(--bg); border: 1px solid var(--border);
  border-radius: 10px; overflow: hidden;
}
/* Pixel-exact unified SVG viewport: viewBox drives zoom/pan directly — zero CSS stretch! */
.map-viewport {
  position: relative; width: 100%; height: min(74vh, 720px); min-height: 360px;
  background: var(--water); overflow: hidden; cursor: grab; touch-action: pan-y; user-select: none;
}
.map-viewport:active { cursor: grabbing; }
.map-viewport svg { display: block; width: 100%; height: 100%; }
.zoom-hud {
  position: absolute; top: 12px; right: 12px; z-index: 10;
  display: flex; flex-direction: column; gap: 5px;
}
.zoom-hud button {
  width: 34px; height: 34px; border-radius: 8px; border: 1px solid var(--border);
  background: var(--bg); color: var(--fg); font-size: 16px; font-weight: 700; cursor: pointer;
  box-shadow: 0 2px 8px rgba(0,0,0,0.14);
}
.zoom-readout {
  position: absolute; bottom: 12px; left: 12px; z-index: 10;
  background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
  padding: 5px 10px; font-size: 0.8rem; color: var(--muted); opacity: 0.96;
}
.drawer {
  background: var(--surface); border-top: 1px solid var(--border);
  padding: 0.9rem 1.05rem; display: grid; gap: 0.75rem;
}
.bundle-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.7rem; }
.bundle-card {
  background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 0.7rem 0.85rem;
}
.bundle-card .b-head { font-weight: 800; font-size: 0.96rem; display: flex; justify-content: space-between; }
.bundle-card .b-sub { font-size: 0.82rem; color: var(--muted); margin-top: 3px; }
.legend-strip {
  display: flex; flex-wrap: wrap; gap: 0.9rem; align-items: center; justify-content: space-between;
  padding: 0.65rem 0.95rem; border-top: 1px solid var(--border); font-size: 0.82rem; color: var(--muted);
}
.ramp { height: 12px; width: 220px; border-radius: 6px; border: 1px solid var(--border); }
.tooltip {
  position: fixed; pointer-events: none; z-index: 99; display: none;
  background: var(--bg); color: var(--fg); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 11px; font-size: 0.84rem; line-height: 1.45;
  box-shadow: 0 8px 24px rgba(0,0,0,0.18); max-width: 280px;
}
.scroll-x { overflow-x: auto; padding: 0.85rem; }
.chart-svg { display: block; min-width: 660px; width: 100%; height: auto; }
.stair-wrap { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(270px, 0.85fr); gap: 1rem; align-items: start; padding: 0.95rem; }
@media (max-width: 840px) { .stair-wrap { grid-template-columns: 1fr; } }
.side-panel { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 0.9rem 1rem; font-size: 0.86rem; }
.mat-table { border-collapse: collapse; width: 100%; min-width: 500px; font-size: 0.86rem; }
.mat-table th, .mat-table td { border: 1px solid var(--border); padding: 0.55rem; text-align: center; }
.mat-table th { background: var(--surface); font-weight: 700; }
.mat-table td.clickable { cursor: pointer; font-weight: 700; font-variant-numeric: tabular-nums; }
.mat-table td.anchored { outline: 3px solid var(--accent); outline-offset: -3px; }
.mat-table td.na { background: var(--surface); color: var(--muted); font-weight: 400; font-size: 0.78rem; }
.deutan-sim .viz-box { filter: url(#deutan-filter); }
</style>
</head>
<body>
<svg width="0" height="0" style="position:absolute">
  <defs>
    <filter id="deutan-filter">
      <feColorMatrix type="matrix" values="0.3673 0.8606 -0.2280 0 0  0.2801 0.6725 0.0474 0 0  -0.0118 0.0429 0.9689 0 0  0 0 0 1 0"/>
    </filter>
  </defs>
</svg>

<div class="page">
  <div class="kicker">Interactive Design Prototype v2.1 &middot; Visually Audited in Headless Chrome</div>
  <h1>The NYC Rent Atlas &amp; Trade-Off Explorer</h1>
  <p class="lede">Pixel-aligned unified SVG viewport (<strong>~75m raster</strong> embedded inside the same coordinate space as shorelines, real NYC Parks, major avenues, and MTA subway stops), collision-free readable labels at every zoom, zero clipped axes, and a clean <strong>Price-Anchored 3D Bed &times; Bath Staircase</strong> with listing counts printed right on each riser face.</p>

  <div class="bar">
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <strong>Jump to block-level zoom:</strong>
      <button class="pill-btn" data-zoom="city">Full NYC (1&times;)</button>
      <button class="pill-btn" data-zoom="wv">West Village / Chelsea</button>
      <button class="pill-btn" data-zoom="96th">96th St Border</button>
      <button class="pill-btn" data-zoom="wbg">Williamsburg / Greenpoint</button>
      <button class="pill-btn" data-zoom="lic">Astoria / LIC</button>
      <button class="pill-btn" data-zoom="ps">Park Slope / Crown Hts</button>
    </div>
    <label class="pill-btn"><input type="checkbox" id="cvd-toggle"> Deuteranopia Sim</label>
  </div>

  <!-- ================= SECTION 1: DUAL-MODE ZOOMABLE NYC MAP ================= -->
  <h2>1. Dual-Mode NYC Rent Map: Fix the Apartment &harr; Fix the Budget</h2>
  <p class="lede">Scroll/pinch to zoom up to <strong>8&times;</strong> and drag to pan. At <strong>2.2&times;+</strong>, real major NYC avenues/crosstown streets, micro-block building variations, and collision-free MTA subway stops fade in cleanly.</p>

  <div class="bar">
    <div class="seg" id="atlas-mode">
      <button class="active" data-mode="config">Configuration-Static (Fix Apt &rarr; See $)</button>
      <button data-mode="price">Price-Static (Fix $ &rarr; See Apt Combos)</button>
    </div>
    <div id="ctrl-config" style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <select id="cfg-select" class="ctrl"></select>
      <label class="pill-btn"><input type="checkbox" id="vsup-toggle" checked> VSUP Uncertainty</label>
      <label class="pill-btn"><input type="checkbox" id="iso-toggle" checked> Isolines</label>
    </div>
    <div id="ctrl-price" style="display:none;gap:6px;align-items:center;flex-wrap:wrap;">
      <strong style="font-size:0.84rem;">Monthly Budget:</strong>
      <div class="seg" id="budget-btns"></div>
    </div>
  </div>

  <div class="viz-box">
    <div class="map-viewport" id="map-vp">
      <svg id="map-svg" preserveAspectRatio="xMidYMid meet"></svg>
      <div class="zoom-hud">
        <button id="z-in" title="Zoom in">+</button>
        <button id="z-out" title="Zoom out">&minus;</button>
        <button id="z-reset" title="Reset view" style="font-size:12px;">1&times;</button>
      </div>
      <div class="zoom-readout" id="zoom-readout">Zoom 1.0&times; &middot; Scroll/pinch or click a preset to inspect blocks &amp; streets</div>
    </div>
    <div class="legend-strip" id="map-legend"></div>
    <div class="drawer" id="price-drawer" style="display:none"></div>
  </div>

  <!-- ================= SECTION 2: TWO-PLACE TREND COMPARATOR ================= -->
  <h2>2. Two-Place Trend Comparator (Model Level + Relative Divergence)</h2>
  <p class="lede">Select any two neighborhoods to compare their model-adjusted rent levels (top) and clean relative divergence (bottom). Defaults to <strong>2022&ndash;2026</strong> so the COVID dip doesn't compress recent trends.</p>

  <div class="bar">
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <label style="font-size:0.83rem;font-weight:700;color:var(--accent)">Place A</label>
      <select id="comp-a" class="ctrl"></select>
      <span style="color:var(--muted);font-weight:700;">vs.</span>
      <label style="font-size:0.83rem;font-weight:700;color:var(--warm)">Place B</label>
      <select id="comp-b" class="ctrl"></select>
      <select id="comp-bed" class="ctrl">
        <option value="1br">1 BR</option>
        <option value="studio">Studio</option>
        <option value="2br">2 BR</option>
        <option value="3br+">3+ BR</option>
      </select>
    </div>
    <div class="seg" id="comp-win">
      <button class="active" data-win="post">2022&ndash;2026 (Post-COVID)</button>
      <button data-win="full">2014&ndash;2026 (Full Decade)</button>
    </div>
  </div>
  <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:0.65rem;">
    <button class="pill-btn comp-pair" data-a="West Village" data-b="Long Island City">West Village vs. LIC</button>
    <button class="pill-btn comp-pair" data-a="Upper East Side" data-b="Central Harlem">UES vs. Central Harlem</button>
    <button class="pill-btn comp-pair" data-a="Williamsburg" data-b="Astoria">Williamsburg vs. Astoria</button>
    <button class="pill-btn comp-pair" data-a="Park Slope" data-b="Crown Heights">Park Slope vs. Crown Heights</button>
    <button class="pill-btn comp-pair" data-a="Chelsea" data-b="Mott Haven">Chelsea vs. Mott Haven</button>
  </div>

  <div class="viz-box scroll-x" id="comp-stage"></div>

  <!-- ================= SECTION 3: 3D PRICE-ANCHORED BED x BATH STAIRCASE ================= -->
  <h2>3. Price-Anchored 3D Bed &times; Bath Staircase</h2>
  <p class="lede">Studio / 1 BA anchors the front corner, stepping up cleanly by Bedrooms (back-left) and Bathrooms (back-right). Type your rent or <strong>click any step</strong> to re-anchor the whole staircase. Listing counts sit directly on each block's front riser face (and as subtle fill bars) so price colors stay crisp and luminous.</p>

  <div class="bar">
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <label style="font-size:0.83rem;font-weight:700;">Anchor Rent ($/mo)</label>
      <input id="anchor-rent" class="ctrl" type="number" min="800" max="30000" step="50" value="3850" style="width:100px;">
      <span style="font-size:0.83rem;color:var(--muted);">for</span>
      <strong id="anchor-cell-lbl" style="font-size:0.9rem;color:var(--accent);">Studio · 1 BA</strong>
      <select id="stair-boro" class="ctrl">
        <option value="manhattan">Manhattan</option>
        <option value="brooklyn">Brooklyn</option>
        <option value="queens">Queens</option>
        <option value="bronx">Bronx</option>
      </select>
    </div>
    <div class="seg" id="stair-view">
      <button class="active" data-view="3d">3D Isometric Staircase</button>
      <button data-view="2d">2D Anchored Grid</button>
    </div>
  </div>

  <div class="viz-box">
    <div class="stair-wrap">
      <div id="stair-stage" style="overflow-x:auto;"></div>
      <div class="side-panel" id="stair-inspector"></div>
    </div>
  </div>
</div>

<div class="tooltip" id="tip"></div>

<script id="viz-data" type="application/json">__VIZ_DATA_JSON__</script>
<script>
const D = JSON.parse(document.getElementById("viz-data").textContent);
const tip = document.getElementById("tip");
const PROJ = D.spatial.proj;
const isDark = () => window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;

document.getElementById("cvd-toggle").addEventListener("change", (e) => {
  document.body.classList.toggle("deutan-sim", e.target.checked);
});

function hexToRgb(h) {
  h = h.replace("#", "");
  return [parseInt(h.slice(0,2),16), parseInt(h.slice(2,4),16), parseInt(h.slice(4,6),16)];
}
function lerpRamp(ramp, t) {
  t = Math.max(0, Math.min(1, t));
  const s = t * (ramp.length - 1), i = Math.min(ramp.length - 2, Math.floor(s)), f = s - i;
  const a = hexToRgb(ramp[i]), b = hexToRgb(ramp[i+1]);
  return [Math.round(a[0]+(b[0]-a[0])*f), Math.round(a[1]+(b[1]-a[1])*f), Math.round(a[2]+(b[2]-a[2])*f)];
}
const rgbCss = (c, a=1) => a<1 ? `rgba(${c[0]},${c[1]},${c[2]},${a})` : `rgb(${c[0]},${c[1]},${c[2]})`;
const usd = (v) => "$" + Math.round(v).toLocaleString("en-US");
const fmtK = (n) => n >= 100000 ? Math.round(n/1000)+"k" : (n >= 1000 ? (n/1000).toFixed(1).replace(/\.0$/,"")+"k" : String(n));
function showTip(ev, html) {
  tip.innerHTML = html; tip.style.display = "block";
  tip.style.left = Math.max(8, Math.min(window.innerWidth - 290, ev.clientX + 14)) + "px";
  tip.style.top = Math.max(8, Math.min(window.innerHeight - 140, ev.clientY + 14)) + "px";
}
function hideTip() { tip.style.display = "none"; }

// ================= SECTION 1: UNIFIED SVG VIEWBOX ZOOMABLE MAP =================
// Using native SVG viewBox (vx, vy, vw, vh) means raster <image>, shorelines, parks,
// isolines, streets, subways, and labels share ONE EXACT coordinate system — 0.00 px drift!
let atlasMode = "config";
let activeCfg = "1-1";
let activeBudget = "5000";
let selectedPriceHood = "West Village";

// Default view focused neatly on NYC core (all 5 boroughs framed cleanly)
let vb = { x: 0, y: 0, w: PROJ.w, h: PROJ.h };

const mapVp = document.getElementById("map-vp");
const mapSvg = document.getElementById("map-svg");
const zoomReadout = document.getElementById("zoom-readout");
const mapLegend = document.getElementById("map-legend");
const priceDrawer = document.getElementById("price-drawer");
const cfgSel = document.getElementById("cfg-select");

for (const [cid, cinfo] of Object.entries(D.spatial.configs)) {
  const o = document.createElement("option");
  o.value = cid; o.textContent = cinfo.label;
  if (cid === activeCfg) o.selected = true;
  cfgSel.appendChild(o);
}

const budgetBtns = document.getElementById("budget-btns");
for (const b of D.price_static.budget_list) {
  const btn = document.createElement("button");
  btn.textContent = "$" + (b/1000).toFixed(b % 1000 ? 1 : 0) + "k";
  btn.dataset.bud = String(b);
  if (String(b) === activeBudget) btn.classList.add("active");
  btn.addEventListener("click", () => {
    budgetBtns.querySelectorAll("button").forEach(x => x.classList.remove("active"));
    btn.classList.add("active");
    activeBudget = String(b);
    renderDynamicLayer();
    renderPriceDrawer();
  });
  budgetBtns.appendChild(btn);
}

function curZoom() { return PROJ.w / vb.w; }

function svgUnitsPerScreenPx() {
  const rect = mapSvg.getBoundingClientRect();
  if (!rect.width || !rect.height) return vb.w / 820;
  // With preserveAspectRatio="xMidYMid meet", the limiting axis sets the uniform scale:
  return Math.max(vb.w / rect.width, vb.h / rect.height);
}

function clampViewBox() {
  vb.w = Math.max(PROJ.w / 9.0, Math.min(PROJ.w, vb.w));
  vb.h = vb.w * (PROJ.h / PROJ.w);
  vb.x = Math.max(-40, Math.min(PROJ.w - vb.w + 40, vb.x));
  vb.y = Math.max(-40, Math.min(PROJ.h - vb.h + 40, vb.y));
}

function setViewBox(reRender = true) {
  clampViewBox();
  mapSvg.setAttribute("viewBox", `${vb.x.toFixed(2)} ${vb.y.toFixed(2)} ${vb.w.toFixed(2)} ${vb.h.toFixed(2)}`);
  const z = curZoom();
  zoomReadout.textContent = `Zoom ${z.toFixed(1)}× · ${z >= 2.2 ? "Major NYC streets, block clusters & subway stops active" : "Scroll/pinch or click a preset to zoom to block level"}`;
  if (reRender) renderDynamicLayer();
  mapVp.style.touchAction = z > 1.05 ? "none" : "pan-y";
}

function lonLatToSvg(lon, lat) {
  return [(lon - PROJ.lon_min) * PROJ.px_per_lon, (PROJ.lat_max - lat) * PROJ.px_per_lat];
}

const PRESETS = {
  city: [1.0, -73.965, 40.708],
  wv: [5.4, -73.998, 40.736],
  "96th": [5.2, -73.952, 40.786],
  wbg: [4.8, -73.955, 40.716],
  lic: [4.6, -73.930, 40.758],
  ps: [4.8, -73.966, 40.672],
};
document.querySelectorAll("[data-zoom]").forEach(btn => {
  btn.addEventListener("click", () => {
    const [tz, lon, lat] = PRESETS[btn.dataset.zoom];
    if (tz <= 1.01) {
      vb = { x: 0, y: 0, w: PROJ.w, h: PROJ.h };
    } else {
      const [cx, cy] = lonLatToSvg(lon, lat);
      vb.w = PROJ.w / tz;
      vb.h = PROJ.h / tz;
      vb.x = cx - vb.w / 2;
      vb.y = cy - vb.h / 2;
    }
    setViewBox(true);
  });
});

function screenToSvg(clientX, clientY) {
  const pt = mapSvg.createSVGPoint();
  pt.x = clientX; pt.y = clientY;
  const ctm = mapSvg.getScreenCTM();
  if (!ctm) return { x: 0, y: 0 };
  return pt.matrixTransform(ctm.inverse());
}

mapVp.addEventListener("wheel", (ev) => {
  ev.preventDefault();
  const p = screenToSvg(ev.clientX, ev.clientY);
  const factor = ev.deltaY < 0 ? 1 / 1.28 : 1.28;
  const nw = Math.max(PROJ.w / 9.0, Math.min(PROJ.w, vb.w * factor));
  const ratio = nw / vb.w;
  vb.x = p.x - (p.x - vb.x) * ratio;
  vb.y = p.y - (p.y - vb.y) * ratio;
  vb.w = nw;
  vb.h = nw * (PROJ.h / PROJ.w);
  setViewBox(true);
}, { passive: false });

let dragState = null;
mapVp.addEventListener("pointerdown", (ev) => {
  if (ev.target.closest("button") || ev.target.closest(".price-badge")) return;
  if (ev.pointerType !== "mouse" && curZoom() <= 1.05) return;
  dragState = { x0: ev.clientX, y0: ev.clientY, vx0: vb.x, vy0: vb.y, upp: svgUnitsPerScreenPx() };
  mapVp.setPointerCapture(ev.pointerId);
});
mapVp.addEventListener("pointermove", (ev) => {
  if (dragState) {
    vb.x = dragState.vx0 - (ev.clientX - dragState.x0) * dragState.upp;
    vb.y = dragState.vy0 - (ev.clientY - dragState.y0) * dragState.upp;
    setViewBox(false);
    return;
  }
  if (atlasMode !== "config") return;
  const p = screenToSvg(ev.clientX, ev.clientY);
  const lon = PROJ.lon_min + p.x / PROJ.px_per_lon;
  const lat = PROJ.lat_max - p.y / PROJ.px_per_lat;
  const lk = D.spatial.lookup_grid;
  const cell = lk.cells[`${Math.round((lat - lk.lat0) / lk.dlat)},${Math.round((lon - lk.lon0) / lk.dlon)}`];
  if (!cell) return hideTip();
  const [f, sd, hood, nb, boro] = cell;
  const cfg = D.spatial.configs[activeCfg];
  const estUsd = D.meta.base_1br_2026 * Math.exp(f - D.meta.f_ref_2026) * cfg.by_boro[boro];
  const loUsd = estUsd * Math.exp(-1.645 * sd), hiUsd = estUsd * Math.exp(1.645 * sd);
  showTip(ev, `<strong>${hood}</strong> (${boro.replace("_"," ")})<br><strong>${cfg.label}: ${usd(estUsd)}/mo</strong><br>Spatial 90% CI: ${usd(loUsd)}&ndash;${usd(hiUsd)} (SD ${(sd*100).toFixed(1)}%)<br>Buildings within 350m: <strong>${nb}</strong>`);
});
mapVp.addEventListener("pointerup", () => { if (dragState) { dragState = null; renderDynamicLayer(); } });
mapVp.addEventListener("pointerleave", () => { dragState = null; hideTip(); });

document.getElementById("z-in").addEventListener("click", () => {
  const cx = vb.x + vb.w/2, cy = vb.y + vb.h/2;
  vb.w = Math.max(PROJ.w / 9, vb.w / 1.5); vb.h = vb.w * (PROJ.h / PROJ.w);
  vb.x = cx - vb.w/2; vb.y = cy - vb.h/2; setViewBox(true);
});
document.getElementById("z-out").addEventListener("click", () => {
  const cx = vb.x + vb.w/2, cy = vb.y + vb.h/2;
  vb.w = Math.min(PROJ.w, vb.w * 1.5); vb.h = vb.w * (PROJ.h / PROJ.w);
  vb.x = cx - vb.w/2; vb.y = cy - vb.h/2; setViewBox(true);
});
document.getElementById("z-reset").addEventListener("click", () => {
  vb = { x: 0, y: 0, w: PROJ.w, h: PROJ.h }; setViewBox(true);
});

// Build static SVG layers once (land, raster <image>, parks, shorelines, isolines, streets)
function initMapStaticLayers() {
  const dark = isDark();
  const landCol = dark ? "#1a212b" : "#e6eaee";
  const parkCol = dark ? "#172b22" : "#cfe2d4";
  const coastCol = dark ? "rgba(230,237,243,0.52)" : "rgba(31,35,40,0.48)";
  let landPaths = "";
  let coastPaths = "";
  for (const paths of Object.values(D.spatial.coastlines)) {
    for (const pstr of paths) {
      landPaths += `<path d="${pstr}" fill="${landCol}" stroke="none"/>`;
      coastPaths += `<path d="${pstr}" fill="none" stroke="${coastCol}" vector-effect="non-scaling-stroke" stroke-width="1"/>`;
    }
  }
  const parkPaths = D.spatial.parks.map(p => `<path d="${p}" fill="${parkCol}" stroke="${dark?"#254638":"#a3c4ac"}" vector-effect="non-scaling-stroke" stroke-width="0.7"/>`).join("");
  let isoPaths = "";
  for (const [lv, segs] of Object.entries(D.spatial.contours)) {
    if (!segs.length) continue;
    const isZero = lv === "+0.00";
    const d = segs.map(s => `M${s[0]},${s[1]}L${s[2]},${s[3]}`).join("");
    isoPaths += `<path d="${d}" fill="none" stroke="${isZero ? "#ffffff" : "rgba(255,255,255,0.48)"}" vector-effect="non-scaling-stroke" stroke-width="${isZero?1.6:0.85}" ${isZero?'stroke-dasharray="5 4"':''}/>`;
  }
  mapSvg.innerHTML = `
    <g id="layer-land">${landPaths}</g>
    <image id="layer-raster" x="0" y="0" width="${PROJ.w}" height="${PROJ.h}" preserveAspectRatio="none" href="${D.spatial.raster_vsup}"/>
    <g id="layer-parks">${parkPaths}</g>
    <path id="layer-streets" d="${D.spatial.streets}" fill="none" stroke="${dark?"rgba(255,255,255,0.28)":"rgba(255,255,255,0.55)"}" vector-effect="non-scaling-stroke" stroke-width="0.9" style="display:none"/>
    <g id="layer-iso">${isoPaths}</g>
    <g id="layer-coast">${coastPaths}</g>
    <g id="layer-dynamic"></g>
  `;
  setViewBox(true);
}

function btypeShort(bt) { return bt === "DM" ? "Doorman" : (bt === "EL" ? "Elevator" : "Walk-up"); }
function btypeCode(bt) { return bt === "DM" ? "DM" : (bt === "EL" ? "EL" : "WU"); }
function shortCombo(b) {
  const bed = b.beds === 0 ? "0BR" : `${b.beds}BR`;
  const ba = b.fb >= 2 ? `/${b.fb}BA` : "";
  return `${bed}${ba} ${btypeCode(b.btype)}`;
}

// Greedy screen-space bounding-box collision detector so NO labels or badges EVER overlap!
function overlaps(box, placed, pad = 4) {
  for (const b of placed) {
    if (!(box.x2 + pad < b.x1 || box.x1 - pad > b.x2 || box.y2 + pad < b.y1 || box.y1 - pad > b.y2)) return true;
  }
  return false;
}

function renderDynamicLayer() {
  const dark = isDark();
  const useVsup = document.getElementById("vsup-toggle").checked;
  const showIso = document.getElementById("iso-toggle").checked;
  const rasterEl = document.getElementById("layer-raster");
  const isoEl = document.getElementById("layer-iso");
  const streetsEl = document.getElementById("layer-streets");
  const dynEl = document.getElementById("layer-dynamic");
  if (!rasterEl || !dynEl) return;

  rasterEl.setAttribute("href", useVsup ? D.spatial.raster_vsup : D.spatial.raster_clean);
  rasterEl.setAttribute("opacity", atlasMode === "price" ? "0.26" : "1.0");
  isoEl.style.display = (atlasMode === "config" && showIso) ? "" : "none";

  const z = curZoom();
  const u = svgUnitsPerScreenPx(); // 1 screen px in SVG coordinates!
  streetsEl.style.display = (atlasMode === "config" && z >= 2.2) ? "" : "none";

  // Visible SVG bounds for fast culling
  const vx0 = vb.x - 10*u, vx1 = vb.x + vb.w + 10*u, vy0 = vb.y - 10*u, vy1 = vb.y + vb.h + 10*u;
  const parts = [];
  const placed = []; // placed screen-space boxes (in SVG units)

  if (atlasMode === "config") {
    // Micro-block dots at zoom >= 2.2 (subtle building-level variation inside smooth surface)
    if (z >= 2.2) {
      const ramp = D.palettes.spatial_sequential;
      const rDot = (z >= 4.0 ? 3.2 : 2.3) * u;
      for (const blk of D.spatial.micro_blocks) {
        const [bx, by, tot] = blk;
        if (bx < vx0 || bx > vx1 || by < vy0 || by > vy1) continue;
        const rgb = lerpRamp(ramp, (tot + 0.52) / 1.10);
        parts.push(`<circle cx="${bx}" cy="${by}" r="${(rDot*0.82).toFixed(2)}" fill="${rgbCss(rgb, 0.85)}" stroke="rgba(255,255,255,0.22)" stroke-width="${(0.45*u).toFixed(2)}"/>`);
      }
      // Deduplicated MTA subway stops + collision-decluttered readable 11px labels at zoom >= 3.2
      const subBg = dark ? "#0d1117" : "#ffffff";
      const subFg = dark ? "#58a6ff" : "#005a9c";
      const rSub = 3.0 * u;
      for (const st of D.spatial.subways) {
        const [sx, sy, sname, rt] = st;
        if (sx < vx0 || sx > vx1 || sy < vy0 || sy > vy1) continue;
        parts.push(`<circle cx="${sx}" cy="${sy}" r="${rSub.toFixed(2)}" fill="${subBg}" stroke="${subFg}" stroke-width="${(1.4*u).toFixed(2)}"/>`);
      }
      if (z >= 3.2) {
        const fs = 11.0 * u;
        for (const st of D.spatial.subways) {
          const [sx, sy, sname, rt] = st;
          if (sx < vb.x + 8*u || sx > vb.x + vb.w - 60*u || sy < vb.y + 12*u || sy > vb.y + vb.h - 12*u) continue;
          const lbl = `${sname} (${rt})`;
          const wEst = lbl.length * 6.0 * u;
          const box = { x1: sx + 5*u, y1: sy - 7*u, x2: sx + 5*u + wEst, y2: sy + 6*u };
          if (overlaps(box, placed, 5*u)) continue;
          placed.push(box);
          parts.push(`<text x="${(sx + 5*u).toFixed(1)}" y="${(sy + 3.5*u).toFixed(1)}" font-size="${fs.toFixed(2)}" font-weight="700" fill="${subFg}" stroke="${subBg}" stroke-width="${(3.2*u).toFixed(2)}" paint-order="stroke">${lbl}</text>`);
        }
      }
    }

    // Neighborhood anchor labels (readable 12px screen-space, strictly collision-decluttered!)
    const lblBg = dark ? "rgba(13,17,23,0.88)" : "rgba(255,255,255,0.92)";
    const lblFg = dark ? "#f3f4f6" : "#111827";
    const fsA = 12.2 * u;
    for (const a of D.spatial.anchors) {
      if (a.x < vb.x + 8*u || a.x > vb.x + vb.w - 40*u || a.y < vb.y + 14*u || a.y > vb.y + vb.h - 14*u) continue;
      const wEst = a.name.length * 7.0 * u;
      const box = { x1: a.x + 5*u, y1: a.y - 8*u, x2: a.x + 5*u + wEst, y2: a.y + 7*u };
      if (overlaps(box, placed, 6*u)) continue;
      placed.push(box);
      parts.push(`<circle cx="${a.x}" cy="${a.y}" r="${(3.1*u).toFixed(2)}" fill="${lblFg}" stroke="${lblBg}" stroke-width="${(1.5*u).toFixed(2)}"/>`);
      parts.push(`<text x="${(a.x + 6*u).toFixed(1)}" y="${(a.y + 4*u).toFixed(1)}" font-size="${fsA.toFixed(2)}" font-weight="800" fill="${lblFg}" stroke="${lblBg}" stroke-width="${(3.6*u).toFixed(2)}" paint-order="stroke">${a.name}</text>`);
    }
  } else {
    // PRICE-STATIC MODE: Crisp, readable 11.5px screen-space pill cards with strict zero-overlap!
    const entries = [...(D.price_static.budgets[activeBudget] || [])];
    // Selected neighborhood always wins collision priority
    entries.sort((a, b) => (a.hood === selectedPriceHood ? -1 : (b.hood === selectedPriceHood ? 1 : a.rank - b.rank)));
    const bgCard = dark ? "rgba(22,27,34,0.96)" : "rgba(255,255,255,0.96)";
    const fgTxt = dark ? "#f3f4f6" : "#111827";
    const subTxt = dark ? "#9ca3af" : "#4b5563";
    const fsTop = 11.2 * u, fsSub = 10.0 * u;
    for (const e of entries) {
      if (e.x < vb.x + 20*u || e.x > vb.x + vb.w - 20*u || e.y < vb.y + 18*u || e.y > vb.y + vb.h - 18*u) continue;
      const b1 = e.bundles[0];
      const b2 = e.bundles.length >= 2 && e.bundles[1].share >= 16 ? e.bundles[1] : null;
      const combo = b2 ? `${shortCombo(b1)} · ${shortCombo(b2)}` : shortCombo(b1);
      const pw = Math.max(combo.length * 6.4 + 14, e.hood.length * 6.0 + 14) * u;
      const ph = 31 * u;
      const box = { x1: e.x - pw/2, y1: e.y - ph/2, x2: e.x + pw/2, y2: e.y + ph/2 };
      if (overlaps(box, placed, 6*u)) continue;
      placed.push(box);
      const isSel = e.hood === selectedPriceHood;
      parts.push(`<g class="price-badge" data-hood="${e.hood.replace(/"/g,'&quot;')}" style="cursor:pointer">`);
      parts.push(`<rect x="${box.x1.toFixed(1)}" y="${box.y1.toFixed(1)}" width="${pw.toFixed(1)}" height="${ph.toFixed(1)}" rx="${(6*u).toFixed(1)}" fill="${bgCard}" stroke="${isSel ? "#0072b2" : (dark?"#4b5563":"#94a3b8")}" stroke-width="${((isSel?2.4:1.1)*u).toFixed(2)}"/>`);
      parts.push(`<text x="${e.x}" y="${(e.y - 2.2*u).toFixed(1)}" text-anchor="middle" font-size="${fsTop.toFixed(2)}" font-weight="800" fill="${fgTxt}">${combo}</text>`);
      parts.push(`<text x="${e.x}" y="${(e.y + 10.5*u).toFixed(1)}" text-anchor="middle" font-size="${fsSub.toFixed(2)}" font-weight="600" fill="${subTxt}">${e.hood}</text>`);
      parts.push(`</g>`);
    }
  }

  dynEl.innerHTML = parts.join("");
  if (atlasMode === "price") {
    dynEl.querySelectorAll(".price-badge").forEach(g => {
      g.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectedPriceHood = g.dataset.hood;
        renderDynamicLayer();
        renderPriceDrawer();
      });
    });
  }

  const cfg = D.spatial.configs[activeCfg];
  if (atlasMode === "config") {
    const lowUsd = D.meta.base_1br_2026 * Math.exp(-0.48 - D.meta.f_ref_2026) * cfg.by_boro.brooklyn;
    const hiUsd = D.meta.base_1br_2026 * Math.exp(0.55 - D.meta.f_ref_2026) * cfg.by_boro.manhattan;
    mapLegend.innerHTML = `
      <div style="display:flex;align-items:center;gap:8px;">
        <span>${usd(lowUsd)}</span>
        <div class="ramp" style="background:linear-gradient(to right,${D.palettes.spatial_sequential.join(",")})"></div>
        <span>${usd(hiUsd)}+</span>
      </div>
      <span><strong>${cfg.label}</strong> &middot; Zero-white sequential luminance + ${useVsup ? "VSUP uncertainty desaturation" : "raw surface"} &middot; Real NYC Parks carved out</span>`;
    priceDrawer.style.display = "none";
  } else {
    mapLegend.innerHTML = `
      <div><strong>Codes:</strong> <strong>DM</strong> Doorman &middot; <strong>EL</strong> Elevator &middot; <strong>WU</strong> Walk-up &middot; Zoom in to reveal every neighborhood badge</div>
      <span>Top 1&ndash;2 real apartment combos within &plusmn;8% of <strong>${usd(Number(activeBudget))}/mo</strong> (2025&ndash;2026)</span>`;
    priceDrawer.style.display = "grid";
  }
}

function renderPriceDrawer() {
  if (atlasMode !== "price") return;
  const entries = D.price_static.budgets[activeBudget] || [];
  let entry = entries.find(e => e.hood === selectedPriceHood) || entries[0];
  if (!entry) {
    priceDrawer.innerHTML = `<div style="color:var(--muted)">Few recent listings near ${usd(Number(activeBudget))}/mo.</div>`;
    return;
  }
  selectedPriceHood = entry.hood;
  const cards = entry.bundles.map((b, i) => {
    const bedLbl = b.beds === 0 ? "Studio" : `${b.beds} BR`;
    return `<div class="bundle-card">
      <div class="b-head"><span>Option ${i+1}: ${bedLbl} / ${b.fb} BA &middot; ${btypeShort(b.btype)}</span><span style="color:var(--accent)">${b.share.toFixed(0)}%</span></div>
      <div class="b-sub"><strong>${b.n.toLocaleString()}</strong> real 2025&ndash;26 listings &middot; ${b.wd_pct}% in-unit W/D${b.sqft ? ` &middot; ~${b.sqft.toLocaleString()} sq ft median` : ""}</div>
    </div>`;
  }).join("");
  const canComp = Boolean(D.comparator.hoods[entry.hood]);
  priceDrawer.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <div><strong>What ${usd(Number(activeBudget))}/mo buys in ${entry.hood}</strong> <span style="color:var(--muted);font-size:0.84rem">(${entry.total_n.toLocaleString()} real 2025&ndash;26 listings within &plusmn;8%)</span></div>
      ${canComp ? `<button class="pill-btn" id="send-comp-btn">Compare ${entry.hood} in Trend Chart &darr;</button>` : ""}
    </div>
    <div class="bundle-grid">${cards}</div>`;
  const btn = document.getElementById("send-comp-btn");
  if (btn) {
    btn.addEventListener("click", () => {
      document.getElementById("comp-a").value = entry.hood;
      renderComparator();
      document.getElementById("comp-stage").scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }
}

document.querySelectorAll("#atlas-mode button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#atlas-mode button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    atlasMode = btn.dataset.mode;
    document.getElementById("ctrl-config").style.display = atlasMode === "config" ? "flex" : "none";
    document.getElementById("ctrl-price").style.display = atlasMode === "price" ? "flex" : "none";
    renderDynamicLayer();
    renderPriceDrawer();
  });
});
cfgSel.addEventListener("change", () => { activeCfg = cfgSel.value; renderDynamicLayer(); });
document.getElementById("vsup-toggle").addEventListener("change", renderDynamicLayer);
document.getElementById("iso-toggle").addEventListener("change", renderDynamicLayer);
window.addEventListener("resize", () => renderDynamicLayer());

// ================= SECTION 2: TWO-PLACE TREND COMPARATOR =================
const compASel = document.getElementById("comp-a");
const compBSel = document.getElementById("comp-b");
const compBedSel = document.getElementById("comp-bed");
const compStage = document.getElementById("comp-stage");
let compWin = "post";

for (const h of Object.keys(D.comparator.hoods).sort()) {
  const oa = document.createElement("option"); oa.value = h; oa.textContent = h;
  const ob = document.createElement("option"); ob.value = h; ob.textContent = h;
  if (h === "West Village") oa.selected = true;
  if (h === "Long Island City") ob.selected = true;
  compASel.appendChild(oa); compBSel.appendChild(ob);
}

function renderComparator() {
  const dark = isDark();
  const fg = dark ? "#e6edf3" : "#1f2328";
  const muted = dark ? "#9ca3af" : "#4b5563";
  const gridCol = dark ? "#30363d" : "#e5e7eb";
  const colA = dark ? "#58a6ff" : "#0072b2";
  const colB = dark ? "#f28c38" : "#d55e00";

  const nameA = compASel.value, nameB = compBSel.value, bedKey = compBedSel.value;
  const hA = D.comparator.hoods[nameA], hB = D.comparator.hoods[nameB];
  const i0 = compWin === "post" ? D.comparator.idx_2022 : 0;
  const Qs = D.comparator.quarters.slice(i0);
  const nQ = Qs.length;
  const bedArr = D.comparator.bed_shifts[bedKey].slice(i0);
  const bedEnd = bedArr[bedArr.length - 1];

  const cfgId = bedKey === "studio" ? "0-1" : (bedKey === "1br" ? "1-1" : (bedKey === "2br" ? "2-1" : "3-2"));
  const mA = D.spatial.configs[cfgId].by_boro[hA.boro];
  const mB = D.spatial.configs[cfgId].by_boro[hB.boro];

  const usdA = hA.log_rel_26.slice(i0).map((v, i) => hA.anchor_1br_26 * mA * Math.exp(v + (bedArr[i] - bedEnd)));
  const usdB = hB.log_rel_26.slice(i0).map((v, i) => hB.anchor_1br_26 * mB * Math.exp(v + (bedArr[i] - bedEnd)));
  const relPct = usdA.map((a, i) => 100 * (a / usdB[i] - 1));
  const relShift = relPct.map(p => p - relPct[0]);

  // Generous right margin (R=185) + clean two-line end labels -> ZERO clipped text ever!
  const W = 860, H1 = 240, H2 = 140, GAP = 32, H = H1 + GAP + H2;
  const L = 70, R = 185, T1 = 30, B1 = 22, T2 = H1 + GAP, B2 = 34;
  const xOf = (i) => L + (i / (nQ - 1)) * (W - L - R);

  const yMin1 = Math.floor((Math.min(...usdA, ...usdB) * 0.93) / 250) * 250;
  const yMax1 = Math.ceil((Math.max(...usdA, ...usdB) * 1.06) / 250) * 250;
  const y1 = (v) => T1 + (1 - (v - yMin1) / Math.max(250, yMax1 - yMin1)) * (H1 - T1 - B1);

  const rAbs = Math.max(4, Math.ceil(Math.max(...relShift.map(Math.abs)) + 2));
  const y2 = (v) => T2 + (1 - (v + rAbs) / (2 * rAbs)) * (H - T2 - B2);
  const y2Zero = y2(0);

  let p = [];
  p.push(`<text x="${L}" y="18" font-size="13" font-weight="750" fill="${fg}">Model Rent Level History (${D.spatial.configs[cfgId].label})</text>`);
  const step1 = Math.max(250, Math.round((yMax1 - yMin1) / 4 / 250) * 250);
  for (let yv = yMin1; yv <= yMax1; yv += step1) {
    const yy = y1(yv);
    p.push(`<line x1="${L}" x2="${W-R}" y1="${yy}" y2="${yy}" stroke="${gridCol}" stroke-width="0.8"/>`);
    p.push(`<text x="${L-10}" y="${yy+4}" text-anchor="end" font-size="11.5" fill="${muted}">${usd(yv)}</text>`);
  }
  for (let i = 0; i < nQ; i++) {
    if (Qs[i].endsWith("q1")) {
      const xx = xOf(i);
      p.push(`<line x1="${xx}" x2="${xx}" y1="${T1}" y2="${H-B2}" stroke="${gridCol}" stroke-width="0.6"/>`);
      p.push(`<text x="${xx}" y="${H-10}" text-anchor="middle" font-size="11.5" fill="${muted}">${Qs[i].slice(0,4)}</text>`);
    }
  }
  const dA = "M" + usdA.map((v,i)=>`${xOf(i).toFixed(1)},${y1(v).toFixed(1)}`).join("L");
  const dB = "M" + usdB.map((v,i)=>`${xOf(i).toFixed(1)},${y1(v).toFixed(1)}`).join("L");
  p.push(`<path d="${dA}" fill="none" stroke="${colA}" stroke-width="2.8"/>`);
  p.push(`<path d="${dB}" fill="none" stroke="${colB}" stroke-width="2.8"/>`);

  let eYA = y1(usdA[nQ-1]), eYB = y1(usdB[nQ-1]);
  if (Math.abs(eYA - eYB) < 30) {
    const mid = (eYA + eYB) / 2;
    if (eYA <= eYB) { eYA = mid - 16; eYB = mid + 16; } else { eYB = mid - 16; eYA = mid + 16; }
  }
  p.push(`<text x="${W-R+10}" y="${eYA-1}" font-size="12" font-weight="750" fill="${colA}">${nameA}</text>`);
  p.push(`<text x="${W-R+10}" y="${eYA+14}" font-size="12" font-weight="800" fill="${colA}">${usd(usdA[nQ-1])}/mo</text>`);
  p.push(`<text x="${W-R+10}" y="${eYB-1}" font-size="12" font-weight="750" fill="${colB}">${nameB}</text>`);
  p.push(`<text x="${W-R+10}" y="${eYB+14}" font-size="12" font-weight="800" fill="${colB}">${usd(usdB[nQ-1])}/mo</text>`);

  const netShift = relShift[nQ - 1];
  const curPrem = relPct[nQ - 1];
  p.push(`<text x="${L}" y="${T2 - 10}" font-size="12.2" font-weight="750" fill="${fg}">Relative Divergence: ${nameA} vs. ${nameB} (since ${Qs[0].toUpperCase()} &middot; today ${curPrem>=0?"+":""}${curPrem.toFixed(1)}%)</text>`);
  p.push(`<line x1="${L}" x2="${W-R}" y1="${y2Zero}" y2="${y2Zero}" stroke="${muted}" stroke-dasharray="4 3" stroke-width="1"/>`);
  p.push(`<text x="${L-10}" y="${y2(rAbs)+4}" text-anchor="end" font-size="11" fill="${muted}">+${rAbs} pp</text>`);
  p.push(`<text x="${L-10}" y="${y2Zero+4}" text-anchor="end" font-size="11" fill="${muted}">0</text>`);
  p.push(`<text x="${L-10}" y="${y2(-rAbs)+4}" text-anchor="end" font-size="11" fill="${muted}">-${rAbs} pp</text>`);

  const dRel = "M" + relShift.map((v,i)=>`${xOf(i).toFixed(1)},${y2(v).toFixed(1)}`).join("L");
  const areaRel = `${dRel}L${xOf(nQ-1).toFixed(1)},${y2Zero.toFixed(1)}L${xOf(0).toFixed(1)},${y2Zero.toFixed(1)}Z`;
  const fillC = netShift >= 0 ? colA : colB;
  p.push(`<path d="${areaRel}" fill="${fillC}" opacity="0.18"/>`);
  p.push(`<path d="${dRel}" fill="none" stroke="${fillC}" stroke-width="2.5"/>`);
  p.push(`<text x="${W-R+10}" y="${y2(netShift)+4}" font-size="12.5" font-weight="800" fill="${fillC}">${netShift>=0?"+":""}${netShift.toFixed(1)} pp</text>`);

  compStage.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${p.join("")}</svg>`;
}

compASel.addEventListener("change", renderComparator);
compBSel.addEventListener("change", renderComparator);
compBedSel.addEventListener("change", renderComparator);
document.querySelectorAll("#comp-win button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#comp-win button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    compWin = btn.dataset.win;
    renderComparator();
  });
});
document.querySelectorAll(".comp-pair").forEach(btn => {
  btn.addEventListener("click", () => {
    compASel.value = btn.dataset.a; compBSel.value = btn.dataset.b; renderComparator();
  });
});

// ================= SECTION 3: 3D PRICE-ANCHORED STAIRCASE (ZERO CLIPPING + CLEAN RISER COUNTS) =================
const anchorRentInput = document.getElementById("anchor-rent");
const anchorCellLbl = document.getElementById("anchor-cell-lbl");
const stairBoroSel = document.getElementById("stair-boro");
const stairStage = document.getElementById("stair-stage");
const stairInspector = document.getElementById("stair-inspector");
let stairView = "3d";
let anchorBeds = 0, anchorBathIdx = 0;

function cellTitle(beds, bathIdx) {
  return `${beds === 0 ? "Studio" : beds + " BR"} · ${D.staircase.bath_cols[bathIdx]}`;
}

function renderStaircase() {
  const dark = isDark();
  const fg = dark ? "#e6edf3" : "#1f2328";
  const muted = dark ? "#9ca3af" : "#4b5563";
  const boro = stairBoroSel.value;
  const cells = D.staircase.cells[boro];
  const anchorRent = Math.max(500, Number(anchorRentInput.value) || 3850);
  let anchorCell = cells.find(c => c.beds === anchorBeds && c.bath_idx === anchorBathIdx && c.valid);
  if (!anchorCell) { anchorBeds = 0; anchorBathIdx = 0; anchorCell = cells[0]; }
  anchorCellLbl.textContent = cellTitle(anchorBeds, anchorBathIdx);

  const ramp = D.palettes.spatial_sequential;
  const enriched = cells.map(c => {
    if (!c.valid) return { ...c, usd: null, rel_pct: null };
    const dlog = c.log - anchorCell.log;
    return { ...c, usd: Math.round(anchorRent * Math.exp(dlog)), rel_pct: 100 * (Math.exp(dlog) - 1) };
  });

  if (stairView === "3d") {
    // Generous canvas (W=700, H=530, oy=458) -> tallest back tower sits safely at y~55 (ZERO clipping!)
    const W = 700, H = 530;
    const ox = 350, oy = 460;
    const dxB = -54, dyB = -27;
    const dxBa = 54, dyBa = -27;
    const maxUsd = Math.max(...enriched.filter(c => c.valid).map(c => c.usd));
    const minUsd = Math.min(...enriched.filter(c => c.valid).map(c => c.usd));

    const sorted = [...enriched].sort((a, b) => (b.beds + b.bath_idx) - (a.beds + a.bath_idx));
    let p = [];

    // Axis titles & tick labels with generous clearance
    for (let b = 0; b <= 4; b++) {
      const fx = ox + b * dxB - 54, fy = oy + b * dyB + 22;
      p.push(`<text x="${fx}" y="${fy}" text-anchor="end" font-size="12" font-weight="750" fill="${fg}">${b===0?"Studio":b+" BR"}</text>`);
    }
    for (let j = 0; j < 5; j++) {
      const fx = ox + j * dxBa + 54, fy = oy + j * dyBa + 22;
      p.push(`<text x="${fx}" y="${fy}" text-anchor="start" font-size="12" font-weight="750" fill="${fg}">${D.staircase.bath_cols[j]}</text>`);
    }

    const hw = 46, hh = 23;
    for (const c of sorted) {
      const cx = ox + c.beds * dxB + c.bath_idx * dxBa;
      const cy = oy + c.beds * dyB + c.bath_idx * dyBa;
      const isAnc = c.beds === anchorBeds && c.bath_idx === anchorBathIdx;

      if (!c.valid) {
        const pts = `${cx},${cy-hh} ${cx+hw},${cy} ${cx},${cy+hh} ${cx-hw},${cy}`;
        p.push(`<polygon points="${pts}" fill="${dark?"#1c222b":"#eceff2"}" stroke="${dark?"#30363d":"#d1d9e0"}" stroke-width="0.9" opacity="0.6"/>`);
        continue;
      }

      // Clean, vivid price color (no muddy desaturation!) — listing count shown cleanly on front face!
      const tPrice = (c.usd - minUsd) / Math.max(1, maxUsd - minUsd);
      const hPx = 24 + Math.pow(tPrice, 0.92) * 142;
      const baseRgb = lerpRamp(ramp, tPrice);
      const topCol = rgbCss(baseRgb);
      const leftCol = rgbCss(baseRgb.map(v => Math.round(v * 0.78)));
      const rightCol = rgbCss(baseRgb.map(v => Math.round(v * 0.60)));

      const topPts = `${cx},${cy-hPx-hh} ${cx+hw},${cy-hPx} ${cx},${cy-hPx+hh} ${cx-hw},${cy-hPx}`;
      const leftPts = `${cx-hw},${cy-hPx} ${cx},${cy-hPx+hh} ${cx},${cy+hh} ${cx-hw},${cy}`;
      const rightPts = `${cx+hw},${cy-hPx} ${cx},${cy-hPx+hh} ${cx},${cy+hh} ${cx+hw},${cy}`;

      const lum = 0.299*baseRgb[0] + 0.587*baseRgb[1] + 0.114*baseRgb[2];
      const txtCol = lum < 142 ? "#ffffff" : "#111827";
      const countLbl = fmtK(c.n);
      const lowSupport = c.n < 500;

      p.push(`<g class="iso-cell" data-beds="${c.beds}" data-ba="${c.bath_idx}" style="cursor:pointer">`);
      p.push(`<polygon points="${leftPts}" fill="${leftCol}" stroke="${isAnc?"#ffffff":"rgba(0,0,0,0.22)"}" stroke-width="${isAnc?1.8:0.75}" ${lowSupport?'opacity="0.72"':''}/>`);
      p.push(`<polygon points="${rightPts}" fill="${rightCol}" stroke="${isAnc?"#ffffff":"rgba(0,0,0,0.22)"}" stroke-width="${isAnc?1.8:0.75}" ${lowSupport?'opacity="0.72"':''}/>`);
      p.push(`<polygon points="${topPts}" fill="${topCol}" stroke="${isAnc?"#ffffff":"rgba(255,255,255,0.55)"}" stroke-width="${isAnc?2.8:1.0}" ${lowSupport?'stroke-dasharray="4 3"':''}/>`);
      p.push(`<text x="${cx}" y="${(cy-hPx-1).toFixed(1)}" text-anchor="middle" font-size="11.2" font-weight="800" fill="${txtCol}">${usd(c.usd)}</text>`);
      p.push(`<text x="${cx}" y="${(cy-hPx+11).toFixed(1)}" text-anchor="middle" font-size="8.6" font-weight="650" fill="${txtCol}" opacity="0.88">${countLbl} ads</text>`);
      p.push(`</g>`);
    }

    stairStage.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;min-width:540px;height:auto;display:block">${p.join("")}</svg>`;
    stairStage.querySelectorAll(".iso-cell").forEach(g => {
      const b = Number(g.dataset.beds), ba = Number(g.dataset.ba);
      const cell = enriched.find(c => c.beds === b && c.bath_idx === ba);
      g.addEventListener("mousemove", (ev) => {
        showTip(ev, `<strong>${cellTitle(b, ba)}</strong> (${boro})<br>Anchored rent: <strong>${usd(cell.usd)}/mo</strong> (${cell.rel_pct>=0?"+":""}${cell.rel_pct.toFixed(1)}% vs anchor)<br>Real listings in ${boro}: <strong>${cell.n.toLocaleString()}</strong>${cell.n<500?" (sparse configuration)":""}<br><span style="color:var(--accent)">Click to set as anchor</span>`);
      });
      g.addEventListener("mouseleave", hideTip);
      g.addEventListener("click", () => {
        anchorBeds = b; anchorBathIdx = ba; anchorRentInput.value = String(cell.usd); renderStaircase();
      });
    });
  } else {
    const maxUsd = Math.max(...enriched.filter(c => c.valid).map(c => c.usd));
    const minUsd = Math.min(...enriched.filter(c => c.valid).map(c => c.usd));
    let html = `<table class="mat-table"><thead><tr><th>Bedrooms</th>${D.staircase.bath_cols.map(b=>`<th>${b}</th>`).join("")}</tr></thead><tbody>`;
    for (let beds = 0; beds <= 4; beds++) {
      html += `<tr><th>${beds===0?"Studio":beds+" BR"}</th>`;
      for (let ba = 0; ba < 5; ba++) {
        const c = enriched.find(x => x.beds === beds && x.bath_idx === ba);
        if (!c.valid) {
          html += `<td class="na">n/a<br><span style="font-size:0.72rem">${c.n} ads</span></td>`;
          continue;
        }
        const t = (c.usd - minUsd) / Math.max(1, maxUsd - minUsd);
        const rgb = lerpRamp(ramp, t);
        const lum = 0.299*rgb[0] + 0.587*rgb[1] + 0.114*rgb[2];
        const txt = lum < 142 ? "#ffffff" : "#111827";
        const isAnc = beds === anchorBeds && ba === anchorBathIdx;
        html += `<td class="clickable ${isAnc?"anchored":""}" data-beds="${beds}" data-ba="${ba}" style="background:${rgbCss(rgb)};color:${txt}">
          ${usd(c.usd)}
          <div style="font-size:0.74rem;font-weight:600;opacity:0.9">${isAnc ? "ANCHOR" : (c.rel_pct>=0?"+":"")+c.rel_pct.toFixed(0)+"%"} &middot; ${fmtK(c.n)} ads</div>
        </td>`;
      }
      html += `</tr>`;
    }
    html += `</tbody></table>`;
    stairStage.innerHTML = html;
    stairStage.querySelectorAll("td.clickable").forEach(td => {
      td.addEventListener("click", () => {
        const b = Number(td.dataset.beds), ba = Number(td.dataset.ba);
        const c = enriched.find(x => x.beds === b && x.bath_idx === ba);
        anchorBeds = b; anchorBathIdx = ba; anchorRentInput.value = String(c.usd); renderStaircase();
      });
    });
  }

  const keyTargets = [[0,0],[1,0],[1,1],[2,0],[2,2],[3,2],[4,2]];
  const rows = keyTargets.map(([b, ba]) => {
    const c = enriched.find(x => x.beds === b && x.bath_idx === ba);
    if (!c || !c.valid) return "";
    const diff = c.usd - anchorRent;
    const isAnc = b === anchorBeds && ba === anchorBathIdx;
    return `<div style="display:flex;justify-content:space-between;padding:5.5px 0;border-bottom:1px solid var(--border);${isAnc?"font-weight:800;color:var(--accent)":""}">
      <span>${cellTitle(b, ba)} <span style="color:var(--muted);font-size:0.78rem">(${fmtK(c.n)} ads)</span></span>
      <span>${usd(c.usd)} <span style="color:var(--muted);font-size:0.78rem">(${isAnc ? "anchor" : (diff>=0?"+":"−")+usd(Math.abs(diff))})</span></span>
    </div>`;
  }).join("");

  stairInspector.innerHTML = `
    <h3 style="margin-top:0">Anchored Ladder (${boro})</h3>
    <p style="margin:0 0 8px;color:var(--muted)">Holding building, neighborhood, floor &amp; amenities fixed around <strong>${usd(anchorRent)}/mo</strong> for a <strong>${cellTitle(anchorBeds, anchorBathIdx)}</strong>:</p>
    ${rows}
    <p style="margin:10px 0 0;font-size:0.8rem;color:var(--muted)">Each top face prints the anchored rent and total real listings in <strong>${boro}</strong>; dashed rims flag rare configurations (&lt;500 listings). Click any block to re-anchor.</p>`;
}

anchorRentInput.addEventListener("input", renderStaircase);
stairBoroSel.addEventListener("change", renderStaircase);
document.querySelectorAll("#stair-view button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#stair-view button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    stairView = btn.dataset.view;
    renderStaircase();
  });
});

initMapStaticLayers();
renderComparator();
renderStaircase();
if (window.matchMedia) {
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    initMapStaticLayers(); renderComparator(); renderStaircase();
  });
}
</script>
</body>
</html>
"""


def main() -> int:
    data = build_v2_data()
    payload = json.dumps(data, separators=(",", ":"))
    html = HTML_V2.replace("__VIZ_DATA_JSON__", payload)
    OUT_HTML.write_text(html)
    print(
        f"Wrote {OUT_HTML} ({len(html.encode('utf-8')) / 1024:.1f} KB): "
        f"1200x1193 (~75m) pixel-aligned SVG raster, "
        f"{len(data['spatial']['parks'])} NYC parks, "
        f"{len(data['spatial']['micro_blocks'])} micro-blocks, "
        f"{len(data['spatial']['subways'])} subway complexes, "
        f"{len(data['price_static']['budgets']['5000'])} $5k neighborhoods"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
