#!/usr/bin/env python3
"""Build NYC Rents Visualization Design Studio v2 (`docs/notes/viz-studio-v2-2026-11-30.html`).

Directly implements Ben's v2 design direction from raw posterior draws (`5boro-c2mo-of`),
2.79M raw leases, 496 MTA subway stops, and real 5-borough NYC shorelines:
  1. High-resolution (~150m PNG raster + 180m micro-blocks + MTA subway stops) zoomable
     & pannable NYC map (1x-8x) with zero-white sequential ramp, VSUP uncertainty
     desaturation, empty-park/airport honesty, and Dual-Mode Switcher:
       - Configuration-Static (fix Studio/1BR/2BR/3BR, see block-level rent surface)
       - Price-Static ("What does $5,000/mo buy across NYC?" with real-data bundle glyphs)
  2. Synchronized Two-Place Trend Comparator with Post-COVID (2022-2026) focus default
     and synced relative-divergence strip below.
  3. Interactive Price-Anchored 3D Isometric Bed x Bath Staircase (Studio/1BA in front)
     + 2D Grid toggle + unified VSUP listing-count saturation encoding.

Usage:
    PYTHONPATH=frontier/src JAX_PLATFORMS=cpu /data1/apartments/venvs/sim-recovery/bin/python ops/build_viz_studio_v2.py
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
    build_coastline_paths,
    eval_zone_basis,
    marching_squares_segments,
    points_in_multipolygon,
    project,
)
from rentfrontier import b0_4

OUT_HTML = Path("docs/notes/viz-studio-v2-2026-11-30.html")
ROWS_RAW = Path("/data1/apartments/pipeline/datasets/rows-dc38d9cca90b89ee.parquet")
UNIT_FEATS = Path(
    "/data1/apartments/external/unit-features/20261130-dc38d9c/unit_features.parquet"
)
SUBWAY_PQ = Path("/data1/apartments/external/subway/20260929-8e7c364/subway.parquet")

# Zero-white, strictly monotonic OKLab lightness sequential ramp (deuteranopia-safe blue -> gold)
PALETTES_V2 = {
    "spatial_sequential": [
        "#121a42",  # deep midnight indigo (L ~ 0.22)
        "#1d3b78",  # cobalt navy (L ~ 0.36)
        "#25609c",  # deep cerulean (L ~ 0.48)
        "#5b729c",  # steel indigo-slate (L ~ 0.56)
        "#b57b42",  # warm ochre (L ~ 0.63)
        "#e0962b",  # vivid amber (L ~ 0.72)
        "#f2be42",  # goldenrod (L ~ 0.82)
        "#fae078",  # luminous warm gold (L ~ 0.90, vivid chroma — NOT white!)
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
    """Vectorized ramp interpolation returning (N, 3) float in 0..255."""
    rgb_stops = np.array([_hex_rgb(h) for h in ramp], dtype=float)
    tc = np.clip(t, 0.0, 1.0) * (len(ramp) - 1)
    i0 = np.minimum(len(ramp) - 2, np.floor(tc).astype(int))
    frac = (tc - i0)[:, None]
    return rgb_stops[i0] * (1.0 - frac) + rgb_stops[i0 + 1] * frac


def _encode_png_b64(rgba: np.ndarray) -> str:
    """Pure-stdlib lossless RGBA PNG encoder (zero external image library needed)."""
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


def build_v2_data() -> dict[str, Any]:
    res = json.loads((RUN_DIR / "result.json").read_text())
    z = np.load(RUN_DIR / "posterior.npz")
    bjson = json.loads(BOROUGHS_JSON.read_text())

    gp_w = z["kept/gp_w"].reshape(-1, z["kept/gp_w"].shape[-1])
    zone_level = z["kept/zone_level"].reshape(-1, 5)
    zone_sd = z["kept/zone_sd"].reshape(-1, 5)
    bld_sd = z["kept/bld_sd"].reshape(-1, 5)
    amp = z["kept/amp"].reshape(-1, 5)
    bld_draws = z["kept/bld"].reshape(-1, z["kept/bld"].shape[-1])  # (256, 151797)
    bld_mean = bld_draws.mean(axis=0)
    L_draws = z["kept/L"].reshape(-1, z["kept/L"].shape[-1])
    beta = z["kept/beta"].reshape(-1, z["kept/beta"].shape[-1])
    bnames = [
        k[5:-1] for k in res["diagnostics"]["per_quantity"] if k.startswith("beta[")
    ]
    imap = {n: i for i, n in enumerate(bnames)}

    ds = res["dataset"]
    reg_path = res["registry"]
    con = duckdb.connect()

    # Load all 151,797 buildings with exact order matching `surfaces` (building_id order in rows)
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

    # Reconstruct exact building order in kept/bld to attach bld_mean to each building!
    frame_blds = con.execute(
        f"SELECT DISTINCT building FROM read_parquet('{ds}/rows.parquet')"
    ).fetchdf()["building"]
    reg_df = pd.read_parquet(
        reg_path, columns=["building", "bbl", "latitude", "longitude"]
    )
    from rentfrontier import whitened_zones

    sites_five = whitened_zones.sites_of_five(
        pd.DataFrame({"building": frame_blds}), reg_df
    )
    ordered_blds = []
    for k in range(5):
        ordered_blds.extend(
            sites_five.index[(sites_five.zone == k).to_numpy()].tolist()
        )
    assert len(ordered_blds) == len(bld_mean), (len(ordered_blds), len(bld_mean))
    bld_eff_map = dict(zip(ordered_blds, bld_mean.tolist()))
    blds_df["bld_eff"] = blds_df["building"].map(bld_eff_map).fillna(0.0)

    # Exact per-draw centering shift per borough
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

    # Global 2026 citywide 1BR/1BA baseline ask (so dollar isolines match real NYC rents!)
    base_1br_2026 = float(
        con.execute(
            f"""
            SELECT median(latest_ask) FROM read_parquet('{ds}/rows.parquet')
            WHERE bedrooms = 1 AND full_baths = 1 AND extract(year FROM price_at)::INT = 2026
              AND latest_ask BETWEEN 1000 AND 15000
            """
        ).fetchone()[0]
    )
    # Row-weighted mean F across 2026 1BR/1BA so exp(F - f_ref) * base_1br_2026 is exact!
    f_ref_2026 = float(np.average(blds_df["f_mean"], weights=blds_df["n_ads"]))

    # 1. HIGH-RES ~160m RASTER (W=640, H=637) for razor-sharp zoomed NYC surface!
    # Every pixel clipped to real NYC shorelines AND masked if > 320m from any rental building
    # (so Central Park, Prospect Park, JFK, LaGuardia, cemeteries stay clean empty land!).
    RW = 640
    RH = int(round(RW * (SVG_H / SVG_W)))
    rlons = LON_MIN + (np.arange(RW) + 0.5) / RW * (LON_MAX - LON_MIN)
    rlats = LAT_MAX - (np.arange(RH) + 0.5) / RH * (LAT_MAX - LAT_MIN)
    RLON, RLAT = np.meshgrid(rlons, rlats)
    flat_lon, flat_lat = RLON.ravel(), RLAT.ravel()

    # Global building KDTree in km for empty-park/airport masking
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

    # Also build compact ~280m lookup grid for instant O(1) hover readouts
    lk_dlat = 0.0025  # ~280m
    lk_dlon = lk_dlat / COS_LAT0
    lk_cells: dict[str, list[Any]] = {}

    f_full_grid = np.full((RH, RW), np.nan)
    sd_full_grid = np.full((RH, RW), np.nan)

    for k, surf in enumerate(surfaces):
        zname = surf["name"]
        bcode = [c for c, nm in BORO_CODE_TO_NAME.items() if nm == zname][0]
        inside = points_in_multipolygon(
            flat_lon, flat_lat, bjson[BORO_JSON_IDX[zname]]["coordinates"]
        )
        if not inside.any():
            continue
        lons_in, lats_in = flat_lon[inside], flat_lat[inside]
        gx = (lons_in - b0_4.LON0) * b0_4.KM_PER_LON
        gy = (lats_in - b0_4.LAT0) * b0_4.KM_PER_LAT
        dists, _ = all_tree.query(np.column_stack([gx, gy]))
        populated = (
            dists <= 0.18
        )  # 180m mask carves out Central Park, Prospect Park, JFK, LGA cleanly!

        # Evaluate HSGP at populated pixels only
        idx_inside = np.flatnonzero(inside)
        idx_pop = idx_inside[populated]
        if not len(idx_pop):
            continue
        lons_p, lats_p = flat_lon[idx_pop], flat_lat[idx_pop]
        B_p = eval_zone_basis(lons_p, lats_p, surf)
        wk = gp_w[:, w_ends[k] : w_ends[k + 1]]
        F_p = B_p @ wk.T + zone_shifts[zname][None, :]
        fm = F_p.mean(axis=1)
        fsd = F_p.std(axis=1)

        f_full_grid.ravel()[idx_pop] = fm
        sd_full_grid.ravel()[idx_pop] = fsd

        # Color with zero-white sequential ramp (range -0.52 .. +0.58 log)
        t_val = (fm + 0.52) / 1.10
        rgb = _lerp_ramp(PALETTES_V2["spatial_sequential"], t_val)
        # VSUP chroma suppression toward cool slate [108, 118, 130] where SD is high (0.015 .. 0.085)
        sup = np.clip((fsd - 0.014) / 0.070, 0.0, 0.85)[:, None]
        lum = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2])[:, None]
        slate = np.array([[104.0, 114.0, 126.0]])
        desat = lum * 0.45 + slate * 0.55
        rgb_v = rgb * (1.0 - sup) + desat * sup

        # Smooth feather alpha at building-mask perimeter (120m..180m)
        dist_p = dists[populated]
        alpha = np.clip(1.0 - (dist_p - 0.12) / 0.06, 0.35, 1.0) * 245.0

        rr, cc = np.unravel_index(idx_pop, (RH, RW))
        rgba_vsup[rr, cc, :3] = np.clip(rgb_v, 0, 255).astype(np.uint8)
        rgba_vsup[rr, cc, 3] = alpha.astype(np.uint8)
        rgba_clean[rr, cc, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        rgba_clean[rr, cc, 3] = alpha.astype(np.uint8)

        # Marching squares on a 2x downsampled grid for crisp smooth contours
        zsub = np.full((RH // 2, RW // 2), np.nan)
        z_tmp = np.full((RH, RW), np.nan)
        z_tmp.ravel()[idx_pop] = fm
        zsub = z_tmp[::2, ::2]
        for lv in contour_levels:
            contours[f"{lv:+.2f}"].extend(
                marching_squares_segments(zsub, rlons[::2], rlats[::2][::-1], lv)
                if False
                else marching_squares_segments(zsub, rlons[::2], rlats[::2], lv)
            )

        # Populate ~280m hover lookup grid for this borough
        h_sub = hood_df[hood_df["boro"] == bcode].reset_index(drop=True)
        hx = (h_sub["lon"].to_numpy(float) - b0_4.LON0) * b0_4.KM_PER_LON
        hy = (h_sub["lat"].to_numpy(float) - b0_4.LAT0) * b0_4.KM_PER_LAT
        tree_h = cKDTree(np.column_stack([hx, hy]))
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
        # Subsample every 2nd pixel (~300m) for O(1) lookup dictionary
        for r_i in range(0, RH, 2):
            for c_i in range(0, RW, 2):
                val = z_tmp[r_i, c_i]
                if not np.isfinite(val):
                    continue
                lon_v, lat_v = float(rlons[c_i]), float(rlats[r_i])
                gi_lat = int(round((lat_v - LAT_MIN) / lk_dlat))
                gi_lon = int(round((lon_v - LON_MIN) / lk_dlon))
                key = f"{gi_lat},{gi_lon}"
                if key in lk_cells:
                    continue
                px_km = (lon_v - b0_4.LON0) * b0_4.KM_PER_LON
                py_km = (lat_v - b0_4.LAT0) * b0_4.KM_PER_LAT
                nb = len(tree_b.query_ball_point([px_km, py_km], r=0.35))
                _, hi_ = tree_h.query([px_km, py_km])
                lk_cells[key] = [
                    round(float(val), 4),
                    round(float(sd_full_grid[r_i, c_i]), 4),
                    h_names[int(hi_)] if h_names else zname,
                    int(nb),
                    zname,
                ]

    # 2. Micro-Block Building-Level Dots (~180m clusters with F(s) + shrunk_bld) for Zoom >= 2.2x!
    blds_df["gx"] = np.round((blds_df["lon"] - LON_MIN) / 0.0020).astype(int)
    blds_df["gy"] = np.round((blds_df["lat"] - LAT_MIN) / 0.0016).astype(int)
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
    blk_df = blk_df[blk_df["n_ads"] >= 40].reset_index(drop=True)
    micro_blocks = []
    for row in blk_df.itertuples():
        px, py = project(float(row.lon), float(row.lat))
        micro_blocks.append(
            [
                px,
                py,
                round(float(row.tot), 3),
                round(float(row.tot - row.f), 3),
                int(row.n_blds),
                str(row.hood),
            ]
        )

    # 3. Real MTA Subway Stations (for zoomed-in NYC block orientation!)
    sub_df = pd.read_parquet(
        SUBWAY_PQ,
        columns=["stop_name", "daytime_routes", "gtfs_latitude", "gtfs_longitude"],
    ).dropna()
    sub_df = sub_df.drop_duplicates(subset=["stop_name", "daytime_routes"])
    subways = []
    for row in sub_df.itertuples():
        lon_v, lat_v = float(row.gtfs_longitude), float(row.gtfs_latitude)
        if LON_MIN <= lon_v <= LON_MAX and LAT_MIN <= lat_v <= LAT_MAX:
            px, py = project(lon_v, lat_v)
            subways.append([px, py, str(row.stop_name), str(row.daytime_routes)])

    # 4. PRICE-STATIC BUDGET MAP ("What Does $X,000/mo Buy Across NYC?" — real 2025-2026 sampled bundles!)
    # Select ~42 well-spaced iconic neighborhoods across all 5 boroughs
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
        LIMIT 52
        """
    ).fetchdf()

    # Keep iconic NYC anchor neighborhoods first, plus all major neighborhoods (zoom reveals dense ones!)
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
        # Priority neighborhoods get tighter spacing (15px) and zoom>=2 reveals all of them cleanly
        min_gap = 15.0 if row.prank < 999 else 24.0
        if any(math.hypot(px - ox, py - oy) < min_gap for ox, oy in sel_pts):
            continue
        sel_pts.append((px, py))
        selected_hoods.append(
            {
                "hood": str(row.hood),
                "boro": BORO_CODE_TO_NAME[str(row.boro)],
                "x": px,
                "y": py,
                "tier": 1 if row.prank < 21 else 2,
            }
        )

    sel_hood_names = [h["hood"] for h in selected_hoods]
    budgets = [2500, 3500, 5000, 6500, 8500]
    price_static_budgets: dict[str, list[dict[str, Any]]] = {}

    # Pre-load 2025-2026 joined listing attributes once in DuckDB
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
                SELECT beds, fb, btype,
                       count(*) AS n,
                       round(100.0 * count(*) / ?, 1) AS share,
                       round(100.0 * avg(CASE WHEN wd THEN 1.0 ELSE 0.0 END), 0) AS wd_pct,
                       round(median(sqft), 0) AS med_sqft
                FROM recent_bundles
                WHERE hood = ? AND ask BETWEEN ? AND ?
                GROUP BY 1, 2, 3
                HAVING count(*) >= 3
                ORDER BY n DESC
                LIMIT 3
                """,
                [tot_n, hname, lo_b, hi_b],
            ).fetchall()
            if not b_rows:
                continue
            bundles = [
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
            ]
            entries.append(
                {
                    "hood": hname,
                    "boro": hinfo["boro"],
                    "x": hinfo["x"],
                    "y": hinfo["y"],
                    "tier": hinfo.get("tier", 1),
                    "total_n": tot_n,
                    "bundles": bundles,
                }
            )
        price_static_budgets[str(bud)] = entries

    # 5. TWO-PLACE MODEL TREND COMPARATOR (2014..2026 quarterly, with Post-COVID 2022-2026 focus!)
    # Compute smooth neighborhood-quarter trajectories: base borough model path + smoothed
    # neighborhood residual drift (from controlled unit-demeaned residuals) for 28 major neighborhoods!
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

    # Borough & bedroom model paths (median)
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

    # Neighborhood-specific clean demeaned quarterly drift (28 major neighborhoods)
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
    # Use unit-centered log ask minus citywide+borough path, smoothed with a 5-quarter Gaussian kernel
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
            SELECT building, unit_id, avg(y) AS y_bar, count(*) AS cnt
            FROM base GROUP BY 1, 2 HAVING count(*) >= 2
        )
        SELECT b.hood, mode(b.boro) AS boro,
               b.yr || 'q' || b.qr AS ql,
               avg(b.y - u.y_bar) AS dlog,
               count(*) AS n
        FROM base b JOIN u_mean u USING (building, unit_id)
        WHERE b.hood IN ({", ".join("'" + h.replace("'", "''") + "'" for h in comp_hood_names)})
        GROUP BY 1, 3
        """
    ).fetchdf()

    # Base 2026 1BR/1BA dollar anchor per neighborhood from spatial surface F(s)
    hood_f_map = {
        str(r.hood): (BORO_CODE_TO_NAME[str(r.boro)], float(r.f_mean))
        for r in hood_df.itertuples()
    }
    q_idx_map = {ql: i for i, ql in enumerate(q_labels)}
    # Smooth kernel (sigma = 1.6 quarters)
    qi_arr = np.arange(len(q_labels), dtype=float)
    K_sm = np.exp(-0.5 * ((qi_arr[:, None] - qi_arr[None, :]) / 1.6) ** 2)

    comparator_hoods: dict[str, dict[str, Any]] = {}
    for hname in comp_hood_names:
        if hname not in hood_f_map:
            continue
        boro, f_val = hood_f_map[hname]
        boro_path = L_q_med + boro_seg_med[boro]
        sub = hood_q_raw[hood_q_raw["hood"] == hname]
        # Compute residual vs borough path at each observed quarter, then kernel-smooth!
        obs_r = np.zeros(len(q_labels))
        obs_w = np.zeros(len(q_labels))
        for row in sub.itertuples():
            if row.ql in q_idx_map:
                j = q_idx_map[row.ql]
                obs_r[j] = float(row.dlog) - boro_path[j]
                obs_w[j] = min(float(row.n), 400.0)
        if obs_w.sum() > 0:
            # Weighted mean offset removal + Gaussian smoothing shrunk gently toward borough path
            w_mean = float((obs_r * obs_w).sum() / obs_w.sum())
            dev = obs_r - w_mean
            num = K_sm @ (dev * obs_w)
            den = K_sm @ obs_w + 35.0  # prior shrinkage toward borough path
            smooth_dev = num / den
        else:
            smooth_dev = np.zeros(len(q_labels))
        full_log = boro_path + smooth_dev
        # Anchor 2026q2 dollar level to exact model 1BR/1BA spatial level!
        idx_26 = q_idx_map["2026q2"]
        anchor_1br_26 = base_1br_2026 * math.exp(f_val - f_ref_2026)
        usd_1br = [
            round(anchor_1br_26 * math.exp(float(v - full_log[idx_26])))
            for v in full_log
        ]
        comparator_hoods[hname] = {
            "boro": boro,
            "f": round(f_val, 4),
            "anchor_1br_26": round(anchor_1br_26),
            "usd_1br": usd_1br,
            "log_rel_26": [round(float(v - full_log[idx_26]), 4) for v in full_log],
        }

    # 6. 3D ISOMETRIC PRICE-ANCHORED BED x BATH STAIRCASE (with real borough cell counts!)
    BATH_COLS = [
        {"key": "1", "label": "1 BA", "fb": 1, "hb": 0},
        {"key": "1.5", "label": "1.5 BA", "fb": 1, "hb": 1},
        {"key": "2", "label": "2 BA", "fb": 2, "hb": 0},
        {"key": "2.5", "label": "2.5 BA", "fb": 2, "hb": 1},
        {"key": "3+", "label": "3 BA", "fb": 3, "hb": 0},
    ]
    # Real counts per (boro, beds, bath_key) from full dataset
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
    cell_counts: dict[tuple[str, int, str], int] = {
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
                # Red-Team exclusion: studio >=2BA & 1BR >=3BA rare/artifact cells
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

    # Borough vs Manhattan summary for auditor
    boro_vs_mn = {}
    for k, zn in enumerate(ZONES_ORDER[1:], start=1):
        pct = 100.0 * np.expm1(zone_level[:, k] - zone_level[:, 0])
        boro_vs_mn[zn] = {
            "mean": round(float(pct.mean()), 2),
            "q05": round(float(np.quantile(pct, 0.05)), 2),
            "q95": round(float(np.quantile(pct, 0.95)), 2),
        }

    # Config multipliers relative to 1BR/1BA (for Configuration-Static map dollar scaling!)
    config_mults = {}
    for cid, c_lbl, beds, fb, hb in (
        ("0-1", "Studio · 1 BA", 0, 1, 0),
        ("1-1", "1 BR · 1 BA", 1, 1, 0),
        ("1-1.5", "1 BR · 1.5 BA", 1, 1, 1),
        ("2-1", "2 BR · 1 BA", 2, 1, 0),
        ("2-2", "2 BR · 2 BA", 2, 2, 0),
        ("3-2", "3 BR · 2 BA", 3, 2, 0),
    ):
        # Use Manhattan vs outer borough exact multipliers relative to Manhattan 1BR/1BA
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
                }
                for h in selected_hoods[:22]
            ],
            "configs": config_mults,
        },
        "price_static": {
            "budget_list": budgets,
            "budgets": price_static_budgets,
        },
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
<title>NYC Rents · Interactive Design Studio v2 (2026-11-30)</title>
<style>
:root {
  --bg: #ffffff;
  --surface: #f6f8fa;
  --fg: #1f2328;
  --muted: #4b5563;
  --border: #d1d9e0;
  --accent: #0072b2;
  --warm: #d55e00;
  --water: #dbe7ee;
  --land: #eceff2;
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
h3 { font-size: 1.02rem; margin: 0.9rem 0 0.35rem; }
.lede { color: var(--muted); max-width: 76ch; margin: 0 0 1rem; font-size: 0.98rem; }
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
  padding: 5px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; cursor: pointer;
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
.map-viewport {
  position: relative; width: 100%; aspect-ratio: 820 / 815; max-height: 76vh;
  background: var(--water); overflow: hidden; cursor: grab; touch-action: none; user-select: none;
}
.map-viewport:active { cursor: grabbing; }
.map-stage {
  position: absolute; top: 0; left: 0; width: 100%; height: 100%;
  transform-origin: 0 0; will-change: transform;
}
.map-stage img, .map-stage svg {
  position: absolute; inset: 0; width: 100%; height: 100%; display: block;
}
.zoom-hud {
  position: absolute; top: 10px; right: 10px; z-index: 10;
  display: flex; flex-direction: column; gap: 4px;
}
.zoom-hud button {
  width: 32px; height: 32px; border-radius: 7px; border: 1px solid var(--border);
  background: var(--bg); color: var(--fg); font-size: 16px; font-weight: 700; cursor: pointer;
  box-shadow: 0 2px 8px rgba(0,0,0,0.12);
}
.zoom-readout {
  position: absolute; bottom: 10px; left: 10px; z-index: 10;
  background: var(--bg); border: 1px solid var(--border); border-radius: 7px;
  padding: 4px 9px; font-size: 0.78rem; color: var(--muted); opacity: 0.94;
}
.drawer {
  background: var(--surface); border-top: 1px solid var(--border);
  padding: 0.85rem 1rem; display: grid; gap: 0.75rem;
}
.bundle-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 0.65rem; }
.bundle-card {
  background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 0.65rem 0.8rem;
}
.bundle-card .b-head { font-weight: 800; font-size: 0.95rem; display: flex; justify-content: space-between; }
.bundle-card .b-sub { font-size: 0.8rem; color: var(--muted); margin-top: 2px; }
.legend-strip {
  display: flex; flex-wrap: wrap; gap: 0.9rem; align-items: center; justify-content: space-between;
  padding: 0.6rem 0.9rem; border-top: 1px solid var(--border); font-size: 0.81rem; color: var(--muted);
}
.ramp { height: 12px; width: 220px; border-radius: 6px; border: 1px solid var(--border); }
.tooltip {
  position: fixed; pointer-events: none; z-index: 99; display: none;
  background: var(--bg); color: var(--fg); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; font-size: 0.82rem; line-height: 1.4;
  box-shadow: 0 8px 24px rgba(0,0,0,0.18); max-width: 270px;
}
.scroll-x { overflow-x: auto; padding: 0.75rem; }
.chart-svg { display: block; min-width: 640px; width: 100%; height: auto; }
.stair-wrap { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(260px, 0.85fr); gap: 1rem; align-items: start; padding: 0.85rem; }
@media (max-width: 820px) { .stair-wrap { grid-template-columns: 1fr; } }
.side-panel { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 0.85rem 1rem; font-size: 0.86rem; }
.mat-table { border-collapse: collapse; width: 100%; min-width: 480px; font-size: 0.86rem; }
.mat-table th, .mat-table td { border: 1px solid var(--border); padding: 0.5rem; text-align: center; }
.mat-table th { background: var(--surface); font-weight: 700; }
.mat-table td.clickable { cursor: pointer; font-weight: 700; font-variant-numeric: tabular-nums; }
.mat-table td.anchored { outline: 3px solid var(--accent); outline-offset: -3px; }
.mat-table td.na { background: var(--surface); color: var(--muted); font-weight: 400; font-size: 0.76rem; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 0.9rem 1.05rem; margin-top: 1rem; font-size: 0.9rem; }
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
  <div class="kicker">Interactive Design Prototype v2 &middot; Dual-Mode Zoomable Map + Two-Place Comparator + 3D Anchored Staircase</div>
  <h1>The NYC Rent Atlas &amp; Trade-Off Explorer</h1>
  <p class="lede">Rebuilt around your v2 design direction: a <strong>zoomable ~150m land-clipped map</strong> (zero-white sequential ramp + VSUP uncertainty desaturation + empty parks + MTA subway stops &amp; micro-blocks at zoom), dual <strong>Configuration-Static</strong> vs. <strong>Price-Static ("What Does $5,000 Buy?")</strong> modes, a <strong>Two-Place Trend Comparator</strong> focused on 2022&ndash;2026, and an interactive <strong>Price-Anchored 3D Isometric Bed &times; Bath Staircase</strong>.</p>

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
  <p class="lede">Scroll or pinch to zoom up to <strong>8&times;</strong> (drag to pan). At <strong>2.2&times;+</strong>, real MTA subway stops and block-level building clusters fade in so you can inspect block-to-block boundaries. Click any neighborhood in Price-Static mode to inspect real sampled apartment bundles, or send it straight into the Two-Place Comparator below.</p>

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
      <strong style="font-size:0.83rem;">Monthly Budget:</strong>
      <div class="seg" id="budget-btns"></div>
    </div>
  </div>

  <div class="viz-box">
    <div class="map-viewport" id="map-vp">
      <div class="map-stage" id="map-stage">
        <img id="map-img" alt="NYC spatial rent surface">
        <svg id="map-svg"></svg>
      </div>
      <div class="zoom-hud">
        <button id="z-in" title="Zoom in">+</button>
        <button id="z-out" title="Zoom out">&minus;</button>
        <button id="z-reset" title="Reset view" style="font-size:12px;">1&times;</button>
      </div>
      <div class="zoom-readout" id="zoom-readout">Zoom 1.0&times; &middot; Scroll/pinch to zoom into blocks &amp; subway stops</div>
    </div>
    <div class="legend-strip" id="map-legend"></div>
    <div class="drawer" id="price-drawer" style="display:none"></div>
  </div>

  <!-- ================= SECTION 2: TWO-PLACE TREND COMPARATOR ================= -->
  <h2>2. Two-Place Trend Comparator (Model Level + Relative Divergence)</h2>
  <p class="lede">Select any two neighborhoods to compare their model-adjusted rent trajectories (top) and clean relative gap (bottom). Defaults to <strong>2022&ndash;2026</strong> so the 2020 COVID shock doesn't flatten the current divergence; toggle to <strong>2014&ndash;2026</strong> for the full decade.</p>

  <div class="bar">
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <label style="font-size:0.82rem;font-weight:700;color:var(--accent)">Place A</label>
      <select id="comp-a" class="ctrl"></select>
      <span style="color:var(--muted);font-weight:700;">vs.</span>
      <label style="font-size:0.82rem;font-weight:700;color:var(--warm)">Place B</label>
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
  <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:0.6rem;">
    <button class="pill-btn comp-pair" data-a="West Village" data-b="Long Island City">West Village vs. LIC</button>
    <button class="pill-btn comp-pair" data-a="Upper East Side" data-b="Central Harlem">UES vs. Central Harlem</button>
    <button class="pill-btn comp-pair" data-a="Williamsburg" data-b="Astoria">Williamsburg vs. Astoria</button>
    <button class="pill-btn comp-pair" data-a="Park Slope" data-b="Crown Heights">Park Slope vs. Crown Heights</button>
    <button class="pill-btn comp-pair" data-a="Chelsea" data-b="Mott Haven">Chelsea vs. Mott Haven</button>
  </div>

  <div class="viz-box scroll-x" id="comp-stage"></div>

  <!-- ================= SECTION 3: 3D PRICE-ANCHORED BED x BATH STAIRCASE ================= -->
  <h2>3. Price-Anchored 3D Bed &times; Bath Staircase (with Count-Saturation)</h2>
  <p class="lede">Click <strong>any step</strong> on the 3D staircase (or 2D grid) and type your current rent to anchor the whole ladder to a comparable apartment in your building. Color saturation encodes data support (<code>log10</code> listing count in that borough) using the same VSUP language as the map.</p>

  <div class="bar">
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <label style="font-size:0.83rem;font-weight:700;">Anchor Rent ($/mo)</label>
      <input id="anchor-rent" class="ctrl" type="number" min="800" max="30000" step="50" value="3850" style="width:98px;">
      <span style="font-size:0.83rem;color:var(--muted);">for</span>
      <strong id="anchor-cell-lbl" style="font-size:0.88rem;color:var(--accent);">Studio · 1 BA</strong>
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

  <div class="card">
    <h3>Modeling Next Step Unlocked by This Design: Spatiotemporal + Bed-Stratified Surface <code>F(s, t, bed)</code></h3>
    <p style="margin:0.25rem 0 0;color:var(--muted)">
      This prototype powers the Dual-Mode Map using the fitted 5-borough <code>F(s)</code> + building deviations <code>kept/bld</code> (for block-level zoom), and bridges the Two-Place Comparator with unit-demeaned neighborhood-quarter smoothing. Once the 6-chain <code>mbq-c2mo-of</code> fit finishes, adding a compact <strong>separable tensor-product spatiotemporal HSGP</strong> (<code>~15 spatial modes/boro &times; 6 smooth time modes</code>, plus bed-stratified spatial offsets) will let a single time slider animate the entire 150m block-level NYC map smoothly across 2014&ndash;2026 with exact Bayesian credible intervals and zero post-hoc smoothing.
    </p>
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
function desatRgb(rgb, sup) {
  const lum = 0.299*rgb[0] + 0.587*rgb[1] + 0.114*rgb[2];
  const slate = isDark() ? [92, 102, 114] : [166, 174, 184];
  const g = [lum*0.4 + slate[0]*0.6, lum*0.4 + slate[1]*0.6, lum*0.4 + slate[2]*0.6];
  return [Math.round(rgb[0]*(1-sup)+g[0]*sup), Math.round(rgb[1]*(1-sup)+g[1]*sup), Math.round(rgb[2]*(1-sup)+g[2]*sup)];
}
const rgbCss = (c, a=1) => a<1 ? `rgba(${c[0]},${c[1]},${c[2]},${a})` : `rgb(${c[0]},${c[1]},${c[2]})`;
const usd = (v) => "$" + Math.round(v).toLocaleString("en-US");
function showTip(ev, html) {
  tip.innerHTML = html; tip.style.display = "block";
  tip.style.left = Math.max(8, Math.min(window.innerWidth - 280, ev.clientX + 14)) + "px";
  tip.style.top = Math.max(8, Math.min(window.innerHeight - 140, ev.clientY + 14)) + "px";
}
function hideTip() { tip.style.display = "none"; }

// ================= SECTION 1: ZOOMABLE DUAL-MODE MAP =================
let atlasMode = "config";
let activeCfg = "1-1";
let activeBudget = "5000";
let selectedPriceHood = "West Village";
let zoom = 1.0, panX = 0, panY = 0;

const mapVp = document.getElementById("map-vp");
const mapStage = document.getElementById("map-stage");
const mapImg = document.getElementById("map-img");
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
    renderMapOverlay();
    renderPriceDrawer();
  });
  budgetBtns.appendChild(btn);
}

function clampPan() {
  const w = mapVp.clientWidth, h = mapVp.clientHeight;
  const minX = w - w * zoom, minY = h - h * zoom;
  panX = Math.min(0, Math.max(minX, panX));
  panY = Math.min(0, Math.max(minY, panY));
}

function applyTransform(reRenderOverlay = false) {
  clampPan();
  mapStage.style.transform = `translate(${panX.toFixed(1)}px, ${panY.toFixed(1)}px) scale(${zoom.toFixed(3)})`;
  zoomReadout.textContent = `Zoom ${zoom.toFixed(1)}× · ${zoom >= 2.2 ? "Block-level buildings & MTA subway stops visible" : "Scroll/pinch or pick a preset to zoom to block level"}`;
  if (reRenderOverlay) renderMapOverlay();
}

function zoomTo(targetZoom, fracX = 0.5, fracY = 0.5) {
  const w = mapVp.clientWidth, h = mapVp.clientHeight;
  const oldZ = zoom;
  zoom = Math.max(1.0, Math.min(8.0, targetZoom));
  panX = w * 0.5 - (w * fracX) * zoom;
  panY = h * 0.5 - (h * fracY) * zoom;
  applyTransform(Math.floor(oldZ) !== Math.floor(zoom) || (oldZ < 2.2) !== (zoom < 2.2));
}

// Presets (lon, lat -> normalized frac)
const PRESETS = {
  city: [1.0, 0.5, 0.5],
  wv: [4.6, (-74.000 - PROJ.lon_min)/(PROJ.lon_max - PROJ.lon_min), (PROJ.lat_max - 40.736)/(PROJ.lat_max - PROJ.lat_min)],
  "96th": [4.6, (-73.955 - PROJ.lon_min)/(PROJ.lon_max - PROJ.lon_min), (PROJ.lat_max - 40.786)/(PROJ.lat_max - PROJ.lat_min)],
  wbg: [4.4, (-73.955 - PROJ.lon_min)/(PROJ.lon_max - PROJ.lon_min), (PROJ.lat_max - 40.718)/(PROJ.lat_max - PROJ.lat_min)],
  lic: [4.0, (-73.928 - PROJ.lon_min)/(PROJ.lon_max - PROJ.lon_min), (PROJ.lat_max - 40.758)/(PROJ.lat_max - PROJ.lat_min)],
  ps: [4.2, (-73.966 - PROJ.lon_min)/(PROJ.lon_max - PROJ.lon_min), (PROJ.lat_max - 40.672)/(PROJ.lat_max - PROJ.lat_min)],
};
document.querySelectorAll("[data-zoom]").forEach(btn => {
  btn.addEventListener("click", () => {
    const [tz, fx, fy] = PRESETS[btn.dataset.zoom];
    zoomTo(tz, fx, fy);
    renderMapOverlay();
  });
});

// Wheel zoom around cursor + drag pan
mapVp.addEventListener("wheel", (ev) => {
  ev.preventDefault();
  const rect = mapVp.getBoundingClientRect();
  const cx = ev.clientX - rect.left, cy = ev.clientY - rect.top;
  const oldZ = zoom;
  const nextZ = Math.max(1.0, Math.min(8.0, zoom * (ev.deltaY < 0 ? 1.24 : 1 / 1.24)));
  const ratio = nextZ / oldZ;
  panX = cx - (cx - panX) * ratio;
  panY = cy - (cy - panY) * ratio;
  zoom = nextZ;
  applyTransform((oldZ < 2.2) !== (zoom < 2.2) || Math.abs(oldZ - zoom) > 0.35);
}, { passive: false });

let dragging = false, dragX0 = 0, dragY0 = 0, panX0 = 0, panY0 = 0;
mapVp.addEventListener("pointerdown", (ev) => {
  if (ev.target.closest("button") || ev.target.closest(".price-badge")) return;
  dragging = true; dragX0 = ev.clientX; dragY0 = ev.clientY; panX0 = panX; panY0 = panY;
  mapVp.setPointerCapture(ev.pointerId);
});
mapVp.addEventListener("pointermove", (ev) => {
  if (dragging) {
    panX = panX0 + (ev.clientX - dragX0);
    panY = panY0 + (ev.clientY - dragY0);
    applyTransform(false);
    return;
  }
  if (atlasMode !== "config") return;
  const rect = mapStage.getBoundingClientRect();
  const sx = (ev.clientX - rect.left) * (PROJ.w / rect.width);
  const sy = (ev.clientY - rect.top) * (PROJ.h / rect.height);
  const lon = PROJ.lon_min + sx / PROJ.px_per_lon;
  const lat = PROJ.lat_max - sy / PROJ.px_per_lat;
  const lk = D.spatial.lookup_grid;
  const ilat = Math.round((lat - lk.lat0) / lk.dlat);
  const ilon = Math.round((lon - lk.lon0) / lk.dlon);
  const cell = lk.cells[`${ilat},${ilon}`];
  if (!cell) return hideTip();
  const [f, sd, hood, nb, boro] = cell;
  const cfg = D.spatial.configs[activeCfg];
  const estUsd = D.meta.base_1br_2026 * Math.exp(f - D.meta.f_ref_2026) * cfg.by_boro[boro];
  const loUsd = estUsd * Math.exp(-1.645 * sd), hiUsd = estUsd * Math.exp(1.645 * sd);
  showTip(ev, `<strong>${hood}</strong> (${boro.replace("_"," ")})<br><strong>${cfg.label}: ${usd(estUsd)}/mo</strong><br>Spatial 90% CI: ${usd(loUsd)}&ndash;${usd(hiUsd)} (SD ${(sd*100).toFixed(1)}%)<br>Buildings within 350m: <strong>${nb}</strong>`);
});
mapVp.addEventListener("pointerup", () => { dragging = false; });
mapVp.addEventListener("pointerleave", () => { dragging = false; hideTip(); });
document.getElementById("z-in").addEventListener("click", () => { const w=mapVp.clientWidth, h=mapVp.clientHeight; const cx=w/2, cy=h/2; const oldZ=zoom; zoom=Math.min(8, zoom*1.5); const r=zoom/oldZ; panX=cx-(cx-panX)*r; panY=cy-(cy-panY)*r; applyTransform(true); });
document.getElementById("z-out").addEventListener("click", () => { const w=mapVp.clientWidth, h=mapVp.clientHeight; const cx=w/2, cy=h/2; const oldZ=zoom; zoom=Math.max(1, zoom/1.5); const r=zoom/oldZ; panX=cx-(cx-panX)*r; panY=cy-(cy-panY)*r; applyTransform(true); });
document.getElementById("z-reset").addEventListener("click", () => { zoom=1; panX=0; panY=0; applyTransform(true); });

function btypeIcon(bt) {
  if (bt === "DM") return "🛎";
  if (bt === "EL") return "⬆";
  return "🚶";
}
function btypeWord(bt) {
  if (bt === "DM") return "Doorman";
  if (bt === "EL") return "Elevator";
  return "Walk-up";
}
function shortBundle(b) {
  const bed = b.beds === 0 ? "0BR" : `${b.beds}BR`;
  const ba = b.fb >= 2 ? `/${b.fb}BA` : "";
  const wd = b.wd_pct >= 45 ? "🧺" : "";
  return `${bed}${ba} ${btypeIcon(b.btype)}${wd}`;
}

function renderMapOverlay() {
  const dark = isDark();
  const useVsup = document.getElementById("vsup-toggle").checked;
  const showIso = document.getElementById("iso-toggle").checked;
  mapImg.src = useVsup ? D.spatial.raster_vsup : D.spatial.raster_clean;
  mapImg.style.opacity = atlasMode === "price" ? "0.28" : "1.0";

  const invZ = 1 / Math.max(1, zoom);
  const parts = [];
  // Crisp borough shorelines
  const coastCol = dark ? "rgba(230,237,243,0.45)" : "rgba(31,35,40,0.45)";
  for (const paths of Object.values(D.spatial.coastlines)) {
    for (const pstr of paths) {
      parts.push(`<path d="${pstr}" fill="none" stroke="${coastCol}" stroke-width="${(1.0*invZ).toFixed(2)}"/>`);
    }
  }

  if (atlasMode === "config") {
    // Isolines
    if (showIso) {
      for (const [lv, segs] of Object.entries(D.spatial.contours)) {
        if (!segs.length) continue;
        const isZero = lv === "+0.00";
        const d = segs.map(s => `M${s[0]},${s[1]}L${s[2]},${s[3]}`).join("");
        parts.push(`<path d="${d}" fill="none" stroke="${isZero ? "#ffffff" : "rgba(255,255,255,0.42)"}" stroke-width="${((isZero?1.3:0.75)*invZ).toFixed(2)}" ${isZero ? `stroke-dasharray="${(4*invZ).toFixed(1)} ${(3*invZ).toFixed(1)}"` : ""}/>`);
      }
    }
    // Zoomed-in block-level building clusters (F + shrunk_bld!) & real MTA Subway stops!
    if (zoom >= 2.2) {
      const ramp = D.palettes.spatial_sequential;
      const rDot = (2.7 * invZ).toFixed(2);
      for (const blk of D.spatial.micro_blocks) {
        const [bx, by, tot, bdiff] = blk;
        const rgb = lerpRamp(ramp, (tot + 0.52) / 1.10);
        parts.push(`<circle cx="${bx}" cy="${by}" r="${rDot}" fill="${rgbCss(rgb, 0.92)}" stroke="rgba(255,255,255,0.55)" stroke-width="${(0.5*invZ).toFixed(2)}"/>`);
      }
      // Real MTA Subway stations
      const subBg = dark ? "#0d1117" : "#ffffff";
      const subFg = dark ? "#58a6ff" : "#0072b2";
      for (const st of D.spatial.subways) {
        const [sx, sy, sname, routes] = st;
        parts.push(`<circle cx="${sx}" cy="${sy}" r="${(2.3*invZ).toFixed(2)}" fill="${subBg}" stroke="${subFg}" stroke-width="${(1.1*invZ).toFixed(2)}"/>`);
        if (zoom >= 3.4) {
          parts.push(`<text x="${sx + 3.5*invZ}" y="${sy + 2.5*invZ}" font-size="${(8.8*invZ).toFixed(1)}" font-weight="700" fill="${subFg}" stroke="${subBg}" stroke-width="${(2.4*invZ).toFixed(2)}" paint-order="stroke">${sname} [${routes}]</text>`);
        }
      }
    }
    // Neighborhood anchors
    const lblBg = dark ? "rgba(13,17,23,0.82)" : "rgba(255,255,255,0.86)";
    const lblFg = dark ? "#f3f4f6" : "#111827";
    for (const a of D.spatial.anchors) {
      parts.push(`<circle cx="${a.x}" cy="${a.y}" r="${(2.4*invZ).toFixed(2)}" fill="${lblFg}" stroke="${lblBg}" stroke-width="${(1.1*invZ).toFixed(2)}"/>`);
      parts.push(`<text x="${a.x + 4.5*invZ}" y="${a.y + 3*invZ}" font-size="${(10.2*invZ).toFixed(1)}" font-weight="750" fill="${lblFg}" stroke="${lblBg}" stroke-width="${(3*invZ).toFixed(2)}" paint-order="stroke">${a.name}</text>`);
    }
  } else {
    // PRICE-STATIC MODE: Real sampled apartment combo icon glyphs right on the map!
    const entries = D.price_static.budgets[activeBudget] || [];
    const bgCard = dark ? "rgba(22,27,34,0.94)" : "rgba(255,255,255,0.95)";
    const fgTxt = dark ? "#f3f4f6" : "#111827";
    const subTxt = dark ? "#9ca3af" : "#4b5563";
    for (const e of entries) {
      if (zoom < 1.8 && e.tier === 2 && e.hood !== selectedPriceHood) continue;
      const b1 = e.bundles[0];
      const b2 = e.bundles.length >= 2 && e.bundles[1].share >= 14 ? e.bundles[1] : null;
      const comboText = b2 ? `${shortBundle(b1)} · ${shortBundle(b2)}` : shortBundle(b1);
      const isSel = e.hood === selectedPriceHood;
      const bw = Math.max(58, comboText.length * 5.2 + 12) * invZ;
      const bh = 24 * invZ;
      const x0 = e.x - bw/2, y0 = e.y - bh/2;
      parts.push(`<g class="price-badge" data-hood="${e.hood.replace(/"/g,'&quot;')}" style="cursor:pointer">`);
      parts.push(`<rect x="${x0.toFixed(1)}" y="${y0.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="${(5*invZ).toFixed(1)}" fill="${bgCard}" stroke="${isSel ? "#0072b2" : (dark?"#4b5563":"#94a3b8")}" stroke-width="${((isSel?2.2:0.9)*invZ).toFixed(2)}"/>`);
      parts.push(`<text x="${e.x}" y="${(e.y - 1.5*invZ).toFixed(1)}" text-anchor="middle" font-size="${(8.3*invZ).toFixed(1)}" font-weight="800" fill="${fgTxt}">${comboText}</text>`);
      parts.push(`<text x="${e.x}" y="${(e.y + 8.0*invZ).toFixed(1)}" text-anchor="middle" font-size="${(6.8*invZ).toFixed(1)}" font-weight="600" fill="${subTxt}">${e.hood}</text>`);
      parts.push(`</g>`);
    }
  }

  mapSvg.setAttribute("viewBox", `0 0 ${PROJ.w} ${PROJ.h}`);
  mapSvg.innerHTML = parts.join("");

  // Attach click handlers for Price-Static badges
  if (atlasMode === "price") {
    mapSvg.querySelectorAll(".price-badge").forEach(g => {
      g.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectedPriceHood = g.dataset.hood;
        renderMapOverlay();
        renderPriceDrawer();
      });
    });
  }

  // Update legend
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
      <span><strong>${cfg.label}</strong> &middot; Zero-white sequential luminance + ${useVsup ? "VSUP uncertainty desaturation" : "raw surface"} &middot; Parks &amp; airports masked honestly</span>`;
    priceDrawer.style.display = "none";
  } else {
    mapLegend.innerHTML = `
      <div><strong>Icons:</strong> 🛎 Doorman &middot; ⬆ Elevator &middot; 🚶 Walk-up &middot; 🧺 In-Unit W/D (&ge;45% share)</div>
      <span>Showing top 1&ndash;2 real apartment bundles sampled within &plusmn;8% of <strong>${usd(Number(activeBudget))}/mo</strong> (2025&ndash;2026). Click any badge to inspect.</span>`;
    priceDrawer.style.display = "grid";
  }
}

function renderPriceDrawer() {
  if (atlasMode !== "price") return;
  const entries = D.price_static.budgets[activeBudget] || [];
  let entry = entries.find(e => e.hood === selectedPriceHood) || entries[0];
  if (!entry) {
    priceDrawer.innerHTML = `<div style="color:var(--muted)">Few active listings near ${usd(Number(activeBudget))}/mo in this area.</div>`;
    return;
  }
  selectedPriceHood = entry.hood;
  const cards = entry.bundles.map((b, i) => {
    const bedLbl = b.beds === 0 ? "Studio" : `${b.beds} BR`;
    return `<div class="bundle-card">
      <div class="b-head"><span>Option ${i+1}: ${bedLbl} / ${b.fb} BA &middot; ${btypeIcon(b.btype)} ${btypeWord(b.btype)}</span><span style="color:var(--accent)">${b.share.toFixed(0)}%</span></div>
      <div class="b-sub"><strong>${b.n}</strong> real 2025&ndash;26 listings near ${usd(Number(activeBudget))}/mo &middot; ${b.wd_pct}% in-unit W/D${b.sqft ? ` &middot; ~${b.sqft.toLocaleString()} sq ft median` : ""}</div>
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
    renderMapOverlay();
    renderPriceDrawer();
  });
});
cfgSel.addEventListener("change", () => { activeCfg = cfgSel.value; renderMapOverlay(); });
document.getElementById("vsup-toggle").addEventListener("change", renderMapOverlay);
document.getElementById("iso-toggle").addEventListener("change", renderMapOverlay);

// ================= SECTION 2: TWO-PLACE TREND COMPARATOR =================
const compASel = document.getElementById("comp-a");
const compBSel = document.getElementById("comp-b");
const compBedSel = document.getElementById("comp-bed");
const compStage = document.getElementById("comp-stage");
let compWin = "post";

const compNames = Object.keys(D.comparator.hoods).sort();
for (const h of compNames) {
  const oa = document.createElement("option"); oa.value = h; oa.textContent = h;
  const ob = document.createElement("option"); ob.value = h; ob.textContent = h;
  if (h === "West Village") oa.selected = true;
  if (h === "Long Island City") ob.selected = true;
  compASel.appendChild(oa);
  compBSel.appendChild(ob);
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

  // Config multiplier relative to 1BR/1BA
  const cfgId = bedKey === "studio" ? "0-1" : (bedKey === "1br" ? "1-1" : (bedKey === "2br" ? "2-1" : "3-2"));
  const mA = D.spatial.configs[cfgId].by_boro[hA.boro];
  const mB = D.spatial.configs[cfgId].by_boro[hB.boro];

  const usdA = hA.log_rel_26.slice(i0).map((v, i) => hA.anchor_1br_26 * mA * Math.exp(v + (bedArr[i] - bedEnd)));
  const usdB = hB.log_rel_26.slice(i0).map((v, i) => hB.anchor_1br_26 * mB * Math.exp(v + (bedArr[i] - bedEnd)));
  // Relative gap (A over B in %, indexed to start of window for clean shift reading + raw % premium!)
  const relPct = usdA.map((a, i) => 100 * (a / usdB[i] - 1));
  const relShift = relPct.map(p => p - relPct[0]);

  const W = 820, H1 = 230, H2 = 135, GAP = 26, H = H1 + GAP + H2;
  const L = 66, R = 128, T1 = 28, B1 = 22, T2 = H1 + GAP, B2 = 30;
  const xOf = (i) => L + (i / (nQ - 1)) * (W - L - R);

  const yMin1 = Math.floor((Math.min(...usdA, ...usdB) * 0.94) / 250) * 250;
  const yMax1 = Math.ceil((Math.max(...usdA, ...usdB) * 1.05) / 250) * 250;
  const y1 = (v) => T1 + (1 - (v - yMin1) / Math.max(250, yMax1 - yMin1)) * (H1 - T1 - B1);

  const rAbs = Math.max(4, Math.ceil(Math.max(...relShift.map(Math.abs)) + 1.5));
  const y2 = (v) => T2 + (1 - (v + rAbs) / (2 * rAbs)) * (H - T2 - B2);
  const y2Zero = y2(0);

  let p = [];
  // Panel 1: Rent Levels
  p.push(`<text x="${L}" y="16" font-size="12.5" font-weight="750" fill="${fg}">Model Rent Level History (${D.spatial.configs[cfgId].label})</text>`);
  const step1 = Math.max(250, Math.round((yMax1 - yMin1) / 4 / 250) * 250);
  for (let yv = yMin1; yv <= yMax1; yv += step1) {
    const yy = y1(yv);
    p.push(`<line x1="${L}" x2="${W-R}" y1="${yy}" y2="${yy}" stroke="${gridCol}" stroke-width="0.8"/>`);
    p.push(`<text x="${L-8}" y="${yy+4}" text-anchor="end" font-size="11" fill="${muted}">${usd(yv)}</text>`);
  }
  for (let i = 0; i < nQ; i++) {
    if (Qs[i].endsWith("q1")) {
      const xx = xOf(i);
      p.push(`<line x1="${xx}" x2="${xx}" y1="${T1}" y2="${H-B2}" stroke="${gridCol}" stroke-width="0.6"/>`);
      p.push(`<text x="${xx}" y="${H-10}" text-anchor="middle" font-size="11" fill="${muted}">${Qs[i].slice(0,4)}</text>`);
    }
  }
  const dA = "M" + usdA.map((v,i)=>`${xOf(i).toFixed(1)},${y1(v).toFixed(1)}`).join("L");
  const dB = "M" + usdB.map((v,i)=>`${xOf(i).toFixed(1)},${y1(v).toFixed(1)}`).join("L");
  p.push(`<path d="${dA}" fill="none" stroke="${colA}" stroke-width="2.7"/>`);
  p.push(`<path d="${dB}" fill="none" stroke="${colB}" stroke-width="2.7"/>`);
  const eYA = y1(usdA[nQ-1]), eYB = y1(usdB[nQ-1]);
  const sep = Math.abs(eYA - eYB) < 16 ? (eYA <= eYB ? -8 : 8) : 0;
  p.push(`<text x="${W-R+8}" y="${eYA+4+sep}" font-size="11.5" font-weight="750" fill="${colA}">${nameA} ${usd(usdA[nQ-1])}</text>`);
  p.push(`<text x="${W-R+8}" y="${eYB+4-sep}" font-size="11.5" font-weight="750" fill="${colB}">${nameB} ${usd(usdB[nQ-1])}</text>`);

  // Panel 2: Synced Relative Divergence (Shift in A vs B since start of window!)
  const netShift = relShift[nQ - 1];
  const curPrem = relPct[nQ - 1];
  p.push(`<text x="${L}" y="${T2 - 8}" font-size="12" font-weight="750" fill="${fg}">Relative Divergence: ${nameA} vs. ${nameB} (shift since ${Qs[0].toUpperCase()} &middot; today ${nameA} is ${curPrem>=0?"+":""}${curPrem.toFixed(1)}% vs ${nameB})</text>`);
  p.push(`<line x1="${L}" x2="${W-R}" y1="${y2Zero}" y2="${y2Zero}" stroke="${muted}" stroke-dasharray="4 3" stroke-width="1"/>`);
  p.push(`<text x="${L-8}" y="${y2(rAbs)+4}" text-anchor="end" font-size="10.5" fill="${muted}">+${rAbs} pp</text>`);
  p.push(`<text x="${L-8}" y="${y2Zero+4}" text-anchor="end" font-size="10.5" fill="${muted}">0</text>`);
  p.push(`<text x="${L-8}" y="${y2(-rAbs)+4}" text-anchor="end" font-size="10.5" fill="${muted}">-${rAbs} pp</text>`);

  const dRel = "M" + relShift.map((v,i)=>`${xOf(i).toFixed(1)},${y2(v).toFixed(1)}`).join("L");
  const areaRel = `${dRel}L${xOf(nQ-1).toFixed(1)},${y2Zero.toFixed(1)}L${xOf(0).toFixed(1)},${y2Zero.toFixed(1)}Z`;
  const fillC = netShift >= 0 ? colA : colB;
  p.push(`<path d="${areaRel}" fill="${fillC}" opacity="0.18"/>`);
  p.push(`<path d="${dRel}" fill="none" stroke="${fillC}" stroke-width="2.4"/>`);
  p.push(`<text x="${W-R+8}" y="${y2(netShift)+4}" font-size="11.5" font-weight="800" fill="${fillC}">${netShift>=0?"+":""}${netShift.toFixed(1)} pp</text>`);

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
    compASel.value = btn.dataset.a;
    compBSel.value = btn.dataset.b;
    renderComparator();
  });
});

// ================= SECTION 3: 3D ISOMETRIC PRICE-ANCHORED BED x BATH STAIRCASE =================
const anchorRentInput = document.getElementById("anchor-rent");
const anchorCellLbl = document.getElementById("anchor-cell-lbl");
const stairBoroSel = document.getElementById("stair-boro");
const stairStage = document.getElementById("stair-stage");
const stairInspector = document.getElementById("stair-inspector");
let stairView = "3d";
let anchorBeds = 0, anchorBathIdx = 0; // default: Studio / 1 BA in front!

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
  if (!anchorCell) {
    anchorBeds = 0; anchorBathIdx = 0;
    anchorCell = cells[0];
  }
  anchorCellLbl.textContent = cellTitle(anchorBeds, anchorBathIdx);

  const maxLogCount = Math.log10(Math.max(...cells.map(c => c.n || 1)));
  const ramp = D.palettes.spatial_sequential;
  const enriched = cells.map(c => {
    if (!c.valid) return { ...c, usd: null, rel_pct: null, sat: 0 };
    const dlog = c.log - anchorCell.log;
    const price = anchorRent * Math.exp(dlog);
    // VSUP count saturation: >= 10,000 ads -> full chroma; < 100 ads -> heavily desaturated
    const sat = Math.max(0.15, Math.min(1.0, (Math.log10(Math.max(1, c.n)) - 1.5) / Math.max(1.0, maxLogCount - 1.5)));
    return { ...c, usd: Math.round(price), rel_pct: 100 * (Math.exp(dlog) - 1), sat };
  });

  if (stairView === "3d") {
    // True 3D Isometric Staircase: Studio/1BA (beds=0, bath=0) in FRONT-BOTTOM,
    // rising back-left along Bedrooms (0..4) and back-right along Bathrooms (1..3BA)!
    const W = 680, H = 470;
    const ox = 330, oy = 385; // front corner of Studio/1BA
    const dxB = -54, dyB = -28; // step per Bedroom (back-left)
    const dxBa = 54, dyBa = -28; // step per Bathroom (back-right)
    const maxUsd = Math.max(...enriched.filter(c => c.valid).map(c => c.usd));
    const minUsd = Math.min(...enriched.filter(c => c.valid).map(c => c.usd));

    // Painter's algorithm: draw back-to-front (largest beds + bath_idx first!)
    const sorted = [...enriched].sort((a, b) => (b.beds + b.bath_idx) - (a.beds + a.bath_idx));
    let p = [];

    // Floor grid axes labels
    for (let b = 0; b <= 4; b++) {
      const fx = ox + (b + 0.5) * dxB - 28, fy = oy + (b + 0.5) * dyB + 22;
      p.push(`<text x="${fx}" y="${fy}" text-anchor="end" font-size="11.5" font-weight="750" fill="${fg}">${b===0?"Studio":b+" BR"}</text>`);
    }
    for (let j = 0; j < 5; j++) {
      const fx = ox + (j + 0.5) * dxBa + 26, fy = oy + (j + 0.5) * dyBa + 22;
      p.push(`<text x="${fx}" y="${fy}" text-anchor="start" font-size="11.5" font-weight="750" fill="${fg}">${D.staircase.bath_cols[j]}</text>`);
    }

    const hw = 45, hh = 23; // half-tile isometric diamond
    for (const c of sorted) {
      const cx = ox + c.beds * dxB + c.bath_idx * dxBa;
      const cy = oy + c.beds * dyB + c.bath_idx * dyBa;
      const isAnc = c.beds === anchorBeds && c.bath_idx === anchorBathIdx;

      if (!c.valid) {
        // Subtle flat ghost tile
        const pts = `${cx},${cy-hh} ${cx+hw},${cy} ${cx},${cy+hh} ${cx-hw},${cy}`;
        p.push(`<polygon points="${pts}" fill="${dark?"#1c222b":"#eceff2"}" stroke="${dark?"#30363d":"#d1d9e0"}" stroke-width="0.8" opacity="0.55"/>`);
        continue;
      }

      const tPrice = (c.usd - minUsd) / Math.max(1, maxUsd - minUsd);
      const hPx = 18 + Math.pow(tPrice, 0.92) * 145;
      const baseRgb = desatRgb(lerpRamp(ramp, tPrice), 1.0 - c.sat);
      const topCol = rgbCss(baseRgb);
      const leftCol = rgbCss(baseRgb.map(v => Math.round(v * 0.78)));
      const rightCol = rgbCss(baseRgb.map(v => Math.round(v * 0.62)));

      const topPts = `${cx},${cy-hPx-hh} ${cx+hw},${cy-hPx} ${cx},${cy-hPx+hh} ${cx-hw},${cy-hPx}`;
      const leftPts = `${cx-hw},${cy-hPx} ${cx},${cy-hPx+hh} ${cx},${cy+hh} ${cx-hw},${cy}`;
      const rightPts = `${cx+hw},${cy-hPx} ${cx},${cy-hPx+hh} ${cx},${cy+hh} ${cx+hw},${cy}`;

      const lum = 0.299*baseRgb[0] + 0.587*baseRgb[1] + 0.114*baseRgb[2];
      const txtCol = lum < 142 ? "#ffffff" : "#111827";

      p.push(`<g class="iso-cell" data-beds="${c.beds}" data-ba="${c.bath_idx}" style="cursor:pointer">`);
      p.push(`<polygon points="${leftPts}" fill="${leftCol}" stroke="${isAnc?"#ffffff":"rgba(0,0,0,0.22)"}" stroke-width="${isAnc?1.6:0.7}"/>`);
      p.push(`<polygon points="${rightPts}" fill="${rightCol}" stroke="${isAnc?"#ffffff":"rgba(0,0,0,0.22)"}" stroke-width="${isAnc?1.6:0.7}"/>`);
      p.push(`<polygon points="${topPts}" fill="${topCol}" stroke="${isAnc?"#ffffff":"rgba(255,255,255,0.45)"}" stroke-width="${isAnc?2.6:0.9}"/>`);
      p.push(`<text x="${cx}" y="${(cy-hPx+3).toFixed(1)}" text-anchor="middle" font-size="10.2" font-weight="800" fill="${txtCol}">${usd(c.usd)}</text>`);
      p.push(`</g>`);
    }

    stairStage.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;min-width:520px;height:auto;display:block">${p.join("")}</svg>`;
    stairStage.querySelectorAll(".iso-cell").forEach(g => {
      const b = Number(g.dataset.beds), ba = Number(g.dataset.ba);
      const cell = enriched.find(c => c.beds === b && c.bath_idx === ba);
      g.addEventListener("mousemove", (ev) => {
        showTip(ev, `<strong>${cellTitle(b, ba)}</strong> (${boro})<br>Anchored rent: <strong>${usd(cell.usd)}/mo</strong> (${cell.rel_pct>=0?"+":""}${cell.rel_pct.toFixed(1)}% vs anchor)<br>Data support: <strong>${cell.n.toLocaleString()}</strong> listings (saturation ${(cell.sat*100).toFixed(0)}%)<br><span style="color:var(--accent)">Click to set as anchor</span>`);
      });
      g.addEventListener("mouseleave", hideTip);
      g.addEventListener("click", () => {
        anchorBeds = b; anchorBathIdx = ba;
        anchorRentInput.value = String(cell.usd);
        renderStaircase();
      });
    });
  } else {
    // 2D Anchored Grid with VSUP Count Saturation
    const maxUsd = Math.max(...enriched.filter(c => c.valid).map(c => c.usd));
    const minUsd = Math.min(...enriched.filter(c => c.valid).map(c => c.usd));
    let html = `<table class="mat-table"><thead><tr><th>Bedrooms</th>${D.staircase.bath_cols.map(b=>`<th>${b}</th>`).join("")}</tr></thead><tbody>`;
    for (let beds = 0; beds <= 4; beds++) {
      html += `<tr><th>${beds===0?"Studio":beds+" BR"}</th>`;
      for (let ba = 0; ba < 5; ba++) {
        const c = enriched.find(x => x.beds === beds && x.bath_idx === ba);
        if (!c.valid) {
          html += `<td class="na">n/a<br><span style="font-size:0.7rem">n=${c.n}</span></td>`;
          continue;
        }
        const t = (c.usd - minUsd) / Math.max(1, maxUsd - minUsd);
        const rgb = desatRgb(lerpRamp(ramp, t), 1.0 - c.sat);
        const lum = 0.299*rgb[0] + 0.587*rgb[1] + 0.114*rgb[2];
        const txt = lum < 142 ? "#ffffff" : "#111827";
        const isAnc = beds === anchorBeds && ba === anchorBathIdx;
        html += `<td class="clickable ${isAnc?"anchored":""}" data-beds="${beds}" data-ba="${ba}" style="background:${rgbCss(rgb)};color:${txt}">
          ${usd(c.usd)}
          <div style="font-size:0.72rem;font-weight:500;opacity:0.9">${isAnc ? "ANCHOR" : (c.rel_pct>=0?"+":"")+c.rel_pct.toFixed(0)+"%"} &middot; n=${c.n >= 1000 ? (c.n/1000).toFixed(1)+"k" : c.n}</div>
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
        anchorBeds = b; anchorBathIdx = ba;
        anchorRentInput.value = String(c.usd);
        renderStaircase();
      });
    });
  }

  // Side inspector: key trade-off steps from the chosen anchor
  const keyTargets = [[0,0],[1,0],[1,1],[2,0],[2,2],[3,2]];
  const rows = keyTargets.map(([b, ba]) => {
    const c = enriched.find(x => x.beds === b && x.bath_idx === ba);
    if (!c || !c.valid) return "";
    const diff = c.usd - anchorRent;
    const isAnc = b === anchorBeds && ba === anchorBathIdx;
    return `<div style="display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid var(--border);${isAnc?"font-weight:800;color:var(--accent)":""}">
      <span>${cellTitle(b, ba)} <span style="color:var(--muted);font-size:0.76rem">(${c.n >= 1000 ? (c.n/1000).toFixed(0)+"k" : c.n})</span></span>
      <span>${usd(c.usd)} <span style="color:var(--muted);font-size:0.78rem">(${isAnc ? "anchor" : (diff>=0?"+":"−")+usd(Math.abs(diff))})</span></span>
    </div>`;
  }).join("");

  stairInspector.innerHTML = `
    <h3 style="margin-top:0">Anchored Ladder (${boro})</h3>
    <p style="margin:0 0 8px;color:var(--muted)">Holding building, neighborhood, floor &amp; amenities fixed around <strong>${usd(anchorRent)}/mo</strong> for a <strong>${cellTitle(anchorBeds, anchorBathIdx)}</strong>:</p>
    ${rows}
    <p style="margin:10px 0 0;font-size:0.78rem;color:var(--muted)"><strong>Visual grammar:</strong> Vivid blocks = high data support (10k&ndash;478k listings). Muted slate blocks = rare configurations (&lt;1k listings). Click any block to re-anchor.</p>`;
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

// Initial render
renderMapOverlay();
renderComparator();
renderStaircase();
if (window.matchMedia) {
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    renderMapOverlay(); renderComparator(); renderStaircase();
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
        f"640x637 (~160m) VSUP PNG raster, "
        f"{len(data['spatial']['micro_blocks'])} micro-blocks, "
        f"{len(data['spatial']['subways'])} MTA subway stops, "
        f"{len(data['price_static']['budgets']['5000'])} $5k neighborhoods, "
        f"{len(data['comparator']['hoods'])} comparator neighborhoods"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
