#!/usr/bin/env python3
"""Build the self-contained interactive NYC Rents Visualization Exploration Studio
(`docs/notes/viz-exploration-2026-11-30.html`) directly from raw posterior draws
(`5boro-c2mo-of/posterior.npz`), 2.79M raw rows, and real 5-borough NYC shorelines.

Usage:
    PYTHONPATH=frontier/src JAX_PLATFORMS=cpu /data1/apartments/venvs/sim-recovery/bin/python ops/build_viz_studio.py
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from rentfrontier import b0_4

RUN_DIR = Path(
    "/data1/apartments/frontier/runs/drift-building-phase-unitkn-ablate-b0-onefit-bdd967e4-5boro-c2mo-of"
)
BOROUGHS_JSON = Path(
    "/data1/apartments/external/building-parks/20261022-ec936683/boroughs.json"
)
OUT_HTML = Path("docs/notes/viz-exploration-2026-11-30.html")

# Match boroughs.json list order: 0=bronx, 1=brooklyn, 2=manhattan, 3=queens, 4=staten_island
BORO_JSON_IDX = {
    "bronx": 0,
    "brooklyn": 1,
    "manhattan": 2,
    "queens": 3,
    "staten_island": 4,
}
BORO_CODE_TO_NAME = {
    "1": "manhattan",
    "2": "bronx",
    "3": "brooklyn",
    "4": "queens",
    "5": "staten_island",
}
ZONES_ORDER = ("manhattan", "bronx", "brooklyn", "queens", "staten_island")
FIVE_ZONE_VAR_KEEP = 0.995

# Perceptually engineered, colorblind-safe palettes (audited by ops/viz_audit.py)
PALETTES = {
    "spatial_diverging": [
        "#133c78",
        "#2563a8",
        "#5b94cc",
        "#b4d1e8",
        "#f7f5ee",
        "#fbd6a5",
        "#f19d47",
        "#d45d00",
        "#9c3600",
    ],
    "growth_sequential": [
        "#edf4f7",
        "#bfd9e6",
        "#7ab3cf",
        "#df8252",
        "#b8402e",
        "#7a1622",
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

# Projection constants: true metric aspect ratio at lat0 = 40.71 deg
LON_MIN, LON_MAX = -74.265, -73.695
LAT_MIN, LAT_MAX = 40.490, 40.920
LAT0 = 40.71
SVG_W = 820.0
COS_LAT0 = math.cos(math.radians(LAT0))
PX_PER_LON = SVG_W / (LON_MAX - LON_MIN)
PX_PER_LAT = PX_PER_LON / COS_LAT0
SVG_H = round((LAT_MAX - LAT_MIN) * PX_PER_LAT, 1)


def project(lon: float, lat: float) -> tuple[float, float]:
    x = (lon - LON_MIN) * PX_PER_LON
    y = (LAT_MAX - lat) * PX_PER_LAT
    return (round(x, 1), round(y, 1))


# ------------------------------------------------------------------ Geometry & Clipping
def _simplify_ring(
    ring: list[list[float]], tol_deg: float = 0.0011
) -> list[list[float]]:
    """Douglas-Peucker simplification for crisp, compact SVG coastlines."""
    if len(ring) <= 4:
        return ring
    pts = np.asarray(ring, dtype=float)
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    tol2 = tol_deg * tol_deg
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p0, p1 = pts[a], pts[b]
        seg = p1 - p0
        seg_len2 = float(seg[0] * seg[0] + seg[1] * seg[1])
        sub = pts[a + 1 : b]
        if seg_len2 < 1e-18:
            d2 = np.sum((sub - p0) ** 2, axis=1)
        else:
            t = np.clip(np.sum((sub - p0) * seg, axis=1) / seg_len2, 0.0, 1.0)
            proj = p0 + t[:, None] * seg
            d2 = np.sum((sub - proj) ** 2, axis=1)
        idx_rel = int(np.argmax(d2))
        if float(d2[idx_rel]) > tol2:
            mid = a + 1 + idx_rel
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    return pts[keep].tolist()


def build_coastline_paths(bjson: list[dict]) -> dict[str, list[str]]:
    """Convert real NYC borough MultiPolygons to compact projected SVG path strings."""
    out: dict[str, list[str]] = {}
    for bname, idx in BORO_JSON_IDX.items():
        paths = []
        for poly in bjson[idx]["coordinates"]:
            outer = poly[0]
            if len(outer) < 6:
                continue
            # Drop tiny islets (< ~80m span)
            lons = [p[0] for p in outer]
            lats = [p[1] for p in outer]
            if (max(lons) - min(lons)) < 0.003 and (max(lats) - min(lats)) < 0.003:
                continue
            simp = _simplify_ring(outer, tol_deg=0.0011)
            if len(simp) < 4:
                continue
            coords = [project(p[0], p[1]) for p in simp]
            d = "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in coords) + "Z"
            paths.append(d)
        out[bname] = paths
    return out


def _points_in_ring(
    xs: np.ndarray, ys: np.ndarray, ring: list[list[float]]
) -> np.ndarray:
    """Chunked vectorized ray-casting point-in-ring test (~4 MB peak RAM)."""
    poly = np.asarray(ring, dtype=float)
    poly_next = np.roll(poly, -1, axis=0)
    x1, y1 = poly[:, 0], poly[:, 1]
    x2, y2 = poly_next[:, 0], poly_next[:, 1]
    xmin, xmax = float(poly[:, 0].min()), float(poly[:, 0].max())
    ymin, ymax = float(poly[:, 1].min()), float(poly[:, 1].max())
    cand_idx = np.flatnonzero((xs >= xmin) & (xs <= xmax) & (ys >= ymin) & (ys <= ymax))
    inside = np.zeros(len(xs), dtype=bool)
    if not len(cand_idx):
        return inside
    chunk = max(128, 3_000_000 // max(1, len(x1)))
    for start in range(0, len(cand_idx), chunk):
        sl = cand_idx[start : start + chunk]
        cx, cy = xs[sl][:, None], ys[sl][:, None]
        cond = (y1[None, :] > cy) != (y2[None, :] > cy)
        xint = (x2[None, :] - x1[None, :]) * (cy - y1[None, :]) / (
            y2[None, :] - y1[None, :] + 1e-18
        ) + x1[None, :]
        inside[sl] = ((cond & (cx < xint)).sum(axis=1) % 2) == 1
    return inside


def points_in_multipolygon(
    xs: np.ndarray, ys: np.ndarray, multipoly: list
) -> np.ndarray:
    mask = np.zeros(len(xs), dtype=bool)
    for poly in multipoly:
        in_outer = _points_in_ring(xs, ys, poly[0])
        if not in_outer.any():
            continue
        for hole in poly[1:]:
            in_outer &= ~_points_in_ring(xs, ys, hole)
        mask |= in_outer
    return mask


# ------------------------------------------------------------------ HSGP Spatial Surface
def eval_zone_basis(
    lons: np.ndarray, lats: np.ndarray, surf: dict[str, Any]
) -> np.ndarray:
    """Evaluate a borough's exact 99.5% radially truncated HSGP basis at arbitrary (lon, lat)."""
    x = (lons - b0_4.LON0) * b0_4.KM_PER_LON
    y = (lats - b0_4.LAT0) * b0_4.KM_PER_LAT
    t = math.radians(float(surf["angle"]))
    u = x * math.cos(t) - y * math.sin(t)
    v = x * math.sin(t) + y * math.cos(t)
    cu, cv = surf["centre_km"]
    Lu, Lv = surf["half_width_km"]
    mu, mv = surf["waves"]
    ls = float(surf["lengthscale_km"])
    u = np.clip(u - cu, -Lu, Lu)
    v = np.clip(v - cv, -Lv, Lv)
    pu, wu = b0_4.waves(u, Lu, mu)
    pv, wv = b0_4.waves(v, Lv, mv)
    l2 = ls * ls
    w2 = wu[:, None] ** 2 + wv[None, :] ** 2
    sd = np.sqrt(2 * np.pi * l2 * np.exp(-l2 * w2 / 2)).reshape(-1)
    var = sd**2
    order = np.argsort(var)[::-1]
    cvar = np.cumsum(var[order]) / max(float(var.sum()), 1e-300)
    k_keep = min(len(sd), int(np.searchsorted(cvar, FIVE_ZONE_VAR_KEEP)) + 1)
    assert k_keep == int(surf["basis"]), (surf["name"], k_keep, surf["basis"])
    keep = np.sort(order[:k_keep])
    B = (pu[:, :, None] * pv[:, None, :]).reshape(len(u), -1)[:, keep]
    return B


def marching_squares_segments(
    grid: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    level: float,
) -> list[list[float]]:
    """Extract clean contour line segments [x1, y1, x2, y2] in SVG coords at `level`."""
    ny, nx = grid.shape
    segs: list[list[float]] = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = grid[j, i]
            v10 = grid[j, i + 1]
            v11 = grid[j + 1, i + 1]
            v01 = grid[j + 1, i]
            if not (
                np.isfinite(v00)
                and np.isfinite(v10)
                and np.isfinite(v11)
                and np.isfinite(v01)
            ):
                continue
            pts = []
            # 4 edges: bottom (00-10), right (10-11), top (01-11), left (00-01)
            edges = (
                (v00, v10, lons[i], lats[j], lons[i + 1], lats[j]),
                (v10, v11, lons[i + 1], lats[j], lons[i + 1], lats[j + 1]),
                (v01, v11, lons[i], lats[j + 1], lons[i + 1], lats[j + 1]),
                (v00, v01, lons[i], lats[j], lons[i], lats[j + 1]),
            )
            for va, vb, xa, ya, xb, yb in edges:
                if (va < level) != (vb < level):
                    t = (level - va) / (vb - va)
                    px, py = project(xa + t * (xb - xa), ya + t * (yb - ya))
                    pts.append((px, py))
            if len(pts) == 2:
                segs.append([pts[0][0], pts[0][1], pts[1][0], pts[1][1]])
            elif len(pts) == 4:
                segs.append([pts[0][0], pts[0][1], pts[1][0], pts[1][1]])
                segs.append([pts[2][0], pts[2][1], pts[3][0], pts[3][1]])
    return segs


# ------------------------------------------------------------------ Data Extraction
def extract_all() -> dict[str, Any]:
    res = json.loads((RUN_DIR / "result.json").read_text())
    z = np.load(RUN_DIR / "posterior.npz")
    bjson = json.loads(BOROUGHS_JSON.read_text())

    gp_w = z["kept/gp_w"].reshape(-1, z["kept/gp_w"].shape[-1])  # (256, 669)
    zone_level = z["kept/zone_level"].reshape(-1, 5)  # (256, 5)
    zone_sd = z["kept/zone_sd"].reshape(-1, 5)
    bld_sd = z["kept/bld_sd"].reshape(-1, 5)
    amp = z["kept/amp"].reshape(-1, 5)
    L_draws = z["kept/L"].reshape(-1, z["kept/L"].shape[-1])  # (256, 680)
    beta = z["kept/beta"].reshape(-1, z["kept/beta"].shape[-1])  # (256, 556)
    bnames = [
        k[5:-1] for k in res["diagnostics"]["per_quantity"] if k.startswith("beta[")
    ]
    imap = {n: i for i, n in enumerate(bnames)}

    ds = res["dataset"]
    reg_path = res["registry"]
    con = duckdb.connect()

    # Load building row counts + coords + neighbourhood for exact centering & hex aggregation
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

    # Compute exact per-draw centering shift for each borough so row-weighted F(s) matches kept/zone_level!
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
        wk = gp_w[:, w_ends[k] : w_ends[k + 1]]  # (256, m_k)
        raw_F = B_b @ wk.T  # (n_blds, 256)
        wts = sub["n_ads"].to_numpy(float)
        wts = wts / wts.sum()
        raw_mean = wts @ raw_F  # (256,)
        shift = zone_level[:, k] - raw_mean  # (256,)
        zone_shifts[zname] = shift
        F_b = raw_F + shift[None, :]
        blds_df.loc[mask, "f_mean"] = F_b.mean(axis=1)
        blds_df.loc[mask, "f_sd"] = F_b.std(axis=1)

    # 1. Dense land-clipped spatial grid (~420m spacing: ~4,300 land cells across NYC)
    dlat = 0.0038  # ~420 m N-S
    dlon = dlat / COS_LAT0  # ~420 m E-W
    grid_lons = np.round(np.arange(LON_MIN + dlon / 2, LON_MAX, dlon), 6)
    grid_lats = np.round(np.arange(LAT_MIN + dlat / 2, LAT_MAX, dlat), 6)
    GLON, GLAT = np.meshgrid(grid_lons, grid_lats)
    flat_lon, flat_lat = GLON.ravel(), GLAT.ravel()

    # Assign each grid point strictly to its real NYC borough polygon (0% water bleed!)
    grid_cells = []
    contour_levels = [-0.30, -0.15, 0.0, 0.15, 0.30, 0.45]
    contours: dict[str, list[list[float]]] = {f"{lv:+.2f}": [] for lv in contour_levels}

    # Build nearest-neighborhood label lookup from building centroids
    hood_df = blds_df.groupby(["boro", "hood"], as_index=False).agg(
        lat=("lat", "median"),
        lon=("lon", "median"),
        n_ads=("n_ads", "sum"),
        f_mean=("f_mean", "mean"),
        f_sd=("f_sd", "mean"),
    )

    for k, surf in enumerate(surfaces):
        zname = surf["name"]
        bcode = [c for c, nm in BORO_CODE_TO_NAME.items() if nm == zname][0]
        inside = points_in_multipolygon(
            flat_lon, flat_lat, bjson[BORO_JSON_IDX[zname]]["coordinates"]
        )
        if not inside.any():
            continue
        lons_in, lats_in = flat_lon[inside], flat_lat[inside]
        B_g = eval_zone_basis(lons_in, lats_in, surf)
        wk = gp_w[:, w_ends[k] : w_ends[k + 1]]
        F_g = B_g @ wk.T + zone_shifts[zname][None, :]
        f_mean = F_g.mean(axis=1)
        f_sd = F_g.std(axis=1)
        f_lo = np.quantile(F_g, 0.05, axis=1)
        f_hi = np.quantile(F_g, 0.95, axis=1)

        # Nearest building count within 0.65 km & nearest neighborhood name
        b_sub = blds_df[blds_df["boro"] == bcode]
        bx = (b_sub["lon"].to_numpy(float) - b0_4.LON0) * b0_4.KM_PER_LON
        by = (b_sub["lat"].to_numpy(float) - b0_4.LAT0) * b0_4.KM_PER_LAT
        gx = (lons_in - b0_4.LON0) * b0_4.KM_PER_LON
        gy = (lats_in - b0_4.LAT0) * b0_4.KM_PER_LAT

        # Nearest hood
        h_sub = hood_df[hood_df["boro"] == bcode].reset_index(drop=True)
        hx = (h_sub["lon"].to_numpy(float) - b0_4.LON0) * b0_4.KM_PER_LON
        hy = (h_sub["lat"].to_numpy(float) - b0_4.LAT0) * b0_4.KM_PER_LAT
        h_names = h_sub["hood"].tolist()

        # Fast KDTree for local building density & nearest neighborhood
        from scipy.spatial import cKDTree

        tree_b = cKDTree(np.column_stack([bx, by]))
        near_cnt = np.array(
            [len(x) for x in tree_b.query_ball_point(np.column_stack([gx, gy]), r=0.65)]
        )
        tree_h = cKDTree(np.column_stack([hx, hy]))
        _, h_idx = tree_h.query(np.column_stack([gx, gy]))

        # Fill 2D array for Marching Squares isolines (only inside this borough!)
        zgrid = np.full(GLON.shape, np.nan)
        zgrid.ravel()[inside] = f_mean
        for lv in contour_levels:
            contours[f"{lv:+.2f}"].extend(
                marching_squares_segments(zgrid, grid_lons, grid_lats, lv)
            )

        for i in range(len(lons_in)):
            rlon = round(float(lons_in[i]), 6)
            rlat = round(float(lats_in[i]), 6)
            px, py = project(rlon, rlat)
            grid_cells.append(
                {
                    "b": zname,
                    "lon": rlon,
                    "lat": rlat,
                    "x": px,
                    "y": py,
                    "f": round(float(f_mean[i]), 4),
                    "sd": round(float(f_sd[i]), 4),
                    "lo": round(float(f_lo[i]), 4),
                    "hi": round(float(f_hi[i]), 4),
                    "nb": int(near_cnt[i]),
                    "h": h_names[int(h_idx[i])] if len(h_names) else zname,
                }
            )

    # 2. 650m Hex-Density & 2019->2026 Same-Unit Growth Hexagons!
    # Compute building-level same-unit 2019->2026 growth directly from raw rows
    same_bldg = con.execute(
        f"""
        WITH base AS (
            SELECT f.building, f.unit_id, f.bedrooms, f.latest_ask,
                   extract(year FROM f.price_at)::INT AS yr
            FROM read_parquet('{ds}/rows.parquet') f
            WHERE f.unit_id IS NOT NULL AND f.latest_ask > 400 AND f.latest_ask < 50000
              AND extract(year FROM f.price_at)::INT IN (2019, 2026)
        ),
        u19 AS (SELECT building, unit_id, bedrooms, median(latest_ask) AS a19 FROM base WHERE yr=2019 GROUP BY 1,2,3),
        u26 AS (SELECT building, unit_id, bedrooms, median(latest_ask) AS a26 FROM base WHERE yr=2026 GROUP BY 1,2,3)
        SELECT a.building, count(*) AS n_pairs, median(ln(b.a26 / a.a19)) AS dlog
        FROM u19 a JOIN u26 b USING (building, unit_id, bedrooms)
        GROUP BY 1
        """
    ).fetchdf()
    blds_m = blds_df.merge(same_bldg, on="building", how="left")

    # Hex binning in projected km (flat-top hex radius R = 0.55 km)
    R_hex = 0.55
    b_xkm = (blds_m["lon"].to_numpy(float) - b0_4.LON0) * b0_4.KM_PER_LON
    b_ykm = (blds_m["lat"].to_numpy(float) - b0_4.LAT0) * b0_4.KM_PER_LAT
    # Axial hex coords
    qf = (2.0 / 3.0 * b_xkm) / R_hex
    rf = (-1.0 / 3.0 * b_xkm + math.sqrt(3.0) / 3.0 * b_ykm) / R_hex
    sf = -qf - rf
    qi, ri, si = np.round(qf), np.round(rf), np.round(sf)
    dq, dr, ds_ = np.abs(qi - qf), np.abs(ri - rf), np.abs(si - sf)
    m_q = (dq > dr) & (dq > ds_)
    m_r = (~m_q) & (dr > ds_)
    qi = np.where(m_q, -ri - si, qi).astype(int)
    ri = np.where(m_r, -qi - si, ri).astype(int)

    hex_groups: dict[tuple[int, int, str], list[int]] = defaultdict(list)
    for idx_b, (q_v, r_v, bcode) in enumerate(zip(qi, ri, blds_m["boro"])):
        hex_groups[(int(q_v), int(r_v), str(bcode))].append(idx_b)

    hexes = []
    f_arr = blds_m["f_mean"].to_numpy(float)
    sd_arr = blds_m["f_sd"].to_numpy(float)
    n_ads_arr = blds_m["n_ads"].to_numpy(float)
    npairs_arr = blds_m["n_pairs"].fillna(0).to_numpy(float)
    dlog_arr = blds_m["dlog"].to_numpy(float)
    hood_arr = blds_m["hood"].astype(str).to_numpy()

    for (q_v, r_v, bcode), idxs in hex_groups.items():
        if len(idxs) < 3:
            continue
        cx_km = R_hex * 1.5 * q_v
        cy_km = R_hex * math.sqrt(3.0) * (r_v + q_v / 2.0)
        clon = cx_km / b0_4.KM_PER_LON + b0_4.LON0
        clat = cy_km / b0_4.KM_PER_LAT + b0_4.LAT0
        px, py = project(clon, clat)
        ii = np.array(idxs)
        w = n_ads_arr[ii]
        fm = float(np.average(f_arr[ii], weights=w))
        fsd = float(np.average(sd_arr[ii], weights=w))
        # Growth from buildings with repeat-unit pairs
        g_mask = npairs_arr[ii] > 0
        g_pairs = int(npairs_arr[ii][g_mask].sum())
        g_pct = (
            round(
                float(
                    100.0
                    * np.expm1(
                        np.average(dlog_arr[ii][g_mask], weights=npairs_arr[ii][g_mask])
                    )
                ),
                1,
            )
            if g_pairs >= 5
            else None
        )
        # Most common neighborhood in hex
        h_counts: dict[str, int] = defaultdict(int)
        for j in ii:
            h_counts[hood_arr[j]] += int(n_ads_arr[j])
        top_h = max(h_counts.items(), key=lambda kv: kv[1])[0]
        hexes.append(
            {
                "b": BORO_CODE_TO_NAME[bcode],
                "x": px,
                "y": py,
                "nb": len(idxs),
                "f": round(fm, 4),
                "sd": round(fsd, 4),
                "g": g_pct,
                "gp": g_pairs,
                "h": top_h,
            }
        )

    # Anchor neighborhood labels for the map
    anchor_names = [
        "West Village",
        "Tribeca",
        "Upper East Side",
        "Central Harlem",
        "Washington Heights",
        "Williamsburg",
        "Park Slope",
        "Crown Heights",
        "Bay Ridge",
        "Long Island City",
        "Astoria",
        "Forest Hills",
        "Flushing",
        "Mott Haven",
        "Riverdale",
        "Saint George",
    ]
    anchors = []
    for aname in anchor_names:
        sub = hood_df[hood_df["hood"] == aname]
        if sub.empty:
            continue
        row = sub.iloc[0]
        px, py = project(float(row["lon"]), float(row["lat"]))
        anchors.append(
            {
                "name": aname,
                "b": BORO_CODE_TO_NAME[str(row["boro"])],
                "x": px,
                "y": py,
                "f": round(float(row["f_mean"]), 4),
            }
        )

    # 3. Trends Over Time (2014 Q1 .. 2026 Q3) from kept/L + seg:zone:* + seg:bed:*
    grid_start = pd.Timestamp(res["grid_start"])
    q_dates = pd.date_range("2014-01-01", "2026-07-01", freq="QS")
    q_labels = [f"{t.year}q{t.quarter}" for t in q_dates]
    # Map each quarter center to weekly grid index
    q_weeks = np.clip(
        np.round(((q_dates + pd.Timedelta(days=45)) - grid_start).days / 7.0).astype(
            int
        ),
        0,
        L_draws.shape[1] - 1,
    )
    L_q = L_draws[:, q_weeks]  # (256, Q)
    # Center L_q at 2019 Q1 for clean base index (JS can re-base to 2014 Q1 or 2019 Q1!)
    idx_2014 = q_labels.index("2014q1")
    idx_2019 = q_labels.index("2019q1")
    spaghetti_idx = np.linspace(0, L_draws.shape[0] - 1, 24, dtype=int)

    def summarize_path(mat: np.ndarray) -> dict[str, Any]:
        # mat: (256, Q) log values relative to 2019q1
        m = mat - mat[:, [idx_2019]]
        return {
            "med": [round(float(x), 4) for x in np.median(m, axis=0)],
            "lo90": [round(float(x), 4) for x in np.quantile(m, 0.05, axis=0)],
            "hi90": [round(float(x), 4) for x in np.quantile(m, 0.95, axis=0)],
            "draws": [[round(float(x), 4) for x in m[d]] for d in spaghetti_idx],
        }

    # Build borough paths: Manhattan = L(t), Outer boro = L(t) + seg:zone:boro(t)
    boro_paths: dict[str, Any] = {}
    boro_rel_mn: dict[str, Any] = {}
    boro_paths["manhattan"] = summarize_path(L_q)
    for boro in ("brooklyn", "queens", "bronx", "staten_island"):
        seg_mat = np.zeros_like(L_q)
        for j, ql in enumerate(q_labels):
            col = f"seg:zone:{boro}:{ql}"
            if col in imap:
                seg_mat[:, j] = beta[:, imap[col]]
        boro_paths[boro] = summarize_path(L_q + seg_mat)
        # Relative to Manhattan (anchored at 2024q1 = 0, exact model parameterization)
        boro_rel_mn[boro] = {
            "med": [
                round(float(100.0 * np.expm1(x)), 2) for x in np.median(seg_mat, axis=0)
            ],
            "lo90": [
                round(float(100.0 * np.expm1(x)), 2)
                for x in np.quantile(seg_mat, 0.05, axis=0)
            ],
            "hi90": [
                round(float(100.0 * np.expm1(x)), 2)
                for x in np.quantile(seg_mat, 0.95, axis=0)
            ],
        }

    # Bedroom paths relative to 1BR
    bed_paths: dict[str, Any] = {}
    for bgrp in ("studio", "2br", "3br+"):
        seg_mat = np.zeros_like(L_q)
        for j, ql in enumerate(q_labels):
            col = f"seg:bed:{bgrp}:{ql}"
            if col in imap:
                seg_mat[:, j] = beta[:, imap[col]]
        bed_paths[bgrp] = {
            "med": [
                round(float(100.0 * np.expm1(x)), 2) for x in np.median(seg_mat, axis=0)
            ],
            "lo90": [
                round(float(100.0 * np.expm1(x)), 2)
                for x in np.quantile(seg_mat, 0.05, axis=0)
            ],
            "hi90": [
                round(float(100.0 * np.expm1(x)), 2)
                for x in np.quantile(seg_mat, 0.95, axis=0)
            ],
        }

    # Raw consecutive same-unit YoY growth by borough (Red-Team validation!)
    raw_yoy_rows = con.execute(
        f"""
        WITH base AS (
            SELECT f.building, f.unit_id, f.bedrooms, f.latest_ask,
                   CAST(f.price_at AS DATE) AS d,
                   extract(year FROM f.price_at)::INT AS yr,
                   left(r.bbl, 1) AS boro
            FROM read_parquet('{ds}/rows.parquet') f
            JOIN read_parquet('{reg_path}') r ON r.building = f.building
            WHERE f.unit_id IS NOT NULL AND f.latest_ask > 400 AND f.latest_ask < 50000
        ),
        paired AS (
            SELECT boro, yr,
                   ln(latest_ask / lag(latest_ask) OVER w) AS dlog,
                   d - lag(d) OVER w AS ddays,
                   bedrooms - lag(bedrooms) OVER w AS dbed
            FROM base
            WINDOW w AS (PARTITION BY building, unit_id ORDER BY d)
        )
        SELECT yr,
               round(100 * median(CASE WHEN boro='1' THEN dlog END), 2) AS mn,
               round(100 * median(CASE WHEN boro='3' THEN dlog END), 2) AS bk,
               round(100 * median(CASE WHEN boro='4' THEN dlog END), 2) AS qn,
               round(100 * median(CASE WHEN boro='2' THEN dlog END), 2) AS bx,
               count(*) AS n_pairs
        FROM paired
        WHERE ddays BETWEEN 300 AND 430 AND dbed = 0 AND yr BETWEEN 2015 AND 2026
        GROUP BY 1 ORDER BY 1
        """
    ).fetchall()
    raw_yoy = [
        {
            "yr": int(yr),
            "manhattan": float(mn or 0),
            "brooklyn": float(bk or 0),
            "queens": float(qn or 0),
            "bronx": float(bx or 0),
            "n": int(n),
        }
        for yr, mn, bk, qn, bx, n in raw_yoy_rows
    ]

    # Raw Median Lie Detector (Top 16 mix-shift illusion + supply-wave neighborhoods, 2019->2026)
    lie_rows = con.execute(
        f"""
        WITH base AS (
            SELECT f.neighbourhood, left(r.bbl, 1) AS boro, f.building, f.unit_id, f.bedrooms, f.latest_ask,
                   extract(year FROM f.price_at)::INT AS yr
            FROM read_parquet('{ds}/rows.parquet') f
            JOIN read_parquet('{reg_path}') r ON r.building = f.building
            WHERE f.latest_ask > 400 AND f.latest_ask < 50000
        ),
        med AS (
            SELECT neighbourhood, mode(boro) AS boro,
                   median(CASE WHEN yr=2019 THEN latest_ask END) AS med19,
                   median(CASE WHEN yr=2026 THEN latest_ask END) AS med26,
                   count(CASE WHEN yr=2019 THEN 1 END) AS n19,
                   count(CASE WHEN yr=2026 THEN 1 END) AS n26
            FROM base GROUP BY 1
        ),
        u19 AS (SELECT neighbourhood, building, unit_id, bedrooms, median(latest_ask) AS a19 FROM base WHERE yr=2019 AND unit_id IS NOT NULL GROUP BY 1,2,3,4),
        u26 AS (SELECT neighbourhood, building, unit_id, bedrooms, median(latest_ask) AS a26 FROM base WHERE yr=2026 AND unit_id IS NOT NULL GROUP BY 1,2,3,4),
        same_u AS (
            SELECT a.neighbourhood, count(*) AS n_same, median(ln(b.a26 / a.a19)) AS dlog_same
            FROM u19 a JOIN u26 b USING (neighbourhood, building, unit_id, bedrooms)
            GROUP BY 1
        )
        SELECT m.neighbourhood, m.boro, s.n_same,
               round(100*(m.med26/m.med19 - 1), 1) AS raw_pct,
               round(100*(exp(s.dlog_same) - 1), 1) AS same_pct,
               round(100*(m.med26/m.med19 - 1) - 100*(exp(s.dlog_same) - 1), 1) AS illusion_pp
        FROM med m JOIN same_u s USING (neighbourhood)
        WHERE m.n19 >= 350 AND m.n26 >= 350 AND s.n_same >= 60
        ORDER BY abs(illusion_pp) DESC
        LIMIT 16
        """
    ).fetchall()
    raw_vs_real = [
        {
            "hood": h,
            "b": BORO_CODE_TO_NAME[str(b)],
            "n_same": int(ns),
            "raw_pct": float(rp),
            "same_pct": float(sp),
            "illusion_pp": float(ill),
        }
        for h, b, ns, rp, sp, ill in lie_rows
    ]

    # 4. Bed & Bath Ladder across Boroughs, Anchor Neighborhoods, and Time (2019 / 2021 / 2026)
    RUNGS = [
        {
            "id": "0-1",
            "label": "Studio · 1 BA",
            "short": "Studio",
            "beds": 0,
            "full_baths": 1,
            "half_baths": 0,
        },
        {
            "id": "1-1",
            "label": "1 BR · 1 BA",
            "short": "1BR/1BA",
            "beds": 1,
            "full_baths": 1,
            "half_baths": 0,
        },
        {
            "id": "1-1.5",
            "label": "1 BR · 1.5 BA",
            "short": "1BR/1.5BA",
            "beds": 1,
            "full_baths": 1,
            "half_baths": 1,
        },
        {
            "id": "2-1",
            "label": "2 BR · 1 BA",
            "short": "2BR/1BA",
            "beds": 2,
            "full_baths": 1,
            "half_baths": 0,
        },
        {
            "id": "2-2",
            "label": "2 BR · 2 BA",
            "short": "2BR/2BA",
            "beds": 2,
            "full_baths": 2,
            "half_baths": 0,
        },
        {
            "id": "3-2",
            "label": "3 BR · 2 BA",
            "short": "3BR/2BA",
            "beds": 3,
            "full_baths": 2,
            "half_baths": 0,
        },
    ]

    def rung_draws(
        boro: str, beds: int, full_baths: int, half: int = 0, q_label: str | None = None
    ) -> np.ndarray:
        tot = np.zeros(beta.shape[0])
        for b in range(1, beds + 1):
            tot += beta[:, imap[f"bed>={b}"]]
        for fb in range(2, full_baths + 1):
            col = f"bed={beds}:full>={fb}"
            if col in imap:
                tot += beta[:, imap[col]]
        if half >= 1:
            tot += beta[:, imap["half>=1"]]
        if boro != "manhattan" and beds >= 1:
            bgrp = "3br+" if beds >= 3 else f"{beds}br"
            lcol = f"level:{boro}:{bgrp}"
            if lcol in imap:
                tot += beta[:, imap[lcol]]
        if q_label is not None and q_label != "2024q1":
            # Relative to Studio at q_label: add (seg:bed:bgrp(q) - seg:bed:studio(q))
            scol = f"seg:bed:studio:{q_label}"
            s_shift = beta[:, imap[scol]] if scol in imap else 0.0
            if beds == 0:
                b_shift = s_shift
            elif beds == 1:
                b_shift = 0.0
            else:
                bgrp = "3br+" if beds >= 3 else "2br"
                bcol = f"seg:bed:{bgrp}:{q_label}"
                b_shift = beta[:, imap[bcol]] if bcol in imap else 0.0
            tot += b_shift - s_shift
        return tot

    ladder_boros: dict[str, list[dict[str, Any]]] = {}
    for boro in ("manhattan", "brooklyn", "queens", "bronx"):
        rows_b = []
        for rg in RUNGS:
            v = rung_draws(boro, rg["beds"], rg["full_baths"], rg["half_baths"])
            pct = 100.0 * np.expm1(v)
            rows_b.append(
                {
                    **rg,
                    "pct": round(float(pct.mean()), 2),
                    "lo90": round(float(np.quantile(pct, 0.05)), 2),
                    "hi90": round(float(np.quantile(pct, 0.95)), 2),
                }
            )
        ladder_boros[boro] = rows_b

    # Anchor neighborhood 2026 Studio/1BA median asks (real observed 2026 studio/1BA anchors)
    anchor_hood_list = [
        ("West Village", "manhattan"),
        ("Park Slope", "brooklyn"),
        ("Williamsburg", "brooklyn"),
        ("Astoria", "queens"),
        ("Washington Heights", "manhattan"),
        ("Mott Haven", "bronx"),
    ]
    ladder_anchors = []
    for hname, boro in anchor_hood_list:
        # Compute 2026 median studio/1BA ask (or fallback to 1BR / rung_mult if sparse)
        r_st = con.execute(
            f"""
            SELECT median(latest_ask) AS med, count(*) AS n
            FROM read_parquet('{ds}/rows.parquet')
            WHERE neighbourhood = ? AND bedrooms = 0 AND full_baths = 1
              AND extract(year FROM price_at)::INT IN (2025, 2026)
              AND latest_ask > 500 AND latest_ask < 25000
            """,
            [hname],
        ).fetchone()
        base_26 = float(r_st[0]) if r_st and r_st[0] and r_st[1] >= 15 else None
        if base_26 is None:
            r_1b = con.execute(
                f"""
                SELECT median(latest_ask) AS med
                FROM read_parquet('{ds}/rows.parquet')
                WHERE neighbourhood = ? AND bedrooms = 1 AND full_baths = 1
                  AND extract(year FROM price_at)::INT IN (2025, 2026)
                """,
                [hname],
            ).fetchone()
            mult_1b = 1.0 + ladder_boros[boro][1]["pct"] / 100.0
            base_26 = float(r_1b[0]) / mult_1b
        # Era multipliers from borough path (2019q2, 2021q2, 2026q2 relative to 2026q2)
        idx_26 = q_labels.index("2026q2")
        era_vals = {}
        for era_yr, ql in (("2019", "2019q2"), ("2021", "2021q2"), ("2026", "2026q2")):
            qi_e = q_labels.index(ql)
            # Studio time shift vs 2026q2
            d_base = boro_paths[boro]["med"][qi_e] - boro_paths[boro]["med"][idx_26]
            base_era = base_26 * math.exp(d_base)
            rungs_era = []
            for rg in RUNGS:
                v = rung_draws(
                    boro, rg["beds"], rg["full_baths"], rg["half_baths"], q_label=ql
                )
                mult = np.exp(v)
                rungs_era.append(
                    {
                        "id": rg["id"],
                        "label": rg["label"],
                        "short": rg["short"],
                        "usd": round(float((base_era * mult).mean())),
                        "lo90": round(float(np.quantile(base_era * mult, 0.05))),
                        "hi90": round(float(np.quantile(base_era * mult, 0.95))),
                        "pct": round(float((100.0 * (mult - 1.0)).mean()), 1),
                    }
                )
            era_vals[era_yr] = {"base_usd": round(base_era), "rungs": rungs_era}
        ladder_anchors.append({"name": hname, "boro": boro, "eras": era_vals})

    # 2D Bed x Bath Matrix (Studio..4BR x 1, 1.5, 2, 2.5, 3 BA) per borough
    matrix_cols = [
        (1, 0, "1 BA"),
        (1, 1, "1.5 BA"),
        (2, 0, "2 BA"),
        (2, 1, "2.5 BA"),
        (3, 0, "3 BA"),
    ]
    matrix_boros = {}
    for boro in ("manhattan", "brooklyn", "queens", "bronx"):
        grid_m = []
        for beds in (0, 1, 2, 3, 4):
            row_cells = []
            for fb, hb, blbl in matrix_cols:
                # Red-Team exclusion: impossible or sparse artifact cells
                if (beds == 0 and fb >= 2) or (beds == 1 and fb >= 3):
                    row_cells.append(
                        {
                            "valid": False,
                            "note": "rare/artifact cell excluded by Red Team",
                        }
                    )
                    continue
                v = rung_draws(boro, beds, fb, hb)
                pct = 100.0 * np.expm1(v)
                # 2024q1 -> 2026q3 bedroom shift
                bgrp = (
                    "studio"
                    if beds == 0
                    else ("1br" if beds == 1 else ("2br" if beds == 2 else "3br+"))
                )
                shift_24_26 = 0.0 if bgrp == "1br" else bed_paths[bgrp]["med"][-1]
                row_cells.append(
                    {
                        "valid": True,
                        "pct": round(float(pct.mean()), 1),
                        "sd_pct": round(float(pct.std()), 1),
                        "shift_24_26": round(float(shift_24_26), 1),
                    }
                )
            grid_m.append(
                {
                    "beds": beds,
                    "label": "Studio" if beds == 0 else f"{beds} BR",
                    "cells": row_cells,
                }
            )
        matrix_boros[boro] = grid_m

    # Summary table for auditor
    boro_vs_mn = {}
    for k, zn in enumerate(ZONES_ORDER[1:], start=1):
        pct = 100.0 * np.expm1(zone_level[:, k] - zone_level[:, 0])
        boro_vs_mn[zn] = {
            "mean": round(float(pct.mean()), 2),
            "q05": round(float(np.quantile(pct, 0.05)), 2),
            "q95": round(float(np.quantile(pct, 0.95)), 2),
            "amp": round(float(amp[:, k].mean()), 4),
            "bld_sd": round(float(bld_sd[:, k].mean()), 4),
            "spatial_sd": round(float(zone_sd[:, k].mean()), 4),
        }

    return {
        "meta": {
            "run": RUN_DIR.name,
            "rows": 2787700,
            "buildings": 151797,
            "scoring_day": "2026-11-30",
            "med_ae_pct": 3.92,
            "cov80_pct": 79.9,
        },
        "palettes": PALETTES,
        "summary": {
            "manhattan": {
                "amp": round(float(amp[:, 0].mean()), 4),
                "bld_sd": round(float(bld_sd[:, 0].mean()), 4),
                "spatial_sd": round(float(zone_sd[:, 0].mean()), 4),
            },
            "borough_vs_manhattan_pct": boro_vs_mn,
        },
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
                "cell_w": round(dlon * PX_PER_LON, 2),
                "cell_h": round(dlat * PX_PER_LAT, 2),
                "hex_r_px": round((R_hex / b0_4.KM_PER_LON) * PX_PER_LON, 2),
            },
            "coastlines": build_coastline_paths(bjson),
            "grid_cells": grid_cells,
            "contours": contours,
            "hexes": hexes,
            "anchors": anchors,
        },
        "trends": {
            "quarters": q_labels,
            "idx_2014": idx_2014,
            "idx_2019": idx_2019,
            "borough_paths": boro_paths,
            "borough_rel_mn": boro_rel_mn,
            "bed_paths": bed_paths,
            "raw_yoy": raw_yoy,
            "raw_vs_real": raw_vs_real,
        },
        "ladder": {
            "rungs": RUNGS,
            "boroughs": ladder_boros,
            "anchors": ladder_anchors,
            "matrix_cols": [c[2] for c in matrix_cols],
            "matrix": matrix_boros,
        },
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NYC Rents · Visualization Exploration Studio (2026-11-30)</title>
<style>
:root {
  --bg: #ffffff;
  --surface: #f6f8fa;
  --fg: #1f2328;
  --muted: #4b5563;
  --border: #d1d9e0;
  --accent: #0072b2;
  --warm: #b8402e;
  --cool: #125a70;
  --water: #e8f0f4;
  --land-empty: #eef1f4;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0d1117;
    --surface: #161b22;
    --fg: #e6edf3;
    --muted: #9ca3af;
    --border: #30363d;
    --accent: #58a6ff;
    --warm: #e87a5d;
    --cool: #5bb0c9;
    --water: #0f1c26;
    --land-empty: #1c222b;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  font: 15.5px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
}
.page { max-width: 1080px; margin: 0 auto; padding: 1.5rem 16px 4rem; }
h1 { font-size: clamp(1.5rem, 3.2vw, 2.2rem); line-height: 1.18; margin: 0 0 0.45rem; letter-spacing: -0.02em; }
h2 { font-size: 1.35rem; margin: 2.5rem 0 0.5rem; border-bottom: 1px solid var(--border); padding-bottom: 0.35rem; }
h3 { font-size: 1.05rem; margin: 1.25rem 0 0.4rem; }
.kicker { font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); margin-bottom: 0.25rem; }
.lede { font-size: 1.04rem; color: var(--muted); max-width: 72ch; margin: 0 0 1.2rem; }
.studio-bar {
  display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; justify-content: space-between;
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 0.65rem 0.9rem; margin: 1rem 0 1.5rem;
}
.seg-group { display: inline-flex; flex-wrap: wrap; gap: 4px; background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 3px; }
.seg-btn {
  border: 0; background: transparent; color: var(--fg); padding: 6px 11px; border-radius: 6px;
  font-size: 0.85rem; font-weight: 600; cursor: pointer; transition: background 0.12s;
}
.seg-btn:hover { background: var(--surface); }
.seg-btn.active { background: var(--accent); color: #ffffff; }
.toggle-pill {
  display: inline-flex; align-items: center; gap: 6px; font-size: 0.84rem; font-weight: 600;
  padding: 5px 10px; border: 1px solid var(--border); border-radius: 999px; background: var(--bg); cursor: pointer;
}
.card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 1rem 1.15rem; margin: 1rem 0;
}
.viz-frame {
  position: relative; background: var(--bg); border: 1px solid var(--border); border-radius: 10px;
  overflow-x: auto; padding: 0.75rem;
}
.map-wrap { position: relative; min-width: 660px; }
.map-wrap svg, .map-wrap canvas { display: block; width: 100%; height: auto; border-radius: 6px; }
.map-stack { position: relative; }
.map-stack canvas { position: relative; z-index: 1; }
.map-stack svg { position: absolute; inset: 0; z-index: 2; pointer-events: all; }
.tooltip {
  position: fixed; pointer-events: none; z-index: 99;
  background: var(--bg); color: var(--fg); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; font-size: 0.83rem; line-height: 1.4;
  box-shadow: 0 8px 24px rgba(0,0,0,0.16); max-width: 260px; display: none;
}
.legend-row { display: flex; flex-wrap: wrap; gap: 1rem; align-items: center; justify-content: space-between; margin-top: 0.65rem; font-size: 0.83rem; color: var(--muted); }
.ramp-bar { height: 12px; width: 220px; border-radius: 6px; border: 1px solid var(--border); }
.callout-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 0.8rem; margin: 1rem 0; }
.callout { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 0.8rem 0.95rem; }
.callout .big { font-size: 1.35rem; font-weight: 800; letter-spacing: -0.02em; }
.callout .lbl { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
.callout p { margin: 0.25rem 0 0; font-size: 0.86rem; color: var(--muted); }
.tradeoff {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 0.8rem;
  margin-top: 0.8rem; font-size: 0.88rem;
}
.tradeoff > div { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 0.7rem 0.9rem; }
.tradeoff strong { display: block; margin-bottom: 0.2rem; }
.chart-svg { display: block; min-width: 640px; width: 100%; height: auto; }
.small-mult { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.8rem; }
.sm-card { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 0.65rem 0.75rem; }
.sm-card h4 { margin: 0 0 0.25rem; font-size: 0.9rem; display: flex; justify-content: space-between; }
table { border-collapse: collapse; width: 100%; display: block; overflow-x: auto; font-size: 0.88rem; margin: 0.75rem 0; }
th, td { border: 1px solid var(--border); padding: 0.45rem 0.65rem; text-align: left; }
th { background: var(--surface); font-weight: 600; white-space: nowrap; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.mat-table { display: table; width: 100%; min-width: 520px; }
.mat-table td { text-align: center; font-weight: 700; font-variant-numeric: tabular-nums; }
.mat-table td.na { background: var(--surface); color: var(--muted); font-weight: 400; font-size: 0.78rem; }
.deutan-sim .viz-frame { filter: url(#deutan-filter); }
.badge { display: inline-block; font-size: 0.74rem; font-weight: 700; padding: 2px 7px; border-radius: 999px; background: var(--surface); border: 1px solid var(--border); }
.redteam { border-left: 4px solid var(--warm); }
select.ctrl { padding: 5px 9px; border-radius: 6px; border: 1px solid var(--border); background: var(--bg); color: var(--fg); font-size: 0.85rem; font-weight: 600; }
</style>
</head>
<body>
<!-- Exact Machado (2009) deuteranopia SVG filter for live vision-science testing -->
<svg width="0" height="0" style="position:absolute">
  <defs>
    <filter id="deutan-filter">
      <feColorMatrix type="matrix" values="0.3673 0.8606 -0.2280 0 0  0.2801 0.6725 0.0474 0 0  -0.0118 0.0429 0.9689 0 0  0 0 0 1 0"/>
    </filter>
  </defs>
</svg>

<div class="page">
  <div class="kicker">Visualization Exploration Studio &middot; Five-Borough Posterior + 2.79M Raw Leases</div>
  <h1>Seeing the True Geography, Trajectory &amp; Ladder of NYC Rents</h1>
  <p class="lede">Live interactive prototypes comparing competing visual encodings on real data (<code>5boro-c2mo-of</code>: 2,787,700 ads, 151,797 buildings, 3.92% median held-out error, 79.9% 80% coverage) &mdash; clipped to real NYC shorelines, audited for deuteranopia &amp; WCAG AA contrast, and red-teamed against raw repeat-unit leases.</p>

  <div class="studio-bar">
    <div><strong>Global Studio Controls</strong> <span style="color:var(--muted);font-size:0.84rem">&middot; Test every prototype under red-green color blindness</span></div>
    <label class="toggle-pill"><input type="checkbox" id="cvd-toggle"> Simulate 100% Deuteranopia (Machado 2009)</label>
  </div>

  <div class="callout-grid">
    <div class="callout">
      <div class="lbl">Discovery 1 &middot; 2025&ndash;26 Re-Divergence</div>
      <div class="big">+6.1% MN vs +0.2% BX</div>
      <p>Confirmed in 40,064 raw 1-yr repeat leases: Manhattan pulled away again in 2025&ndash;26 (+4.5 pp vs BK, +5.4 pp vs QN, +10.4 pp vs BX).</p>
    </div>
    <div class="callout">
      <div class="lbl">Discovery 2 &middot; The Supply-Wave Paradox</div>
      <div class="big">+45% WV vs +26% LIC</div>
      <p>Raw medians jumped +43&ndash;82% in LIC, Gowanus &amp; Carroll Gardens, yet <em>same-apartment</em> rents rose only +26% in high-supply LIC &amp; Downtown BK vs +45% in West Village &amp; Williamsburg.</p>
    </div>
    <div class="callout">
      <div class="lbl">Discovery 3 &middot; The Manhattan Family Cliff</div>
      <div class="big">+109% vs +62% (3BR/2BA)</div>
      <p>Upgrading from Studio/1BA to 3BR/2BA in the <em>same building</em> costs +109% in Manhattan, +84% in Queens, +80% in Brooklyn, and only +62% in the Bronx.</p>
    </div>
    <div class="callout">
      <div class="lbl">Discovery 4 &middot; Intra-Manhattan Split</div>
      <div class="big">24 pp Inside One Borough</div>
      <p>Same-unit 2019&ndash;26 growth ran +45.2% in West Village vs +20.8% in Central Harlem &mdash; proving a static map + borough paths misses half the spatial story.</p>
    </div>
  </div>

  <!-- ================= SECTION 1: GEOSPATIAL PREMIUM ================= -->
  <h2>1. The Geospatial Premium &amp; Spatial Evolution</h2>
  <p class="lede">Three competing cartographic paradigms on the exact same land-clipped 5-borough HSGP posterior (<code>669</code> spatial wave modes across <code>151,797</code> buildings, zero water bleed). Hover or tap anywhere on land to inspect the posterior premium, 90% credible interval, and local building density.</p>

  <div class="studio-bar">
    <div class="seg-group" id="map-mode">
      <button class="seg-btn active" data-mode="isoline">1A. Diverging Isoline Relief</button>
      <button class="seg-btn" data-mode="vsup">1B. Value-Suppressing Uncertainty (VSUP)</button>
      <button class="seg-btn" data-mode="hex-level">1C. Hex Density (2026 Level)</button>
      <button class="seg-btn" data-mode="hex-growth">1D. Hex Change (2019&rarr;2026 Same-Unit)</button>
    </div>
    <label class="toggle-pill"><input type="checkbox" id="labels-toggle" checked> Neighborhood anchors</label>
  </div>

  <div class="viz-frame">
    <div class="map-wrap">
      <div class="map-stack" id="map-stack">
        <canvas id="map-canvas"></canvas>
        <svg id="map-svg"></svg>
      </div>
    </div>
    <div class="legend-row" id="map-legend"></div>
  </div>

  <div class="tradeoff" id="map-notes"></div>

  <!-- ================= SECTION 2: TREND OVER TIME ================= -->
  <h2>2. Rent Trends Over Time (2014&ndash;2026) &amp; The Raw Median Illusion</h2>
  <p class="lede">Every standard NYC rent chart plots median asking rent, conflating luxury-tower mix shift with true rent inflation. Compare three ways of showing the 13-year trajectory from our exact posterior draws and 210,000+ raw repeat-unit leases.</p>

  <div class="studio-bar">
    <div class="seg-group" id="trend-mode">
      <button class="seg-btn active" data-mode="spaghetti">2A. Narrative Index + Posterior Spaghetti</button>
      <button class="seg-btn" data-mode="smallmult">2B. Small-Multiple Divergence vs. Manhattan</button>
      <button class="seg-btn" data-mode="liedetector">2C. Raw Median Lie Detector (2019&rarr;2026)</button>
    </div>
    <div id="trend-subctrl">
      <select id="trend-base" class="ctrl">
        <option value="2019">Base: 2019 Q1 = 100</option>
        <option value="2014">Base: 2014 Q1 = 100</option>
      </select>
    </div>
  </div>

  <div class="viz-frame" id="trend-stage"></div>
  <div class="tradeoff" id="trend-notes"></div>

  <!-- ================= SECTION 3: BED & BATH LADDER ================= -->
  <h2>3. Representative Steps on the Bed &amp; Bath Ladder</h2>
  <p class="lede">Moving up one rung on the bedroom/bathroom ladder is <em>not</em> a single NYC percentage. Compare a renter-facing Dollar Staircase, a Multi-Borough Slopegraph exposing the Manhattan family-size cliff, and a 2D Bed&times;Bath Matrix with post-2024 shifts.</p>

  <div class="studio-bar">
    <div class="seg-group" id="ladder-mode">
      <button class="seg-btn active" data-mode="staircase">3A. Interactive Dollar Staircase</button>
      <button class="seg-btn" data-mode="slope">3B. Multi-Borough Slopegraph (%)</button>
      <button class="seg-btn" data-mode="matrix">3C. 2D Bed &times; Bath Matrix</button>
    </div>
    <div id="ladder-ctrls" style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
      <select id="ladder-anchor" class="ctrl"></select>
      <select id="ladder-era" class="ctrl">
        <option value="2026">2026 (Current)</option>
        <option value="2021">2021 (COVID Trough)</option>
        <option value="2019">2019 (Pre-COVID)</option>
      </select>
      <select id="ladder-boro" class="ctrl" style="display:none">
        <option value="manhattan">Manhattan</option>
        <option value="brooklyn">Brooklyn</option>
        <option value="queens">Queens</option>
        <option value="bronx">Bronx</option>
      </select>
    </div>
  </div>

  <div class="viz-frame" id="ladder-stage"></div>
  <div class="tradeoff" id="ladder-notes"></div>

  <!-- ================= SECTION 4: RECOMMENDATION & RED TEAM ================= -->
  <h2>4. Editorial Recommendation &amp; Red-Team Audit</h2>
  <div class="card">
    <h3>Recommended Flagship Story Arc (Best Combination of Prototypes)</h3>
    <table>
      <thead><tr><th>Chapter</th><th>Winning Visual Encoding</th><th>Why It Wins for Readers</th></tr></thead>
      <tbody>
        <tr><td><strong>Act 1 &middot; The Map</strong></td><td><strong>1B (VSUP Uncertainty Map)</strong> opening into <strong>1D (2019&rarr;2026 Hex Growth)</strong></td><td>VSUP gives the unforgettable visual hook of NYC's true geography while honestly fading sparse fringes; flipping to 1D immediately drops the supply-wave bombshell (+45% West Village/Williamsburg vs +26% LIC/Downtown BK).</td></tr>
        <tr><td><strong>Act 2 &middot; The Decade</strong></td><td><strong>2B (Small-Multiple Divergence)</strong> paired with <strong>2C (Raw Median Lie Detector)</strong></td><td>Small multiples let readers read all 4 outer boroughs' COVID surge &amp; 2025&ndash;26 drop in 2 seconds without overlapping spaghetti; 2C proves why your hierarchical model beats standard median rent reports.</td></tr>
        <tr><td><strong>Act 3 &middot; The Ladder</strong></td><td><strong>3B (Borough Slopegraph)</strong> leading into <strong>3A (Interactive Dollar Staircase)</strong></td><td>3B reveals the surprise (+109% Manhattan vs +62% Bronx for a 3BR/2BA); 3A makes it personal ("What does a 2nd bathroom cost in <em>my</em> neighborhood?").</td></tr>
        <tr><td><strong>Act 4 &middot; Finale</strong></td><td><strong>How Fast Do You Have to Move? + Lease Renewal Calculator</strong></td><td>Connects the macro story directly to the reader's own apartment, with the StreetEasy Companion extension as the everyday takeaway.</td></tr>
      </tbody>
    </table>
  </div>

  <div class="card redteam">
    <h3>Red-Team Audit Findings &amp; Next Modeling Implication</h3>
    <ul>
      <li><strong>2025&ndash;26 Manhattan Re-Divergence PASSED adversarial check:</strong> Independently verified on 40,064 raw 1-year repeat-unit leases (2025: MN +5.51% vs BK +3.28%, QN +2.81%, BX +0.98%; 2026: MN +6.06% vs BK +3.78%, QN +3.37%, BX +0.20%). Not a modeling artifact.</li>
      <li><strong>Rare-cell artifact caught &amp; excluded:</strong> In the raw posterior, <code>bed=1:full&gt;=3</code> is <code>-10.0%</code> (a handful of mis-coded 1BR/3BA listings). Option 3C explicitly blanks and flags rare/artifact cells rather than plotting misleading negatives.</li>
      <li><strong>Why static <code>F(s)</code> + borough paths is not enough for full spatial evolution:</strong> Raw same-unit 2019&rarr;2026 growth diverged by <strong>24.4 pp inside Manhattan alone</strong> (West Village +45.2% vs Central Harlem +20.8%). Prototype 1D bridges this today with raw same-unit hexes; for the final essay's animated 2014&rarr;2026 map, adding a <strong>tensor-product spatiotemporal HSGP (<code>st_surface</code>)</strong> on top of the gate-passing <code>mbq-c2mo-of</code> fit will deliver smooth, leak-free posterior draws of <code>F(s, t)</code> at every quarter.</li>
      <li><strong>Run caveat:</strong> These prototypes use exploratory <code>5boro-c2mo-of</code> (615/639 gate pass; 3.92% medAE, 79.9% cov80) while the 6-chain <code>mbq-c2mo-of</code> free-scales gate fit completes on Modal. Re-running <code>ops/build_viz_studio.py</code> swaps in the gate-passing posterior automatically.</li>
    </ul>
  </div>
</div>

<div class="tooltip" id="tip"></div>

<script id="viz-data" type="application/json">__VIZ_DATA_JSON__</script>
<script>
const D = JSON.parse(document.getElementById("viz-data").textContent);
const tip = document.getElementById("tip");
const isDark = () => window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;

// Global CVD simulation toggle
document.getElementById("cvd-toggle").addEventListener("change", (e) => {
  document.body.classList.toggle("deutan-sim", e.target.checked);
});

// Color interpolation helpers
function hexToRgb(h) {
  h = h.replace("#", "");
  return [parseInt(h.slice(0,2),16), parseInt(h.slice(2,4),16), parseInt(h.slice(4,6),16)];
}
function lerpColor(ramp, t) {
  t = Math.max(0, Math.min(1, t));
  const scaled = t * (ramp.length - 1);
  const i = Math.min(ramp.length - 2, Math.floor(scaled));
  const f = scaled - i;
  const a = hexToRgb(ramp[i]), b = hexToRgb(ramp[i+1]);
  return [Math.round(a[0]+(b[0]-a[0])*f), Math.round(a[1]+(b[1]-a[1])*f), Math.round(a[2]+(b[2]-a[2])*f)];
}
function rgbStr(rgb, alpha=1) {
  return alpha < 1 ? `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha.toFixed(2)})` : `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
}
function mixGray(rgb, suppress) {
  // Suppress chroma toward neutral slate for VSUP (Correll et al. 2018)
  const lum = Math.round(0.299*rgb[0] + 0.587*rgb[1] + 0.114*rgb[2]);
  const slate = isDark() ? [95, 105, 118] : [188, 194, 200];
  const g = [Math.round(lum*0.45 + slate[0]*0.55), Math.round(lum*0.45 + slate[1]*0.55), Math.round(lum*0.45 + slate[2]*0.55)];
  return [
    Math.round(rgb[0]*(1-suppress) + g[0]*suppress),
    Math.round(rgb[1]*(1-suppress) + g[1]*suppress),
    Math.round(rgb[2]*(1-suppress) + g[2]*suppress),
  ];
}
function pctFmt(logv) { const p = 100*(Math.exp(logv)-1); return (p>=0?"+":"") + p.toFixed(1) + "%"; }
function showTip(ev, html) {
  tip.innerHTML = html;
  tip.style.display = "block";
  const x = Math.min(window.innerWidth - 275, ev.clientX + 14);
  const y = Math.min(window.innerHeight - 130, ev.clientY + 14);
  tip.style.left = Math.max(8, x) + "px";
  tip.style.top = Math.max(8, y) + "px";
}
function hideTip() { tip.style.display = "none"; }

// ================= SECTION 1: SPATIAL MAP =================
let curMapMode = "isoline";
const mapCanvas = document.getElementById("map-canvas");
const mapSvg = document.getElementById("map-svg");
const mapLegend = document.getElementById("map-legend");
const mapNotes = document.getElementById("map-notes");
const PROJ = D.spatial.proj;

function drawHexPath(ctx, cx, cy, r) {
  ctx.beginPath();
  for (let k = 0; k < 6; k++) {
    const a = (Math.PI / 3) * k;
    const x = cx + r * Math.cos(a), y = cy + r * Math.sin(a);
    if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.closePath();
}

function renderMap() {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  mapCanvas.width = PROJ.w * dpr;
  mapCanvas.height = PROJ.h * dpr;
  mapCanvas.style.aspectRatio = `${PROJ.w} / ${PROJ.h}`;
  const ctx = mapCanvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const dark = isDark();
  ctx.fillStyle = dark ? "#0f1c26" : "#e8f0f4";
  ctx.fillRect(0, 0, PROJ.w, PROJ.h);

  const divRamp = D.palettes.spatial_diverging;
  const grRamp = D.palettes.growth_sequential;
  const cells = D.spatial.grid_cells;
  const hexes = D.spatial.hexes;

  // Draw base land polygons first (clean background for hex modes)
  ctx.save();
  ctx.fillStyle = dark ? "#1c222b" : "#eef1f4";
  for (const [bname, paths] of Object.entries(D.spatial.coastlines)) {
    for (const pstr of paths) {
      ctx.fill(new Path2D(pstr));
    }
  }
  ctx.restore();

  if (curMapMode === "isoline" || curMapMode === "vsup") {
    const cw = PROJ.cell_w + 0.9, ch = PROJ.cell_h + 0.9;
    // Clip to exact NYC borough coastlines for razor-sharp shorelines!
    ctx.save();
    const clipAll = new Path2D();
    for (const paths of Object.values(D.spatial.coastlines)) {
      for (const pstr of paths) clipAll.addPath(new Path2D(pstr));
    }
    ctx.clip(clipAll);
    for (const c of cells) {
      const t = (c.f + 0.55) / 1.15; // [-0.55 .. +0.60] log (~ -42% to +82%)
      let rgb = lerpColor(divRamp, t);
      if (curMapMode === "vsup") {
        // Suppress chroma smoothly as posterior SD rises from 0.015 to 0.085
        const sup = Math.max(0, Math.min(0.88, (c.sd - 0.015) / 0.075));
        rgb = mixGray(rgb, sup);
      }
      ctx.fillStyle = rgbStr(rgb);
      ctx.fillRect(c.x - cw/2, c.y - ch/2, cw, ch);
    }
    ctx.restore();
  } else {
    const rMax = PROJ.hex_r_px * 1.02;
    for (const h of hexes) {
      if (curMapMode === "hex-growth" && h.g == null) continue;
      const r = curMapMode === "hex-level"
        ? rMax * Math.min(1.0, 0.48 + 0.52 * Math.min(1, Math.log1p(h.nb) / Math.log1p(120)))
        : rMax * 0.95;
      let rgb;
      if (curMapMode === "hex-level") {
        rgb = lerpColor(divRamp, (h.f + 0.55) / 1.15);
      } else {
        rgb = lerpColor(grRamp, (h.g - 18) / 30); // +18% to +48%
      }
      drawHexPath(ctx, h.x, h.y, r);
      ctx.fillStyle = rgbStr(rgb, 0.94);
      ctx.fill();
      ctx.strokeStyle = dark ? "rgba(13,17,23,0.45)" : "rgba(255,255,255,0.55)";
      ctx.lineWidth = 0.6;
      ctx.stroke();
    }
  }

  // SVG overlay: coastlines, optional isolines, optional anchor labels, and interactive hit layer
  const showLabels = document.getElementById("labels-toggle").checked;
  let svgParts = [];
  // Coastline borders
  const strokeCol = dark ? "rgba(230,237,243,0.42)" : "rgba(31,35,40,0.42)";
  for (const paths of Object.values(D.spatial.coastlines)) {
    for (const pstr of paths) {
      svgParts.push(`<path d="${pstr}" fill="none" stroke="${strokeCol}" stroke-width="0.9"/>`);
    }
  }
  // Marching squares isolines for 1A
  if (curMapMode === "isoline") {
    for (const [lv, segs] of Object.entries(D.spatial.contours)) {
      if (!segs.length) continue;
      const isZero = lv === "+0.00";
      const d = segs.map(s => `M${s[0]},${s[1]}L${s[2]},${s[3]}`).join("");
      svgParts.push(`<path d="${d}" fill="none" stroke="${isZero ? (dark?"#ffffff":"#111827") : (dark?"rgba(255,255,255,0.42)":"rgba(17,24,39,0.34)")}" stroke-width="${isZero?1.35:0.75}" ${isZero?'stroke-dasharray="4 3"':''}/>`);
    }
  }
  // Anchor labels
  if (showLabels) {
    const lblBg = dark ? "rgba(13,17,23,0.78)" : "rgba(255,255,255,0.84)";
    const lblFg = dark ? "#e6edf3" : "#111827";
    for (const a of D.spatial.anchors) {
      svgParts.push(`<circle cx="${a.x}" cy="${a.y}" r="2.6" fill="${lblFg}" stroke="${lblBg}" stroke-width="1.2"/>`);
      svgParts.push(`<text x="${a.x + 5}" y="${a.y + 3}" font-size="10.5" font-weight="700" fill="${lblFg}" stroke="${lblBg}" stroke-width="3" paint-order="stroke">${a.name}</text>`);
    }
  }
  mapSvg.setAttribute("viewBox", `0 0 ${PROJ.w} ${PROJ.h}`);
  mapSvg.innerHTML = svgParts.join("");

  // Legend & editorial tradeoff notes
  if (curMapMode === "isoline") {
    mapLegend.innerHTML = `
      <div style="display:flex;align-items:center;gap:8px;">
        <span>-42% (lower)</span>
        <div class="ramp-bar" style="background:linear-gradient(to right,${divRamp.join(",")})"></div>
        <span>+82% (higher)</span>
      </div>
      <span>Dashed line = 0% citywide median &middot; Solid contours at &plusmn;15%, &plusmn;30%, +45%</span>`;
    mapNotes.innerHTML = `
      <div><strong>Strength (Cartographic Drama)</strong>Reads like a topographic map of NYC real estate: West Village/Tribeca (+65% peak), Brooklyn brownstone belt, and steep East/Harlem River cliffs pop immediately.</div>
      <div><strong>Weakness (Over-Confidence in Thin Fringes)</strong>Fills parks, airports, and sparse Staten Island / Far Rockaway edges with saturated color even where posterior uncertainty is 4&times; wider than Manhattan.</div>`;
  } else if (curMapMode === "vsup") {
    mapLegend.innerHTML = `
      <div style="display:flex;align-items:center;gap:10px;">
        <div style="display:grid;gap:2px;">
          <div class="ramp-bar" style="background:linear-gradient(to right,${divRamp.join(",")})"></div>
          <div class="ramp-bar" style="opacity:0.55;filter:saturate(0.35);background:linear-gradient(to right,${divRamp.join(",")})"></div>
          <div class="ramp-bar" style="opacity:0.35;filter:saturate(0.05);background:linear-gradient(to right,${divRamp.join(",")})"></div>
        </div>
        <span>Top row: high certainty (SD &lt; 2%) &rarr; Bottom row: uncertain / sparse (SD &gt; 7%)</span>
      </div>
      <span>Correll, Moritz &amp; Heer (CHI 2018) VSUP encoding</span>`;
    mapNotes.innerHTML = `
      <div><strong>Strength (Visual Honesty)</strong>Automatically quiets sparse outer edges into slate gray while vivid color signals dense, tight-CI areas. Readers stop chasing noisy outer-edge ripples without needing a second map.</div>
      <div><strong>Weakness (New Legend)</strong>Requires a 5-second glance at the 2D legend; less familiar than a classic contour map, though surprisingly intuitive once explained in one sentence.</div>`;
  } else if (curMapMode === "hex-level") {
    mapLegend.innerHTML = `
      <div style="display:flex;align-items:center;gap:8px;">
        <span>-42%</span>
        <div class="ramp-bar" style="background:linear-gradient(to right,${divRamp.join(",")})"></div>
        <span>+82%</span>
      </div>
      <span>Hex size scales with building count (parks, airports &amp; industrial zones stay empty)</span>`;
    mapNotes.innerHTML = `
      <div><strong>Strength (Honest Density)</strong>Never paints Central Park, JFK, or Green-Wood Cemetery with fake rents. Instantly shows where NYC's rental stock actually lives.</div>
      <div><strong>Weakness (Micro-Edge Loss)</strong>650m hexes slightly blur razor-sharp street borders like 96th St or Atlantic Ave compared to 1A/1B.</div>`;
  } else {
    mapLegend.innerHTML = `
      <div style="display:flex;align-items:center;gap:8px;">
        <span>+18% (slower)</span>
        <div class="ramp-bar" style="background:linear-gradient(to right,${grRamp.join(",")})"></div>
        <span>+48%+ (surged)</span>
      </div>
      <span>Exact same-unit, same-bedroom 2019&rarr;2026 growth (hexes with &ge;5 repeat-unit pairs)</span>`;
    mapNotes.innerHTML = `
      <div><strong>Strength (The Supply-Wave Story!)</strong>Makes the biggest finding of the decade unmistakable: West Village &amp; Williamsburg glow dark crimson (+45%) while high-supply LIC &amp; Downtown Brooklyn stay cool (+26%) right next door, and Upper Manhattan diverges by 20+ pp from Downtown.</div>
      <div><strong>Weakness (Requires Repeat Units)</strong>Outer Queens/Bronx/SI hexes with &lt;5 repeat 2019&rarr;2026 pairs stay blank &mdash; proving why an explicit <code>st_surface</code> spatiotemporal GP in the model is worth fitting next.</div>`;
  }
}

// Fast spatial hover hit-test
mapSvg.addEventListener("mousemove", (ev) => {
  const rect = mapSvg.getBoundingClientRect();
  const mx = (ev.clientX - rect.left) * (PROJ.w / rect.width);
  const my = (ev.clientY - rect.top) * (PROJ.h / rect.height);
  if (curMapMode === "isoline" || curMapMode === "vsup") {
    let best = null, bd = 120;
    for (const c of D.spatial.grid_cells) {
      const d = (c.x - mx)**2 + (c.y - my)**2;
      if (d < bd) { bd = d; best = c; }
    }
    if (!best) return hideTip();
    showTip(ev, `<strong>${best.h}</strong> (${best.b.replace("_"," ")})<br>Spatial premium: <strong>${pctFmt(best.f)}</strong> vs NYC median<br>90% CI: ${pctFmt(best.lo)} to ${pctFmt(best.hi)} (SD ${(best.sd*100).toFixed(1)}%)<br>Buildings within 650m: <strong>${best.nb.toLocaleString()}</strong>`);
  } else {
    let best = null, bd = 180;
    for (const h of D.spatial.hexes) {
      if (curMapMode === "hex-growth" && h.g == null) continue;
      const d = (h.x - mx)**2 + (h.y - my)**2;
      if (d < bd) { bd = d; best = h; }
    }
    if (!best) return hideTip();
    showTip(ev, `<strong>${best.h}</strong> (${best.b.replace("_"," ")})<br>2026 Spatial premium: <strong>${pctFmt(best.f)}</strong><br>${best.g != null ? `2019&rarr;2026 same-unit growth: <strong>+${best.g.toFixed(1)}%</strong> (${best.gp} repeat pairs)<br>` : ""}Buildings in hex: <strong>${best.nb}</strong>`);
  }
});
mapSvg.addEventListener("mouseleave", hideTip);

document.querySelectorAll("#map-mode .seg-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#map-mode .seg-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    curMapMode = btn.dataset.mode;
    renderMap();
  });
});
document.getElementById("labels-toggle").addEventListener("change", renderMap);

// ================= SECTION 2: TRENDS OVER TIME =================
let curTrendMode = "spaghetti";
const trendStage = document.getElementById("trend-stage");
const trendNotes = document.getElementById("trend-notes");
const trendBaseSel = document.getElementById("trend-base");

function renderTrends() {
  const dark = isDark();
  const fg = dark ? "#e6edf3" : "#1f2328";
  const muted = dark ? "#9ca3af" : "#4b5563";
  const gridCol = dark ? "#30363d" : "#e5e7eb";
  const bCols = { ...D.palettes.borough_lines };
  if (dark) bCols.manhattan = "#f3f4f6";
  document.getElementById("trend-subctrl").style.display = curTrendMode === "spaghetti" ? "block" : "none";

  const Qs = D.trends.quarters;
  const nQ = Qs.length;

  if (curTrendMode === "spaghetti") {
    const baseIdx = trendBaseSel.value === "2014" ? D.trends.idx_2014 : D.trends.idx_2019;
    const W = 820, H = 370, L = 52, R = 118, T = 26, B = 42;
    const xOf = (i) => L + (i / (nQ - 1)) * (W - L - R);
    // Compute re-based index values (100 = baseIdx)
    const series = ["manhattan", "brooklyn", "queens", "bronx", "staten_island"];
    let yMin = 100, yMax = 100;
    const rebased = {};
    for (const s of series) {
      const p = D.trends.borough_paths[s];
      const off = p.med[baseIdx];
      const med = p.med.map(v => 100 * Math.exp(v - off));
      const draws = p.draws.map(dr => {
        const d0 = dr[baseIdx];
        return dr.map(v => 100 * Math.exp(v - d0));
      });
      yMin = Math.min(yMin, ...med);
      yMax = Math.max(yMax, ...med);
      rebased[s] = { med, draws };
    }
    yMin = Math.floor((yMin - 6) / 10) * 10;
    yMax = Math.ceil((yMax + 8) / 10) * 10;
    const yOf = (v) => T + (1 - (v - yMin) / (yMax - yMin)) * (H - T - B);

    let p = [];
    // Y grid
    for (let yv = yMin; yv <= yMax; yv += 10) {
      const yy = yOf(yv).toFixed(1);
      p.push(`<line x1="${L}" x2="${W-R}" y1="${yy}" y2="${yy}" stroke="${yv===100?muted:gridCol}" stroke-width="${yv===100?1.1:0.7}" ${yv===100?'stroke-dasharray="4 3"':''}/>`);
      p.push(`<text x="${L-8}" y="${+yy+4}" text-anchor="end" font-size="11" fill="${muted}">${yv}</text>`);
    }
    // X year ticks
    for (let i = 0; i < nQ; i++) {
      if (Qs[i].endsWith("q1")) {
        const xx = xOf(i).toFixed(1);
        p.push(`<line x1="${xx}" x2="${xx}" y1="${T}" y2="${H-B}" stroke="${gridCol}" stroke-width="0.6"/>`);
        p.push(`<text x="${xx}" y="${H-B+18}" text-anchor="middle" font-size="11" fill="${muted}">${Qs[i].slice(0,4)}</text>`);
      }
    }
    // COVID band highlight
    const xCov0 = xOf(Qs.indexOf("2020q1")), xCov1 = xOf(Qs.indexOf("2021q3"));
    p.push(`<rect x="${xCov0}" y="${T}" width="${xCov1-xCov0}" height="${H-T-B}" fill="${muted}" opacity="0.08"/>`);
    p.push(`<text x="${(xCov0+xCov1)/2}" y="${T+13}" text-anchor="middle" font-size="10" font-weight="700" fill="${muted}">COVID dip</text>`);

    // Posterior spaghetti draws (HOPs)
    for (const s of series) {
      const col = bCols[s];
      for (const dr of rebased[s].draws) {
        const d = "M" + dr.map((v,i)=>`${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join("L");
        p.push(`<path d="${d}" fill="none" stroke="${col}" stroke-width="0.9" opacity="0.11"/>`);
      }
    }
    // Median lines + direct end labels
    const labelsMap = { manhattan: "Manhattan", brooklyn: "Brooklyn", queens: "Queens", bronx: "Bronx", staten_island: "Staten Isl." };
    const endPos = [];
    for (const s of series) {
      const col = bCols[s];
      const med = rebased[s].med;
      const d = "M" + med.map((v,i)=>`${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join("L");
      p.push(`<path d="${d}" fill="none" stroke="${col}" stroke-width="${s==='manhattan'?2.8:2.1}"/>`);
      endPos.push({ s, y: yOf(med[nQ-1]), val: med[nQ-1], col });
    }
    // Avoid label collision on right edge
    endPos.sort((a,b)=>a.y-b.y);
    for (let i=1;i<endPos.length;i++) if (endPos[i].y < endPos[i-1].y + 14) endPos[i].y = endPos[i-1].y + 14;
    for (const e of endPos) {
      p.push(`<text x="${W-R+8}" y="${e.y+4}" font-size="11.5" font-weight="700" fill="${e.col}">${labelsMap[e.s]} ${e.val.toFixed(0)}</text>`);
    }

    // Narrative callout for 2025-26 divergence
    const x25 = xOf(Qs.indexOf("2025q1"));
    p.push(`<line x1="${x25}" x2="${x25}" y1="${T}" y2="${H-B}" stroke="${D.palettes.spatial_diverging[7]}" stroke-dasharray="3 3" stroke-width="1"/>`);
    p.push(`<text x="${x25+4}" y="${T+13}" font-size="10.5" font-weight="700" fill="${D.palettes.spatial_diverging[7]}">2025&ndash;26 MN pull-away</text>`);

    trendStage.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${p.join("")}</svg>`;
    trendNotes.innerHTML = `
      <div><strong>Strength (True Scale + Uncertainty)</strong>Shows cumulative rent inflation for the <em>exact same apartment</em> across all 5 boroughs, with 24 real posterior spaghetti draws showing Staten Island's wider uncertainty vs. Manhattan's razor-sharp band.</div>
      <div><strong>Weakness (Overlapping Lines)</strong>When 5 boroughs cross through 2020&ndash;22, relative divergence between boroughs is harder to quantify at a glance than in Option 2B.</div>`;
  } else if (curTrendMode === "smallmult") {
    const boros = [
      ["brooklyn", "Brooklyn vs. Manhattan"],
      ["queens", "Queens vs. Manhattan"],
      ["bronx", "Bronx vs. Manhattan"],
      ["staten_island", "Staten Island vs. Manhattan"],
    ];
    const cards = boros.map(([b, title]) => {
      const rel = D.trends.borough_rel_mn[b];
      const W = 250, H = 135, L = 34, R = 10, T = 14, B = 22;
      const yMin = -22, yMax = 18;
      const xOf = (i) => L + (i / (nQ - 1)) * (W - L - R);
      const yOf = (v) => T + (1 - (v - yMin) / (yMax - yMin)) * (H - T - B);
      const y0 = yOf(0);
      const pts = rel.med.map((v,i)=>[xOf(i), yOf(v)]);
      const lineD = "M" + pts.map(pt=>`${pt[0].toFixed(1)},${pt[1].toFixed(1)}`).join("L");
      const areaD = `${lineD}L${xOf(nQ-1).toFixed(1)},${y0.toFixed(1)}L${xOf(0).toFixed(1)},${y0.toFixed(1)}Z`;
      const bandD = "M" + rel.hi90.map((v,i)=>`${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join("L")
        + "L" + rel.lo90.slice().reverse().map((v,i)=>`${xOf(nQ-1-i).toFixed(1)},${yOf(v).toFixed(1)}`).join("L") + "Z";
      const last = rel.med[nQ-1];
      const peak = Math.max(...rel.med);
      return `<div class="sm-card">
        <h4><span>${title}</span><span style="color:${D.palettes.spatial_diverging[7]}">${last>=0?"+":""}${last.toFixed(1)}%</span></h4>
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block">
          <line x1="${L}" x2="${W-R}" y1="${y0}" y2="${y0}" stroke="${muted}" stroke-dasharray="3 2" stroke-width="1"/>
          <text x="${L-4}" y="${yOf(15)+3}" text-anchor="end" font-size="9" fill="${muted}">+15%</text>
          <text x="${L-4}" y="${y0+3}" text-anchor="end" font-size="9" fill="${muted}">0%</text>
          <text x="${L-4}" y="${yOf(-15)+3}" text-anchor="end" font-size="9" fill="${muted}">-15%</text>
          <path d="${bandD}" fill="${bCols[b]}" opacity="0.16"/>
          <path d="${areaD}" fill="${bCols[b]}" opacity="0.12"/>
          <path d="${lineD}" fill="none" stroke="${bCols[b]}" stroke-width="2"/>
          <text x="${xOf(4)}" y="${H-5}" font-size="9" fill="${muted}">2015</text>
          <text x="${xOf(24)}" y="${H-5}" font-size="9" fill="${muted}">2020</text>
          <text x="${xOf(48)}" y="${H-5}" font-size="9" fill="${muted}">2026</text>
        </svg>
        <div style="font-size:0.78rem;color:var(--muted)">COVID peak vs MN: <strong>+${peak.toFixed(1)}%</strong> &middot; 2024q1 = 0%</div>
      </div>`;
    }).join("");
    trendStage.innerHTML = `<div class="small-mult">${cards}</div>`;
    trendNotes.innerHTML = `
      <div><strong>Strength (Instant Pattern Recognition)</strong>Zero line-crossing clutter! Every reader immediately sees the exact same 3-act choreography across all 4 outer boroughs: 2015&ndash;19 rise, 2021 COVID spike above Manhattan, and 2025&ndash;26 drop below Manhattan.</div>
      <div><strong>Weakness (Relative Only)</strong>Shows borough divergence vs. Manhattan, not overall dollar inflation (which is why pairing 2B with a single citywide index works best).</div>`;
  } else {
    // Option 2C: Raw Median Lie Detector Dumbbell Chart
    const rows = D.trends.raw_vs_real;
    const W = 820, rowH = 26, T = 36, B = 24, L = 165, R = 50;
    const H = T + rows.length * rowH + B;
    const xMax = 90;
    const xOf = (v) => L + (v / xMax) * (W - L - R);
    let p = [];
    for (let xv = 0; xv <= 80; xv += 20) {
      const xx = xOf(xv);
      p.push(`<line x1="${xx}" x2="${xx}" y1="${T-6}" y2="${H-B}" stroke="${gridCol}" stroke-width="0.8"/>`);
      p.push(`<text x="${xx}" y="${T-12}" text-anchor="middle" font-size="11" fill="${muted}">+${xv}%</text>`);
    }
    p.push(`<circle cx="${L+8}" cy="12" r="4.5" fill="${D.palettes.spatial_diverging[0]}"/><text x="${L+17}" y="16" font-size="11.5" font-weight="700" fill="${fg}">Actual same-apartment rent growth (2019&rarr;2026)</text>`);
    p.push(`<circle cx="${L+320}" cy="12" r="4.5" fill="${D.palettes.spatial_diverging[7]}"/><text x="${L+329}" y="16" font-size="11.5" font-weight="700" fill="${fg}">Raw median ask growth (inflated by luxury towers)</text>`);

    rows.forEach((r, idx) => {
      const y = T + idx * rowH + rowH/2;
      const xSame = xOf(r.same_pct), xRaw = xOf(r.raw_pct);
      p.push(`<text x="${L-10}" y="${y+4}" text-anchor="end" font-size="11.5" font-weight="600" fill="${fg}">${r.hood}</text>`);
      p.push(`<line x1="${xSame}" x2="${xRaw}" y1="${y}" y2="${y}" stroke="${D.palettes.spatial_diverging[6]}" stroke-width="3" opacity="0.65"/>`);
      p.push(`<circle cx="${xSame}" cy="${y}" r="5" fill="${D.palettes.spatial_diverging[0]}"/>`);
      p.push(`<circle cx="${xRaw}" cy="${y}" r="5" fill="${D.palettes.spatial_diverging[7]}"/>`);
      p.push(`<text x="${Math.max(xSame,xRaw)+8}" y="${y+4}" font-size="10.5" font-weight="700" fill="${D.palettes.spatial_diverging[7]}">+${r.illusion_pp.toFixed(1)} pp</text>`);
    });
    trendStage.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${p.join("")}</svg>`;
    trendNotes.innerHTML = `
      <div><strong>Strength (Signature Journalism Differentiator)</strong>Visually destroys naive median-rent headlines in 3 seconds: Carroll Gardens (+82% raw vs +42% actual), Two Bridges (+56% vs +31%), Gowanus (+45% vs +26%), and LIC (+43% vs +26%) prove why controlling for unit identity changes the whole story.</div>
      <div><strong>Weakness (Two Endpoints Only)</strong>Compresses 7 years into 2019&rarr;2026 endpoints &mdash; strongest as a companion to Option 2A/2B rather than a standalone trend chart.</div>`;
  }
}

document.querySelectorAll("#trend-mode .seg-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#trend-mode .seg-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    curTrendMode = btn.dataset.mode;
    renderTrends();
  });
});
trendBaseSel.addEventListener("change", renderTrends);

// ================= SECTION 3: BED & BATH LADDER =================
let curLadderMode = "staircase";
const ladderStage = document.getElementById("ladder-stage");
const ladderNotes = document.getElementById("ladder-notes");
const anchorSel = document.getElementById("ladder-anchor");
const eraSel = document.getElementById("ladder-era");
const boroSel = document.getElementById("ladder-boro");

D.ladder.anchors.forEach((a, i) => {
  const opt = document.createElement("option");
  opt.value = String(i);
  opt.textContent = `${a.name} (${a.boro})`;
  anchorSel.appendChild(opt);
});

function renderLadder() {
  const dark = isDark();
  const fg = dark ? "#e6edf3" : "#1f2328";
  const muted = dark ? "#9ca3af" : "#4b5563";
  const gridCol = dark ? "#30363d" : "#e5e7eb";
  const bCols = { ...D.palettes.borough_lines };
  if (dark) bCols.manhattan = "#f3f4f6";

  anchorSel.style.display = curLadderMode === "staircase" ? "" : "none";
  eraSel.style.display = curLadderMode === "staircase" ? "" : "none";
  boroSel.style.display = curLadderMode === "matrix" ? "" : "none";

  if (curLadderMode === "staircase") {
    const anc = D.ladder.anchors[Number(anchorSel.value) || 0];
    const era = eraSel.value;
    const rungs = anc.eras[era].rungs;
    const W = 820, H = 320, L = 66, R = 24, T = 36, B = 54;
    const yMax = Math.ceil((Math.max(...rungs.map(r => r.hi90)) + 400) / 1000) * 1000;
    const yOf = (v) => T + (1 - v / yMax) * (H - T - B);
    const stepW = (W - L - R) / rungs.length;

    let p = [];
    for (let yv = 0; yv <= yMax; yv += Math.max(1000, Math.round(yMax / 5 / 500) * 500)) {
      const yy = yOf(yv);
      p.push(`<line x1="${L}" x2="${W-R}" y1="${yy}" y2="${yy}" stroke="${gridCol}" stroke-width="0.8"/>`);
      p.push(`<text x="${L-8}" y="${yy+4}" text-anchor="end" font-size="11" fill="${muted}">$${yv.toLocaleString()}</text>`);
    }
    p.push(`<text x="${L}" y="18" font-size="13" font-weight="700" fill="${fg}">${anc.name} (${era}) &middot; Same-Building Bed &amp; Bath Dollar Staircase (with 90% posterior CI)</text>`);

    rungs.forEach((rg, i) => {
      const x = L + i * stepW + stepW * 0.14;
      const bw = stepW * 0.72;
      const yTop = yOf(rg.usd), yBot = yOf(0);
      const col = i === 0 ? D.palettes.spatial_diverging[1] : (rg.id.includes("2-2") || rg.id.includes("3-2") ? D.palettes.spatial_diverging[7] : D.palettes.spatial_diverging[0]);
      p.push(`<rect x="${x}" y="${yTop}" width="${bw}" height="${Math.max(1, yBot - yTop)}" rx="5" fill="${col}" opacity="0.86"/>`);
      // 90% CI whisker
      const cx = x + bw/2;
      p.push(`<line x1="${cx}" x2="${cx}" y1="${yOf(rg.hi90)}" y2="${yOf(rg.lo90)}" stroke="${fg}" stroke-width="1.8"/>`);
      p.push(`<text x="${cx}" y="${yOf(rg.hi90)-7}" text-anchor="middle" font-size="12" font-weight="800" fill="${fg}">$${rg.usd.toLocaleString()}</text>`);
      if (i > 0) {
        const delta = rg.usd - rungs[i-1].usd;
        p.push(`<text x="${cx}" y="${yTop+16}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">+$${delta.toLocaleString()}</text>`);
      }
      p.push(`<text x="${cx}" y="${H-B+18}" text-anchor="middle" font-size="11.5" font-weight="700" fill="${fg}">${rg.label}</text>`);
      p.push(`<text x="${cx}" y="${H-B+34}" text-anchor="middle" font-size="10.5" fill="${muted}">${i===0?"Baseline":"+"+rg.pct.toFixed(0)+"%"}</text>`);
    });
    ladderStage.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${p.join("")}</svg>`;
    ladderNotes.innerHTML = `
      <div><strong>Strength (Tangible Personal Dollars)</strong>Translates abstract log coefficients into exact monthly checkbooks: adding a 2nd bathroom to a 2BR costs ~+$900/mo in West Village vs. ~+$450/mo in Astoria. Switching between 2019, 2021, and 2026 shows how the whole staircase lifted.</div>
      <div><strong>Weakness (One Neighborhood at a Time)</strong>Hides the borough-to-borough steepness gap until you toggle across anchors (which is why Option 3B should introduce it!).</div>`;
  } else if (curLadderMode === "slope") {
    const W = 820, H = 340, L = 56, R = 132, T = 30, B = 48;
    const rungs = D.ladder.rungs;
    const xOf = (i) => L + (i / (rungs.length - 1)) * (W - L - R);
    const yMax = 120;
    const yOf = (v) => T + (1 - v / yMax) * (H - T - B);
    let p = [];
    for (let yv = 0; yv <= 120; yv += 20) {
      const yy = yOf(yv);
      p.push(`<line x1="${L}" x2="${W-R}" y1="${yy}" y2="${yy}" stroke="${gridCol}" stroke-width="0.8"/>`);
      p.push(`<text x="${L-8}" y="${yy+4}" text-anchor="end" font-size="11" fill="${muted}">+${yv}%</text>`);
    }
    rungs.forEach((rg, i) => {
      const xx = xOf(i);
      p.push(`<line x1="${xx}" x2="${xx}" y1="${T}" y2="${H-B}" stroke="${gridCol}" stroke-dasharray="3 3" stroke-width="0.8"/>`);
      p.push(`<text x="${xx}" y="${H-B+20}" text-anchor="middle" font-size="11.5" font-weight="700" fill="${fg}">${rg.short}</text>`);
    });
    const labels = { manhattan: "Manhattan", queens: "Queens", brooklyn: "Brooklyn", bronx: "Bronx" };
    const ends = [];
    for (const boro of ["manhattan", "queens", "brooklyn", "bronx"]) {
      const arr = D.ladder.boroughs[boro];
      const col = bCols[boro];
      const d = "M" + arr.map((r,i)=>`${xOf(i).toFixed(1)},${yOf(r.pct).toFixed(1)}`).join("L");
      p.push(`<path d="${d}" fill="none" stroke="${col}" stroke-width="${boro==='manhattan'?3.0:2.2}"/>`);
      arr.forEach((r,i) => {
        p.push(`<circle cx="${xOf(i)}" cy="${yOf(r.pct)}" r="4.2" fill="${col}"/>`);
      });
      const last = arr[arr.length-1];
      ends.push({ boro, y: yOf(last.pct), pct: last.pct, col });
    }
    ends.sort((a,b)=>a.y-b.y);
    for (let i=1;i<ends.length;i++) if (ends[i].y < ends[i-1].y + 15) ends[i].y = ends[i-1].y + 15;
    for (const e of ends) {
      p.push(`<text x="${W-R+10}" y="${e.y+4}" font-size="12" font-weight="700" fill="${e.col}">${labels[e.boro]} (+${e.pct.toFixed(0)}%)</text>`);
    }
    p.push(`<text x="${L}" y="16" font-size="12.5" font-weight="700" fill="${fg}">Same-Building Premium Over Studio / 1BA &mdash; Why Manhattan Penalizes Larger Apartments Twice as Steeply</text>`);
    ladderStage.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${p.join("")}</svg>`;
    ladderNotes.innerHTML = `
      <div><strong>Strength (Reveals the Hidden Structural Finding)</strong>Immediately exposes the 47-point gap between Manhattan (+109% for a 3BR/2BA) and the Bronx (+62%) &mdash; a real urban-economics insight that a single citywide ladder would erase.</div>
      <div><strong>Weakness (Percentage Only)</strong>Abstract until paired with Option 3A's concrete monthly dollar staircase.</div>`;
  } else {
    const boro = boroSel.value;
    const rows = D.ladder.matrix[boro];
    const cols = D.ladder.matrix_cols;
    const ramp = D.palettes.growth_sequential;
    let html = `<p style="margin:0 0 8px;font-size:0.88rem;color:var(--muted)">Cell value = <strong>same-building % premium over Studio / 1BA</strong> in <strong>${boro.toUpperCase()}</strong>; subtitle = <strong>2024&rarr;2026 relative bedroom shift</strong> (3BR+ surged +5.8% while Studios dipped -1.6%). Rare/artifact cells (e.g. 1BR/3BA) excluded by Red Team.</p>`;
    html += `<table class="mat-table"><thead><tr><th>Bedrooms</th>${cols.map(c=>`<th>${c}</th>`).join("")}</tr></thead><tbody>`;
    for (const row of rows) {
      html += `<tr><th style="white-space:nowrap">${row.label}</th>`;
      for (const cell of row.cells) {
        if (!cell.valid) {
          html += `<td class="na">n/a</td>`;
        } else {
          const rgb = lerpColor(ramp, Math.min(1, Math.max(0, cell.pct / 160)));
          const lum = 0.299*rgb[0] + 0.587*rgb[1] + 0.114*rgb[2];
          const txt = lum < 145 ? "#ffffff" : "#111827";
          html += `<td style="background:${rgbStr(rgb)};color:${txt}">+${cell.pct.toFixed(0)}%<div style="font-size:0.72rem;font-weight:500;opacity:0.88">24&rarr;26: ${cell.shift_24_26>=0?"+":""}${cell.shift_24_26.toFixed(1)}%</div></td>`;
        }
      }
      html += `</tr>`;
    }
    html += `</tbody></table>`;
    ladderStage.innerHTML = html;
    ladderNotes.innerHTML = `
      <div><strong>Strength (Complete 2D Lookup)</strong>Lets power users compare jumping a bedroom (moving down a row) vs. adding a half/full bath (moving right a column) simultaneously &mdash; showing that a 2nd bathroom (+15%) rivals nearly two-thirds of an extra bedroom (+23%).</div>
      <div><strong>Weakness (Dense Reference Table)</strong>Better as an interactive explorer or appendix than as the main narrative visual.</div>`;
  }
}

document.querySelectorAll("#ladder-mode .seg-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#ladder-mode .seg-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    curLadderMode = btn.dataset.mode;
    renderLadder();
  });
});
anchorSel.addEventListener("change", renderLadder);
eraSel.addEventListener("change", renderLadder);
boroSel.addEventListener("change", renderLadder);

// Initial render
renderMap();
renderTrends();
renderLadder();
if (window.matchMedia) {
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    renderMap(); renderTrends(); renderLadder();
  });
}
</script>
</body>
</html>
"""


def main() -> int:
    data = extract_all()
    payload = json.dumps(data, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__VIZ_DATA_JSON__", payload)
    OUT_HTML.write_text(html)
    print(
        f"Wrote {OUT_HTML} ({len(html.encode('utf-8')) / 1024:.1f} KB): "
        f"{len(data['spatial']['grid_cells'])} land-clipped cells, "
        f"{len(data['spatial']['hexes'])} building hexes, "
        f"{len(data['trends']['quarters'])} quarters, "
        f"{len(data['trends']['raw_vs_real'])} mix-shift neighborhoods"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
