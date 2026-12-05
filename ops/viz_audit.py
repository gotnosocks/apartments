#!/usr/bin/env python3
"""Independent outside judge for the NYC Rents Visualization Exploration Studio.

Audits `docs/notes/viz-exploration-2026-11-30.html` across four objective dimensions:
  1. Numerical fidelity against raw `posterior.npz` draws & `rows.parquet` (<0.2 pp).
  2. Perceptual vision & accessibility (WCAG 2.1 >= 4.5:1 contrast + Machado 2009
     100% deuteranopia simulation + OKLab perceptual distance).
  3. Cartographic integrity (0% water bleed outside real NYC borough shorelines,
     true metric projection aspect ratio within 2%).
  4. Engineering hygiene (100% self-contained HTML, mobile viewport, <1.5 MB bundle).

Usage:
    PYTHONPATH=frontier/src /data1/apartments/venvs/sim-recovery/bin/python ops/viz_audit.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

STUDIO_HTML = Path("docs/notes/viz-exploration-2026-11-30.html")
BOROUGHS_JSON = Path(
    "/data1/apartments/external/building-parks/20261022-ec936683/boroughs.json"
)
RUN_DIR = Path(
    "/data1/apartments/frontier/runs/drift-building-phase-unitkn-ablate-b0-onefit-bdd967e4-5boro-c2mo-of"
)


# ------------------------------------------------------------------ Color science
def hex_to_srgb(h: str) -> tuple[float, float, float]:
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c: float) -> float:
    c = max(0.0, min(1.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1 / 2.4)) - 0.055


def rel_luminance(hex_color: str) -> float:
    r, g, b = (srgb_to_linear(c) for c in hex_to_srgb(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(fg: str, bg: str) -> float:
    l1, l2 = rel_luminance(fg), rel_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


# Machado et al. (2009) severity=1.0 deuteranopia simulation in linear sRGB.
_DEUTAN_MAT = np.array(
    [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ],
    dtype=float,
)


def simulate_deuteranopia(hex_color: str) -> tuple[float, float, float]:
    lin = np.array([srgb_to_linear(c) for c in hex_to_srgb(hex_color)])
    sim = np.clip(_DEUTAN_MAT @ lin, 0.0, 1.0)
    return tuple(float(v) for v in sim)  # type: ignore[return-value]


def linear_srgb_to_oklab(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    r, g, b = rgb
    l_ = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_ = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_ = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l3, m3, s3 = math.cbrt(l_), math.cbrt(m_), math.cbrt(s_)
    L = 0.2104542553 * l3 + 0.7936177850 * m3 - 0.0040720468 * s3
    a = 1.9779984951 * l3 - 2.4285922050 * m3 + 0.4505937099 * s3
    b_ = 0.0259040371 * l3 + 0.7827717662 * m3 - 0.8086757660 * s3
    return (L, a, b_)


def oklab_dist(c1: tuple[float, float, float], c2: tuple[float, float, float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(c1, c2)))


# ------------------------------------------------------------------ Geometry helper
def point_in_multipolygon(lon: float, lat: float, multipoly: list) -> bool:
    for poly in multipoly:
        # Outer ring must contain point; holes must not.
        if not _point_in_ring(lon, lat, poly[0]):
            continue
        in_hole = any(_point_in_ring(lon, lat, hole) for hole in poly[1:])
        if not in_hole:
            return True
    return False


def _point_in_ring(x: float, y: float, ring: list) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-18) + xi
        ):
            inside = not inside
        j = i
    return inside


# ------------------------------------------------------------------ Audit checks
def extract_viz_data(html: str) -> dict[str, Any]:
    m = re.search(
        r'<script id="viz-data" type="application/json">\s*(\{.*?\})\s*</script>',
        html,
        re.DOTALL,
    )
    if not m:
        raise ValueError("Could not find embedded <script id='viz-data'> JSON")
    return json.loads(m.group(1))


def audit_studio(html_path: Path = STUDIO_HTML) -> dict[str, Any]:
    html = html_path.read_text()
    data = extract_viz_data(html)
    results: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str):
        results.append({"check": name, "pass": bool(ok), "detail": detail})

    # 1. Self-containment, size, mobile viewport
    ext_refs = re.findall(r'(?:src|href)=["\']https?://', html, re.IGNORECASE)
    record(
        "self_contained_no_external_assets",
        len(ext_refs) == 0,
        f"{len(ext_refs)} external src/href references",
    )
    size_kb = len(html.encode("utf-8")) / 1024.0
    record(
        "bundle_size_under_1500kb",
        size_kb < 1500.0,
        f"{size_kb:.1f} KB (limit 1500 KB)",
    )
    record(
        "mobile_viewport_meta",
        'name="viewport"' in html,
        "viewport meta tag present" if 'name="viewport"' in html else "missing",
    )

    # 2. Numerical fidelity against raw posterior.npz
    z = np.load(RUN_DIR / "posterior.npz")
    res_json = json.loads((RUN_DIR / "result.json").read_text())
    level = z["kept/zone_level"]
    beta = z["kept/beta"].reshape(-1, z["kept/beta"].shape[-1])
    bnames = [
        k[5:-1]
        for k in res_json["diagnostics"]["per_quantity"]
        if k.startswith("beta[")
    ]
    imap = {n: i for i, n in enumerate(bnames)}

    # Check borough vs Manhattan %
    znames = ("manhattan", "bronx", "brooklyn", "queens", "staten_island")
    max_boro_err = 0.0
    for k, zn in enumerate(znames[1:], start=1):
        truth_pct = float((100.0 * np.expm1(level[..., k] - level[..., 0])).mean())
        got_pct = float(data["summary"]["borough_vs_manhattan_pct"][zn]["mean"])
        max_boro_err = max(max_boro_err, abs(truth_pct - got_pct))
    record(
        "fidelity_borough_levels",
        max_boro_err <= 0.15,
        f"max abs diff vs posterior.npz = {max_boro_err:.3f} pp (target <= 0.15 pp)",
    )

    # Check Bed x Bath ladder (Manhattan Studio->3BR/2BA and Bronx Studio->3BR/2BA)
    def truth_rung(boro: str, beds: int, full_baths: int, half: int = 0) -> float:
        total = np.zeros(beta.shape[0])
        for b in range(1, beds + 1):
            total += beta[:, imap[f"bed>={b}"]]
        for fb in range(2, full_baths + 1):
            col = f"bed={beds}:full>={fb}"
            if col in imap:
                total += beta[:, imap[col]]
        if half >= 1:
            total += beta[:, imap["half>=1"]]
        if boro != "manhattan" and beds >= 1:
            bgrp = "3br+" if beds >= 3 else f"{beds}br"
            lcol = f"level:{boro}:{bgrp}"
            if lcol in imap:
                total += beta[:, imap[lcol]]
        return float((100.0 * np.expm1(total)).mean())

    max_ladder_err = 0.0
    for boro in ("manhattan", "brooklyn", "queens", "bronx"):
        for rung in data["ladder"]["boroughs"][boro]:
            t_val = truth_rung(
                boro, rung["beds"], rung["full_baths"], rung.get("half_baths", 0)
            )
            max_ladder_err = max(max_ladder_err, abs(t_val - float(rung["pct"])))
    record(
        "fidelity_bed_bath_ladder",
        max_ladder_err <= 0.20,
        f"max abs diff across 24 boro x rung cells = {max_ladder_err:.3f} pp (target <= 0.20 pp)",
    )

    # 3. Perceptual vision & WCAG accessibility checks
    pal = data["palettes"]
    wcag_fails = []
    for label, pair in pal["text_contrast"].items():
        cr = contrast_ratio(pair["fg"], pair["bg"])
        if cr < 4.5:
            wcag_fails.append(f"{label}={cr:.2f}")
    record(
        "wcag_aa_text_contrast",
        len(wcag_fails) == 0,
        "all text/bg pairs >= 4.5:1"
        if not wcag_fails
        else f"fails: {', '.join(wcag_fails)}",
    )

    # Check categorical borough palette under 100% deuteranopia!
    boro_cols = list(pal["borough_lines"].items())
    min_deutan_de = 999.0
    worst_pair = ""
    for i in range(len(boro_cols)):
        for j in range(i + 1, len(boro_cols)):
            n1, c1 = boro_cols[i]
            n2, c2 = boro_cols[j]
            o1 = linear_srgb_to_oklab(simulate_deuteranopia(c1))
            o2 = linear_srgb_to_oklab(simulate_deuteranopia(c2))
            d = oklab_dist(o1, o2)
            if d < min_deutan_de:
                min_deutan_de = d
                worst_pair = f"{n1}/{n2}"
    record(
        "deuteranopia_borough_palette",
        min_deutan_de >= 0.06,
        f"min pairwise OKLab dE under 100% deuteranopia = {min_deutan_de:.3f} ({worst_pair}, target >= 0.06)",
    )

    # Check diverging spatial ramp under 100% deuteranopia (endpoints cleanly separated!)
    div = pal["spatial_diverging"]
    o_lo = linear_srgb_to_oklab(simulate_deuteranopia(div[0]))
    o_mid = linear_srgb_to_oklab(simulate_deuteranopia(div[len(div) // 2]))
    o_hi = linear_srgb_to_oklab(simulate_deuteranopia(div[-1]))
    d_end = oklab_dist(o_lo, o_hi)
    d_lo_mid = oklab_dist(o_lo, o_mid)
    d_hi_mid = oklab_dist(o_hi, o_mid)
    record(
        "deuteranopia_spatial_diverging",
        d_end >= 0.25 and d_lo_mid >= 0.15 and d_hi_mid >= 0.15,
        f"deutan OKLab dE endpoints={d_end:.3f}, lo-mid={d_lo_mid:.3f}, hi-mid={d_hi_mid:.3f}",
    )

    # 4. Cartographic integrity (0% water bleed outside boroughs.json + projection aspect ratio)
    bjson = json.loads(BOROUGHS_JSON.read_text())
    boro_idx_map = {
        "bronx": 0,
        "brooklyn": 1,
        "manhattan": 2,
        "queens": 3,
        "staten_island": 4,
    }
    cells = data["spatial"]["grid_cells"]
    outside = 0
    for c in cells:
        bi = boro_idx_map[c["b"]]
        if not point_in_multipolygon(c["lon"], c["lat"], bjson[bi]["coordinates"]):
            outside += 1
    bleed_pct = 100.0 * outside / max(len(cells), 1)
    record(
        "cartographic_zero_water_bleed",
        outside == 0 and len(cells) >= 1500,
        f"{outside}/{len(cells)} cells outside NYC shorelines ({bleed_pct:.2f}%)",
    )

    proj = data["spatial"]["proj"]
    # True metric aspect ratio at lat 40.71: km_per_lon / km_per_lat = cos(40.71 deg) = 0.7580
    true_cos = math.cos(math.radians(proj["lat0"]))
    got_cos = proj["px_per_lon"] / proj["px_per_lat"]
    aspect_err_pct = 100.0 * abs(got_cos - true_cos) / true_cos
    record(
        "cartographic_metric_projection",
        aspect_err_pct <= 2.0,
        f"projection ratio={got_cos:.4f} vs true cos({proj['lat0']:.2f})={true_cos:.4f} (err={aspect_err_pct:.2f}%)",
    )

    all_pass = all(r["pass"] for r in results)
    return {
        "all_pass": all_pass,
        "passed": sum(r["pass"] for r in results),
        "total": len(results),
        "checks": results,
    }


def main() -> int:
    report = audit_studio()
    print(
        f"NYC Rents Visualization Audit: {report['passed']}/{report['total']} checks passed"
    )
    print("=" * 72)
    for chk in report["checks"]:
        tag = "PASS" if chk["pass"] else "FAIL"
        print(f"  [{tag}] {chk['check']:<34} {chk['detail']}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
