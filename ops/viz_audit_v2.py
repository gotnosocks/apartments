#!/usr/bin/env python3
"""Independent outside judge for NYC Rents Visualization Studio v2
(`docs/notes/viz-studio-v2-2026-11-30.html`).

Verifies 12 objective gates across perceptual color science, cartographic integrity,
posterior numerical fidelity, real-data Price-Static sampling, and engineering hygiene.

Usage:
    PYTHONPATH=frontier/src /data1/apartments/venvs/sim-recovery/bin/python ops/viz_audit_v2.py
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from ops.viz_audit import (
    BOROUGHS_JSON,
    RUN_DIR,
    contrast_ratio,
    linear_srgb_to_oklab,
    oklab_dist,
    simulate_deuteranopia,
    srgb_to_linear,
    hex_to_srgb,
)

STUDIO_V2 = Path("docs/notes/viz-studio-v2-2026-11-30.html")


def extract_v2_data(html: str) -> dict[str, Any]:
    m = re.search(
        r'<script id="viz-data" type="application/json">\s*(\{.*?\})\s*</script>',
        html,
        re.DOTALL,
    )
    if not m:
        raise ValueError("Missing <script id='viz-data'> JSON")
    return json.loads(m.group(1))


def audit_v2(html_path: Path = STUDIO_V2) -> dict[str, Any]:
    html = html_path.read_text()
    data = extract_v2_data(html)
    results: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append({"check": name, "pass": bool(ok), "detail": detail})

    # 1-3. Engineering hygiene
    ext_refs = re.findall(r'(?:src|href)=["\']https?://', html, re.IGNORECASE)
    record(
        "self_contained_no_external_assets",
        len(ext_refs) == 0,
        f"{len(ext_refs)} external refs",
    )
    size_kb = len(html.encode("utf-8")) / 1024.0
    record(
        "bundle_size_under_1800kb",
        size_kb < 1800.0,
        f"{size_kb:.1f} KB (limit 1800 KB)",
    )
    record("mobile_viewport_meta", 'name="viewport"' in html, "viewport meta present")

    # 4-7. Perceptual vision & accessibility (NO ambiguous white band; monotonic lightness!)
    pal = data["palettes"]
    seq = pal["spatial_sequential"]
    oklabs = [
        linear_srgb_to_oklab(tuple(srgb_to_linear(c) for c in hex_to_srgb(h)))  # type: ignore[arg-type]
        for h in seq
    ]
    Ls = [o[0] for o in oklabs]
    Cs = [math.hypot(o[1], o[2]) for o in oklabs]
    monotonic = all(Ls[i + 1] > Ls[i] + 0.03 for i in range(len(Ls) - 1))
    white_dead = any(L > 0.90 and C < 0.04 for L, C in zip(Ls, Cs))
    record(
        "sequential_ramp_zero_white_monotonic_L",
        monotonic and not white_dead,
        f"L={[round(x, 2) for x in Ls]}, monotonic={monotonic}, white_dead_zone={white_dead}",
    )

    o_lo = linear_srgb_to_oklab(simulate_deuteranopia(seq[0]))
    o_mid = linear_srgb_to_oklab(simulate_deuteranopia(seq[len(seq) // 2]))
    o_hi = linear_srgb_to_oklab(simulate_deuteranopia(seq[-1]))
    d_full = oklab_dist(o_lo, o_hi)
    d_lm = oklab_dist(o_lo, o_mid)
    d_mh = oklab_dist(o_mid, o_hi)
    record(
        "deuteranopia_sequential_separation",
        d_full >= 0.45 and d_lm >= 0.20 and d_mh >= 0.20,
        f"deutan OKLab dE full={d_full:.3f}, lo-mid={d_lm:.3f}, mid-hi={d_mh:.3f}",
    )

    boro_cols = list(pal["borough_lines"].items())
    min_de = 999.0
    worst_p = ""
    for i in range(len(boro_cols)):
        for j in range(i + 1, len(boro_cols)):
            o1 = linear_srgb_to_oklab(simulate_deuteranopia(boro_cols[i][1]))
            o2 = linear_srgb_to_oklab(simulate_deuteranopia(boro_cols[j][1]))
            d = oklab_dist(o1, o2)
            if d < min_de:
                min_de, worst_p = d, f"{boro_cols[i][0]}/{boro_cols[j][0]}"
    record(
        "deuteranopia_borough_palette",
        min_de >= 0.08,
        f"min pairwise deutan OKLab dE={min_de:.3f} ({worst_p}, target >= 0.08)",
    )

    wcag_fails = [
        f"{k}={contrast_ratio(v['fg'], v['bg']):.2f}"
        for k, v in pal["text_contrast"].items()
        if contrast_ratio(v["fg"], v["bg"]) < 4.5
    ]
    record(
        "wcag_aa_text_contrast",
        len(wcag_fails) == 0,
        "all text/bg pairs >= 4.5:1" if not wcag_fails else f"fails: {wcag_fails}",
    )

    # 8-9. Numerical fidelity vs raw posterior.npz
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

    znames = ("manhattan", "bronx", "brooklyn", "queens", "staten_island")
    max_boro_err = max(
        abs(
            float((100.0 * np.expm1(level[..., k] - level[..., 0])).mean())
            - float(data["summary"]["borough_vs_manhattan_pct"][zn]["mean"])
        )
        for k, zn in enumerate(znames[1:], start=1)
    )
    record(
        "fidelity_borough_levels",
        max_boro_err <= 0.15,
        f"max diff={max_boro_err:.3f} pp",
    )

    def truth_cell(boro: str, beds: int, fb: int, hb: int) -> float:
        tot = np.zeros(beta.shape[0])
        for b in range(1, beds + 1):
            tot += beta[:, imap[f"bed>={b}"]]
        for fbi in range(2, fb + 1):
            col = f"bed={beds}:full>={fbi}"
            if col in imap:
                tot += beta[:, imap[col]]
        if hb >= 1:
            tot += beta[:, imap["half>=1"]]
        if boro != "manhattan" and beds >= 1:
            bgrp = "3br+" if beds >= 3 else f"{beds}br"
            lcol = f"level:{boro}:{bgrp}"
            if lcol in imap:
                tot += beta[:, imap[lcol]]
        return float((100.0 * np.expm1(tot)).mean())

    max_lerr = 0.0
    for boro in ("manhattan", "brooklyn", "queens", "bronx"):
        for cell in data["staircase"]["cells"][boro]:
            if not cell["valid"]:
                continue
            t = truth_cell(boro, cell["beds"], cell["full_baths"], cell["half_baths"])
            max_lerr = max(max_lerr, abs(t - float(cell["pct"])))
    record(
        "fidelity_bed_bath_staircase",
        max_lerr <= 0.20,
        f"max diff across all valid 3D cells={max_lerr:.3f} pp",
    )

    # 10. Price-Static real-data bundle verification ($5,000 budget!)
    ds = res_json["dataset"]
    con = duckdb.connect()
    wv_raw_n = con.execute(
        f"""
        SELECT count(*) FROM read_parquet('{ds}/rows.parquet')
        WHERE neighbourhood = 'West Village' AND extract(year FROM price_at)::INT >= 2025
          AND latest_ask BETWEEN 4600 AND 5400
        """
    ).fetchone()[0]
    p5k = data["price_static"]["budgets"]["5000"]
    wv_entry = next((x for x in p5k if x["hood"] == "West Village"), None)
    wv_ok = (
        wv_entry is not None
        and abs(wv_entry["total_n"] - wv_raw_n) <= 5
        and len(wv_entry["bundles"]) >= 2
    )
    record(
        "fidelity_price_static_bundles",
        wv_ok,
        f"West Village $5k n={wv_entry['total_n'] if wv_entry else None} vs raw {wv_raw_n}, bundles={len(wv_entry['bundles']) if wv_entry else 0}",
    )

    # 11. Cartographic honesty: Central Park interior (40.782, -73.965) has 0 buildings / masked out!
    grid = data["spatial"]["lookup_grid"]
    # Find grid cell closest to Central Park center (40.782, -73.965)
    cp_lon, cp_lat = -73.965, 40.782
    i_lon = int(round((cp_lon - grid["lon0"]) / grid["dlon"]))
    i_lat = int(round((cp_lat - grid["lat0"]) / grid["dlat"]))
    cp_val = grid["cells"].get(f"{i_lat},{i_lon}")
    record(
        "cartographic_park_empty_honesty",
        cp_val is None or cp_val[3] == 0,
        f"Central Park center cell={cp_val} (masked/0 buildings as expected)",
    )

    # 12. Metric projection check
    proj = data["spatial"]["proj"]
    true_cos = math.cos(math.radians(proj["lat0"]))
    got_cos = proj["px_per_lon"] / proj["px_per_lat"]
    err_pct = 100.0 * abs(got_cos - true_cos) / true_cos
    record(
        "cartographic_metric_projection",
        err_pct <= 1.0,
        f"ratio={got_cos:.4f} vs cos({proj['lat0']})={true_cos:.4f} (err={err_pct:.2f}%)",
    )

    return {
        "all_pass": all(r["pass"] for r in results),
        "passed": sum(r["pass"] for r in results),
        "total": len(results),
        "checks": results,
    }


def main() -> int:
    rep = audit_v2()
    print(f"NYC Rents Studio v2 Audit: {rep['passed']}/{rep['total']} checks passed")
    print("=" * 74)
    for c in rep["checks"]:
        tag = "PASS" if c["pass"] else "FAIL"
        print(f"  [{tag}] {c['check']:<38} {c['detail']}")
    return 0 if rep["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
