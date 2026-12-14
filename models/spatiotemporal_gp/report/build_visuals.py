"""Generate crisp, theme-aware inline HTML visualizations of the fitted ST3 Spatiotemporal GP."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_JSON_DIR = ROOT / "docs/notes/spatiotemporal-location-premium-2026-12-13"
OUT_DIR = OUT_JSON_DIR


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _rgb_hex(r: float, g: float, b: float) -> str:
    return f"#{int(round(max(0, min(255, r)))):02x}{int(round(max(0, min(255, g)))):02x}{int(round(max(0, min(255, b)))):02x}"


def diverging_color(val: float, vmin: float, vmax: float) -> str:
    """Perceptually clear cool-blue -> neutral-slate -> warm-amber/crimson diverging ramp."""
    # Map negative to [-1, 0] and positive to [0, 1] independently if asymmetric
    if val >= 0:
        t = min(1.0, val / max(vmax, 1e-6))
        # Neutral slate-light (#9ca3af) -> amber (#f59e0b) -> coral-red (#dc2626)
        stops = [
            (0.0, (148, 163, 184)),
            (0.45, (245, 158, 11)),
            (0.80, (234, 88, 12)),
            (1.0, (220, 38, 38)),
        ]
    else:
        t = min(1.0, (-val) / max(-vmin, 1e-6))
        # Neutral slate (#9ca3af) -> sky (#38bdf8) -> royal blue (#2563eb) -> indigo (#1d4ed8)
        stops = [
            (0.0, (148, 163, 184)),
            (0.40, (56, 189, 248)),
            (0.75, (37, 99, 235)),
            (1.0, (29, 78, 216)),
        ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = (t - t0) / max(t1 - t0, 1e-9)
            return _rgb_hex(
                _lerp(c0[0], c1[0], u), _lerp(c0[1], c1[1], u), _lerp(c0[2], c1[2], u)
            )
    c = stops[-1][1]
    return _rgb_hex(c[0], c[1], c[2])


def static_gp_color(val: float, vmin: float = -26.0, vmax: float = 55.0) -> str:
    """Clean sequential-diverging ramp for static GP surface (-26% to +55% vs NYC average)."""
    t = max(0.0, min(1.0, (val - vmin) / (vmax - vmin)))
    stops = [
        (0.00, (30, 58, 138)),  # deep indigo-blue (-26%)
        (0.25, (14, 116, 144)),  # teal (-6%)
        (0.45, (16, 185, 129)),  # emerald (+10%)
        (0.70, (245, 158, 11)),  # amber (+31%)
        (0.88, (234, 88, 12)),  # orange (+45%)
        (1.00, (220, 38, 38)),  # crimson (+55%+)
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = (t - t0) / max(t1 - t0, 1e-9)
            return _rgb_hex(
                _lerp(c0[0], c1[0], u), _lerp(c0[1], c1[1], u), _lerp(c0[2], c1[2], u)
            )
    c = stops[-1][1]
    return _rgb_hex(c[0], c[1], c[2])


def build_maps_html(data: dict) -> str:
    cells = data["atlas_cells"]
    vd = {row["layer"]: row for row in data["variance_decomposition"]["layers"]}
    hyp = data["hyperparameters"]["prior_group_precisions"]

    lon_min, lon_max = -74.042, -73.742
    lat_min, lat_max = 40.575, 40.875
    cos_lat = math.cos(math.radians(40.73))
    w_svg, h_svg = 310.0, 290.0
    pad = 8.0

    # Exact aspect-preserving projection
    dx_deg = (lon_max - lon_min) * cos_lat
    dy_deg = lat_max - lat_min
    scale = min((w_svg - 2 * pad) / dx_deg, (h_svg - 2 * pad) / dy_deg)
    ox = (w_svg - dx_deg * scale) * 0.5
    oy = (h_svg - dy_deg * scale) * 0.5

    def proj(lon: float, lat: float) -> tuple[float, float]:
        x = ox + (lon - lon_min) * cos_lat * scale
        y = oy + (lat_max - lat) * scale
        return x, y

    # ~450m cell size in SVG pixels (1 deg lat ~ 111.1 km)
    cell_px = max(3.6, (0.45 / 111.1) * scale * 1.08)

    # Filter cells in bounds
    vis_cells = [
        c
        for c in cells
        if lon_min <= c["lon"] <= lon_max and lat_min <= c["lat"] <= lat_max
    ]

    # Subtle geographic landmark anchors (computed from iconic_hood_trajectories)
    hood_xy = {
        h["hood"]: (h["lon"], h["lat"]) for h in data["iconic_hood_trajectories"]
    }
    landmarks = [
        ("WV", "West Village", -15, 3),
        ("Mid", "Midtown", -16, -4),
        ("UES", "Upper East Side", -12, -5),
        ("Har", "Central Harlem", -15, -3),
        ("Wbg", "Williamsburg", 6, 3),
        ("Bed-S", "Bedford-Stuyvesant", 6, 4),
        ("LIC", "Long Island City", 5, 9),
        ("Ast", "Astoria", 7, -6),
        ("Flu", "Flushing", -4, -6),
        ("BR", "Bay Ridge", -10, 8),
    ]

    gp_stat_share_top = vd["Static Continuous Spatial GP (500-knot Matérn-3/2)"][
        "variance_share_pct"
    ]
    is_pure_top = str(data.get("variant", "")).startswith("GP")
    map_a_note = (
        f"{gp_stat_share_top:.1f}% of total rent var · 0 discrete hood/boro×t dummies"
        if is_pure_top
        else f"{gp_stat_share_top:.1f}% of total rent var (22× discrete hood REs)"
    )

    panels = [
        {
            "id": "map_static",
            "kicker": "A · Static Continuous GP (Zero Hood Dummies)",
            "title": "500-Knot Matérn-3/2 Surface f_static(x, y)",
            "field": "gp_stat_pct",
            "sd_field": "gp_stat_sd",
            "mode": "static",
            "vmin": -26.0,
            "vmax": 55.0,
            "ticks": ["-25%", "0%", "+25%", "+55%"],
            "note": map_a_note,
        },
        {
            "id": "map_covid",
            "kicker": "B · Dynamic ST-GP · COVID Shock",
            "title": "ΔS(x, y, t): 2019 → 2020.8 Trough",
            "field": "d_covid_pct",
            "sd_field": "d_covid_sd",
            "mode": "div",
            "vmin": -14.0,
            "vmax": 14.0,
            "ticks": ["-14%", "-7%", "0%", "+7%", "+14%"],
            "note": "Midtown/HK −15% to −16%; outer rings +5% to +10%",
        },
        {
            "id": "map_wfh",
            "kicker": "C · Dynamic ST-GP · WFH Wave",
            "title": "ΔS(x, y, t): 2019 → 2023.5 Rebound",
            "field": "d_19_23_pct",
            "sd_field": "d_19_23_sd",
            "mode": "div",
            "vmin": -10.0,
            "vmax": 10.0,
            "ticks": ["-10%", "-5%", "0%", "+5%", "+10%"],
            "note": "Williamsburg (+12%) & Greenpoint (+10%) surge",
        },
        {
            "id": "map_ren",
            "kicker": "D · Dynamic ST-GP · Prime MN Return",
            "title": "ΔS(x, y, t): 2023.5 → 2026.5 Latest",
            "field": "d_23_26_pct",
            "sd_field": "d_23_26_sd",
            "mode": "div",
            "vmin": -10.0,
            "vmax": 10.0,
            "ticks": ["-10%", "-5%", "0%", "+5%", "+10%"],
            "note": "UWS/UES/WV +8% to +10%; LIC & Harlem cool",
        },
    ]

    map_cards_html = []
    for p in panels:
        rects = []
        for c in vis_cells:
            v = float(c[p["field"]])
            sd = float(c[p["sd_field"]])
            cx, cy = proj(c["lon"], c["lat"])
            col = (
                static_gp_color(v, p["vmin"], p["vmax"])
                if p["mode"] == "static"
                else diverging_color(v, p["vmin"], p["vmax"])
            )
            sign = "+" if v >= 0 else ""
            tip = f"{c['hood']} ({c['boro']}): {sign}{v:.1f}% ± {sd:.1f}%"
            rects.append(
                f'<rect x="{cx - cell_px / 2:.1f}" y="{cy - cell_px / 2:.1f}" '
                f'width="{cell_px:.1f}" height="{cell_px:.1f}" rx="1.1" fill="{col}" '
                f'data-tip="{tip}"/>'
            )

        lm_svg = []
        for abbr, hname, dx, dy in landmarks:
            if hname not in hood_xy:
                continue
            lx, ly = proj(*hood_xy[hname])
            lm_svg.append(
                f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="2.0" fill="var(--foreground)" stroke="var(--card)" stroke-width="1"/>'
                f'<text x="{lx + dx:.1f}" y="{ly + dy:.1f}" class="lm-lbl">{abbr}</text>'
            )

        # Build crisp gradient bar
        if p["mode"] == "static":
            grad_css = "linear-gradient(90deg, #1e3a8a 0%, #0e7490 25%, #10b981 45%, #f59e0b 70%, #ea580c 88%, #dc2626 100%)"
        else:
            grad_css = "linear-gradient(90deg, #1d4ed8 0%, #38bdf8 30%, #94a3b8 50%, #f59e0b 72%, #dc2626 100%)"

        ticks_html = "".join(f"<span>{t}</span>" for t in p["ticks"])
        map_cards_html.append(f"""
        <div class="map-card">
          <div class="mc-kicker">{p["kicker"]}</div>
          <div class="mc-title">{p["title"]}</div>
          <div class="svg-box">
            <svg class="nyc-map" viewBox="0 0 {w_svg:.0f} {h_svg:.0f}" height="{h_svg:.0f}" role="img" aria-label="{p["title"]}">
              <g class="cells">{"".join(rects)}</g>
              <g class="landmarks">{"".join(lm_svg)}</g>
            </svg>
          </div>
          <div class="cbar-wrap">
            <div class="cbar" style="background:{grad_css};"></div>
            <div class="cbar-ticks mono">{ticks_html}</div>
          </div>
          <div class="mc-note">{p["note"]}</div>
        </div>
        """)

    gp_stat_share = vd["Static Continuous Spatial GP (500-knot Matérn-3/2)"][
        "variance_share_pct"
    ]
    gp_stat_sd = (
        vd["Static Continuous Spatial GP (500-knot Matérn-3/2)"]["sd_log"] * 100
    )
    is_pure = str(data.get("variant", "")).startswith("GP")
    if is_pure:
        lm_share = vd.get("East River Landmass Mean Constants (2 cols)", {}).get(
            "variance_share_pct", 0.0
        )
        fast_sd = hyp["gp_fast"]["implied_sd"] * 100
        slow_sd = hyp["gp_slow"]["implied_sd"] * 100
        seas_sd = hyp["gp_seas_h1"]["implied_sd"] * 100
        kpi_html = f"""
    <div class="kpi">
      <div class="kpi-lbl">Static Matérn-3/2 GP</div>
      <div class="kpi-val mono" style="color:var(--chart-2);">{gp_stat_share:.1f}% <span style="font-size:11px;font-weight:500;">var</span></div>
      <div class="kpi-sub">SD = {gp_stat_sd:.1f}% · 500 knots · 0 hood REs</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Discrete Hoods / Boro×t</div>
      <div class="kpi-val mono">0 <span style="font-size:11px;font-weight:500;">cols</span></div>
      <div class="kpi-sub">Only 2 water-barrier island means ({lm_share:.1f}% var)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Macro-Fast ST-GP (RW1)</div>
      <div class="kpi-val mono" style="color:var(--chart-1);">{fast_sd:.2f}%</div>
      <div class="kpi-sub">SD / √yr · Q_S⊗Q_T · ℓ=2.2–3.0 km</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Meso-Slow + Seas GP</div>
      <div class="kpi-val mono" style="color:var(--chart-3);">{slow_sd:.2f}% / {seas_sd:.2f}%</div>
      <div class="kpi-sub">Slow 0.45–1.1 km RW1 · Spatial Fourier</div>
    </div>"""
        page_title = (
            f"100% Pure Continuous Spatiotemporal GP Over NYC ({data['variant']})"
        )
    else:
        hood_share = vd["Static Discrete Neighborhood REs (190 Hoods)"][
            "variance_share_pct"
        ]
        hood_sd = vd["Static Discrete Neighborhood REs (190 Hoods)"]["sd_log"] * 100
        fast_sd_mn = hyp["st_fast_mn"]["implied_sd"] * 100
        fast_sd_bk = hyp["st_fast_bkqn"]["implied_sd"] * 100
        slow_sd_mn = hyp["st_slow_mn"]["implied_sd"] * 100
        slow_sd_bk = hyp["st_slow_bkqn"]["implied_sd"] * 100
        kpi_html = f"""
    <div class="kpi">
      <div class="kpi-lbl">Static Matérn-3/2 GP</div>
      <div class="kpi-val mono" style="color:var(--chart-2);">{gp_stat_share:.1f}% <span style="font-size:11px;font-weight:500;">var</span></div>
      <div class="kpi-sub">SD = {gp_stat_sd:.1f}% log-rent (500 knots)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Discrete 190 Hood REs</div>
      <div class="kpi-val mono">{hood_share:.2f}% <span style="font-size:11px;font-weight:500;">var</span></div>
      <div class="kpi-sub">SD = {hood_sd:.1f}% (22× smaller than GP)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Macro-Fast ST-GP</div>
      <div class="kpi-val mono" style="color:var(--chart-1);">{fast_sd_mn:.1f}–{fast_sd_bk:.1f}%</div>
      <div class="kpi-sub">SD / √yr · ℓ=2.2–3.0 km · 3–6 mo RW1</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Meso-Slow ST-GP</div>
      <div class="kpi-val mono" style="color:var(--chart-3);">{slow_sd_mn:.1f}–{slow_sd_bk:.1f}%</div>
      <div class="kpi-sub">SD / √yr · 0.45–1.1 km · 2-yr RW1</div>
    </div>"""
        page_title = f"Fitted Continuous Spatiotemporal GP Over NYC ({data['variant']})"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{page_title}</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0;
    background: transparent;
    color: var(--foreground);
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    font-size: 13px;
    line-height: 1.4;
  }}
  .wrap {{ width: 100%; display: flex; flex-direction: column; gap: 12px; position: relative; }}
  .mono {{ font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace); }}

  .stat-strip {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius, 10px);
    padding: 12px 14px;
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
  }}
  @media (max-width: 560px) {{ .stat-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .kpi {{ display: flex; flex-direction: column; gap: 2px; }}
  .kpi-lbl {{ font-size: 10px; font-weight: 650; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted-foreground); }}
  .kpi-val {{ font-size: 15px; font-weight: 750; color: var(--foreground); }}
  .kpi-sub {{ font-size: 10px; color: var(--muted-foreground); }}

  .map-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }}
  @media (max-width: 580px) {{ .map-grid {{ grid-template-columns: 1fr; }} }}

  .map-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius, 10px);
    padding: 12px 13px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .mc-kicker {{ font-size: 9.8px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--chart-1); }}
  .mc-title {{ font-size: 12.5px; font-weight: 650; color: var(--foreground); }}
  .svg-box {{
    background: var(--background);
    border: 1px solid var(--border);
    border-radius: calc(var(--radius, 10px) - 3px);
    padding: 4px;
    overflow: hidden;
  }}
  svg.nyc-map {{ width: 100%; height: auto; display: block; }}
  .cells rect {{ cursor: crosshair; transition: opacity 0.1s; }}
  .cells rect:hover {{ stroke: var(--foreground); stroke-width: 1.1; }}
  .lm-lbl {{
    font-size: 8.5px;
    font-weight: 750;
    fill: var(--foreground);
    paint-order: stroke;
    stroke: var(--card);
    stroke-width: 2.6px;
    stroke-linejoin: round;
    pointer-events: none;
  }}
  .cbar-wrap {{ display: flex; flex-direction: column; gap: 2px; margin-top: 2px; }}
  .cbar {{ height: 7px; border-radius: 4px; width: 100%; }}
  .cbar-ticks {{ display: flex; justify-content: space-between; font-size: 9.5px; color: var(--muted-foreground); }}
  .mc-note {{ font-size: 10.5px; color: var(--muted-foreground); }}

  #tooltip {{
    position: fixed;
    pointer-events: none;
    background: var(--popover, var(--card));
    color: var(--popover-foreground, var(--foreground));
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11px;
    font-weight: 600;
    box-shadow: 0 4px 12px rgba(0,0,0,0.22);
    opacity: 0;
    transition: opacity 0.08s;
    z-index: 99;
    white-space: nowrap;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="stat-strip">{kpi_html}
  </div>

  <div class="map-grid">
    {"".join(map_cards_html)}
  </div>
</div>
<div id="tooltip" class="mono"></div>
<script>
  const tip = document.getElementById('tooltip');
  document.querySelectorAll('.cells rect').forEach(el => {{
    el.addEventListener('mouseenter', e => {{
      tip.textContent = el.getAttribute('data-tip');
      tip.style.opacity = '1';
    }});
    el.addEventListener('mousemove', e => {{
      tip.style.left = Math.min(window.innerWidth - 230, e.clientX + 12) + 'px';
      tip.style.top = Math.max(8, e.clientY - 28) + 'px';
    }});
    el.addEventListener('mouseleave', () => {{ tip.style.opacity = '0'; }});
  }});
</script>
</body>
</html>
"""


def build_hovmoller_and_trajectories_html(data: dict) -> str:
    q_labels = data["quarter_labels"]  # 52 quarters: 2014Q1..2026Q4
    T = len(q_labels)

    def render_hovmoller(
        tr_key: str,
        kicker: str,
        title: str,
        short_names: dict[str, str],
        vmin: float,
        vmax: float,
    ) -> str:
        tr = data["transects"][tr_key]
        grid = tr["gp_st_chg19_grid_pct"]  # (T=52, G)
        sd_grid = tr["gp_st_chg19_sd_grid_pct"]
        G = len(grid[0])
        wps = tr["waypoints"]

        # Layout
        ml, mr, mt, mb = 78.0, 10.0, 14.0, 24.0
        pw, ph = 248.0, 198.0
        w_tot, h_tot = ml + pw + mr, mt + ph + mb
        cw = pw / T
        ch = ph / G

        rects = []
        # Plot y from bottom (idx=0) to top (idx=G-1) so South->North goes UP!
        for t in range(T):
            x = ml + t * cw
            for g in range(G):
                v = grid[t][g]
                sd = sd_grid[t][g]
                y = mt + (G - 1 - g) * ch
                col = diverging_color(v, vmin, vmax)
                sign = "+" if v >= 0 else ""
                tip = f"{q_labels[t]} · {tr['dist_km'][g]:.1f} km: {sign}{v:.1f}% ± {sd:.1f}%"
                rects.append(
                    f'<rect x="{x:.2f}" y="{y:.2f}" width="{cw + 0.35:.2f}" height="{ch + 0.35:.2f}" '
                    f'fill="{col}" data-tip="{tip}"/>'
                )

        # Vertical milestone lines: 2019Q1 (20), 2020Q4 (27), 2023Q2 (37)
        vlines = []
        for q_i, lbl in [(20, "19"), (27, "COVID"), (37, "23")]:
            vx = ml + (q_i + 0.5) * cw
            vlines.append(
                f'<line x1="{vx:.1f}" y1="{mt:.1f}" x2="{vx:.1f}" y2="{mt + ph:.1f}" '
                f'stroke="var(--foreground)" stroke-width="0.9" stroke-dasharray="2.5,2" opacity="0.65"/>'
            )
            if lbl == "COVID":
                vlines.append(
                    f'<text x="{vx:.1f}" y="{mt - 3:.1f}" text-anchor="middle" font-size="8" font-weight="700" fill="var(--foreground)">COVID</text>'
                )

        # Y-axis waypoint labels
        ylabels = []
        for wp in wps:
            gy = mt + (G - 1 - wp["idx"] + 0.5) * ch
            nm = short_names.get(wp["label"], wp["label"])
            ylabels.append(
                f'<line x1="{ml - 3:.1f}" y1="{gy:.1f}" x2="{ml:.1f}" y2="{gy:.1f}" stroke="var(--muted-foreground)" stroke-width="0.9"/>'
                f'<text x="{ml - 5:.1f}" y="{gy + 3:.1f}" text-anchor="end" font-size="8.7" font-weight="600" fill="var(--foreground)">{nm}</text>'
            )

        # X-axis year ticks (every 2 years: 2014..2026)
        xlabels = []
        for yr in range(2014, 2027, 2):
            qi = (yr - 2014) * 4
            tx = ml + (qi + 0.5) * cw
            xlabels.append(
                f'<text x="{tx:.1f}" y="{mt + ph + 14:.1f}" text-anchor="middle" font-size="8.7" class="mono" fill="var(--muted-foreground)">{yr}</text>'
            )

        return f"""
        <div class="subcard">
          <div class="sc-kicker">{kicker}</div>
          <div class="sc-title">{title}</div>
          <svg class="hov-svg" viewBox="0 0 {w_tot:.0f} {h_tot:.0f}" height="{h_tot:.0f}" role="img" aria-label="{title}">
            <g class="hov-cells">{"".join(rects)}</g>
            <rect x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="none" stroke="var(--border)" stroke-width="1"/>
            {"".join(vlines)}
            {"".join(ylabels)}
            {"".join(xlabels)}
          </svg>
        </div>
        """

    hov_mn = render_hovmoller(
        "manhattan_spine",
        "Space × Time GP Wave · Manhattan (16.3 km S → N)",
        "Pure ST-GP f_fast + f_slow (vs 2019Q1)",
        {
            "Financial District": "FiDi",
            "West Village": "W. Village",
            "Chelsea": "Chelsea",
            "Midtown": "Midtown",
            "Upper East Side": "UES",
            "Central Harlem": "Harlem",
            "Washington Heights": "Wash Hts",
        },
        vmin=-10.0,
        vmax=10.0,
    )
    hov_bk = render_hovmoller(
        "bk_qn_waterfront",
        "Space × Time GP Wave · BK/QN Arc (10.9 km SW → NE)",
        "Pure ST-GP f_fast + f_slow (vs 2019Q1)",
        {
            "Brooklyn Heights": "Bk Hts",
            "DUMBO": "DUMBO",
            "Williamsburg": "W'msburg",
            "Greenpoint": "Greenpt",
            "Long Island City": "LIC",
            "Astoria": "Astoria",
        },
        vmin=-10.0,
        vmax=12.0,
    )

    # Bottom: Quarterly trajectories with 95% credible bands (total continuous ST shift in ST3)
    hmap = {h["hood"]: h for h in data["iconic_hood_trajectories"]}

    def render_traj_panel(
        kicker: str,
        title: str,
        series_spec: list[tuple[str, str, str]],
        ymin: float,
        ymax: float,
    ) -> str:
        ml, mr, mt, mb = 36.0, 12.0, 12.0, 22.0
        pw, ph = 286.0, 174.0
        w_tot, h_tot = ml + pw + mr, mt + ph + mb

        def sx(q: int) -> float:
            return ml + (q / (T - 1)) * pw

        def sy(v: float) -> float:
            return mt + (1.0 - (v - ymin) / (ymax - ymin)) * ph

        # Grid lines at clean multiples of 5%
        grid_svg = []
        for yv in [-15, -10, -5, 0, 5, 10, 15]:
            if yv < ymin - 0.1 or yv > ymax + 0.1:
                continue
            yy = sy(yv)
            is_zero = yv == 0
            lbl_y = "0%" if is_zero else f"{yv:+d}%"
            grid_svg.append(
                f'<line x1="{ml:.1f}" y1="{yy:.1f}" x2="{ml + pw:.1f}" y2="{yy:.1f}" '
                f'stroke="var({"--foreground" if is_zero else "--border"})" '
                f'stroke-width="{1.0 if is_zero else 0.7}" '
                f'stroke-dasharray="{"none" if is_zero else "3,3"}" opacity="{0.55 if is_zero else 0.7}"/>'
                f'<text x="{ml - 5:.1f}" y="{yy + 3:.1f}" text-anchor="end" font-size="8.5" class="mono" fill="var(--muted-foreground)">{lbl_y}</text>'
            )

        # COVID shaded window 2020Q1 (24) .. 2021Q2 (29)
        cx0, cx1 = sx(24), sx(29)
        covid_band = (
            f'<rect x="{cx0:.1f}" y="{mt:.1f}" width="{cx1 - cx0:.1f}" height="{ph:.1f}" '
            f'fill="var(--muted-foreground)" fill-opacity="0.10"/>'
            f'<text x="{(cx0 + cx1) / 2:.1f}" y="{mt + 10:.1f}" text-anchor="middle" font-size="7.5" fill="var(--muted-foreground)">COVID</text>'
        )

        # X-axis year ticks
        xticks = []
        for yr in range(2014, 2027, 2):
            tx = sx((yr - 2014) * 4)
            xticks.append(
                f'<text x="{tx:.1f}" y="{mt + ph + 14:.1f}" text-anchor="middle" font-size="8.5" class="mono" fill="var(--muted-foreground)">{yr}</text>'
            )

        # Ribbons + Lines + Legend
        paths_svg = []
        legend_items = []
        for hood_nm, short_lbl, color_var in series_spec:
            h = hmap[hood_nm]
            m_arr = h["chg_vs_2019Q1_mean_pct"]
            lo_arr = h["chg_vs_2019Q1_lo95_pct"]
            hi_arr = h["chg_vs_2019Q1_hi95_pct"]
            poly_pts = [f"{sx(q):.1f},{sy(hi_arr[q]):.1f}" for q in range(T)] + [
                f"{sx(q):.1f},{sy(lo_arr[q]):.1f}" for q in range(T - 1, -1, -1)
            ]
            line_pts = " ".join(f"{sx(q):.1f},{sy(m_arr[q]):.1f}" for q in range(T))
            paths_svg.append(
                f'<polygon points="{" ".join(poly_pts)}" fill="{color_var}" fill-opacity="0.15"/>'
            )
            paths_svg.append(
                f'<polyline points="{line_pts}" fill="none" stroke="{color_var}" stroke-width="1.9" stroke-linejoin="round" stroke-linecap="round"/>'
            )
            v_end = m_arr[50]
            legend_items.append(
                f'<span class="leg-item"><span class="leg-dot" style="background:{color_var};"></span>'
                f'{short_lbl} <span class="mono" style="color:var(--muted-foreground);">({v_end:+.1f}%)</span></span>'
            )

        return f"""
        <div class="subcard">
          <div class="sc-kicker">{kicker}</div>
          <div class="sc-title">{title}</div>
          <div class="leg-bar">{"".join(legend_items)}</div>
          <svg class="traj-svg" viewBox="0 0 {w_tot:.0f} {h_tot:.0f}" height="{h_tot:.0f}" role="img" aria-label="{title}">
            {covid_band}
            {"".join(grid_svg)}
            {"".join(paths_svg)}
            <rect x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="none" stroke="var(--border)" stroke-width="0.9"/>
            {"".join(xticks)}
          </svg>
        </div>
        """

    traj_mn = render_traj_panel(
        "Quarterly Trajectories · Manhattan (95% CI)",
        "Continuous ΔS(s, t) vs 2019Q1 (2014Q1–2026Q4)",
        [
            ("West Village", "West Village", "var(--chart-1)"),
            ("Upper East Side", "UES", "var(--chart-2)"),
            ("Midtown", "Midtown", "var(--chart-3)"),
            ("Central Harlem", "Harlem", "var(--chart-5)"),
        ],
        ymin=-16.5,
        ymax=16.0,
    )
    traj_bk = render_traj_panel(
        "Quarterly Trajectories · Brooklyn & Queens (95% CI)",
        "Continuous ΔS(s, t) vs 2019Q1 (2014Q1–2026Q4)",
        [
            ("Williamsburg", "Williamsburg", "var(--chart-1)"),
            ("Bedford-Stuyvesant", "Bed-Stuy", "var(--chart-2)"),
            ("Long Island City", "LIC", "var(--chart-3)"),
            ("Flushing", "Flushing", "var(--chart-5)"),
        ],
        ymin=-16.5,
        ymax=16.0,
    )

    n_ch = data["convergence"]["n_chains"]
    n_dr = data["convergence"]["total_post_draws"]
    v_nm = data["variant"]
    sub_hov = (
        "52 quarters × continuous distance · 100% pure GP (zero hood REs or boro×t splines)"
        if str(v_nm).startswith("GP")
        else "52 quarters × continuous distance · Zero discrete hood×time terms"
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Spatiotemporal GP Hovmöller Surfaces &amp; Quarterly Trajectories ({v_nm})</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0;
    background: transparent;
    color: var(--foreground);
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    font-size: 13px;
    line-height: 1.4;
  }}
  .wrap {{ width: 100%; display: flex; flex-direction: column; gap: 12px; }}
  .mono {{ font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace); }}

  .band {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius, 10px);
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .band-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .band-title {{ font-size: 13.5px; font-weight: 650; color: var(--foreground); }}
  .band-sub {{ font-size: 11px; color: var(--muted-foreground); }}

  .two-col {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
  }}
  @media (max-width: 600px) {{ .two-col {{ grid-template-columns: 1fr; }} }}

  .subcard {{
    background: var(--background);
    border: 1px solid var(--border);
    border-radius: calc(var(--radius, 10px) - 2px);
    padding: 10px 10px 8px 10px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .sc-kicker {{ font-size: 9.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--chart-1); }}
  .sc-title {{ font-size: 11.5px; font-weight: 650; color: var(--foreground); }}
  svg.hov-svg, svg.traj-svg {{ width: 100%; height: auto; display: block; }}
  .hov-cells rect {{ cursor: crosshair; }}

  .cbar-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 10px;
    color: var(--muted-foreground);
  }}
  .cbar {{
    width: 100%;
    height: 7px;
    border-radius: 4px;
    background: linear-gradient(90deg, #1d4ed8 0%, #38bdf8 30%, #94a3b8 50%, #f59e0b 72%, #dc2626 100%);
  }}

  .leg-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px 10px;
    font-size: 10px;
    margin: 2px 0 3px 0;
  }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 4px; font-weight: 600; color: var(--foreground); }}
  .leg-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}

  #tooltip {{
    position: fixed;
    pointer-events: none;
    background: var(--popover, var(--card));
    color: var(--popover-foreground, var(--foreground));
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 10.5px;
    font-weight: 600;
    box-shadow: 0 4px 12px rgba(0,0,0,0.22);
    opacity: 0;
    transition: opacity 0.08s;
    z-index: 99;
    white-space: nowrap;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="band">
    <div class="band-head">
      <div class="band-title">1 · Continuous Space × Time Hovmöller Surfaces (Pure ST-GP, 2014Q1–2026Q4)</div>
      <div class="band-sub">{sub_hov}</div>
    </div>
    <div class="two-col">
      {hov_mn}
      {hov_bk}
    </div>
    <div style="display:flex;flex-direction:column;gap:2px;">
      <div class="cbar"></div>
      <div class="mono" style="display:flex;justify-content:space-between;font-size:9.5px;color:var(--muted-foreground);">
        <span>-10%</span><span>-5%</span><span>0% (2019Q1)</span><span>+5%</span><span>+10% to +12%</span>
      </div>
    </div>
  </div>

  <div class="band">
    <div class="band-head">
      <div class="band-title">2 · Continuous Quarterly Location Premium Trajectories (Posterior Mean &amp; 95% CI)</div>
      <div class="band-sub">{n_ch} H100 chains · {n_dr:,} draws on 2.72M listings · Legend shows 2026Q3 vs 2019Q1</div>
    </div>
    <div class="two-col">
      {traj_mn}
      {traj_bk}
    </div>
  </div>
</div>
<div id="tooltip" class="mono"></div>
<script>
  const tip = document.getElementById('tooltip');
  document.querySelectorAll('.hov-cells rect').forEach(el => {{
    el.addEventListener('mouseenter', () => {{
      tip.textContent = el.getAttribute('data-tip');
      tip.style.opacity = '1';
    }});
    el.addEventListener('mousemove', e => {{
      tip.style.left = Math.min(window.innerWidth - 220, e.clientX + 12) + 'px';
      tip.style.top = Math.max(8, e.clientY - 26) + 'px';
    }});
    el.addEventListener('mouseleave', () => {{ tip.style.opacity = '0'; }});
  }});
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="GP1_pure_rw1")
    args = ap.parse_args()
    atlas_p = OUT_JSON_DIR / f"full_{args.variant}_summary_and_atlas.json"
    data = json.loads(atlas_p.read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.variant.lower()
    p1 = OUT_DIR / f"{tag}_nyc_maps.html"
    p2 = OUT_DIR / f"{tag}_spacetime_hovmoller.html"
    p1.write_text(build_maps_html(data))
    p2.write_text(build_hovmoller_and_trajectories_html(data))
    print(f"Wrote {p1} ({p1.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote {p2} ({p2.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
