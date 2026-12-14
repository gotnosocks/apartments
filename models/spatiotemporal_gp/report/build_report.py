"""Build a single self-contained, mobile-friendly HTML report for the NYC Pure Spatiotemporal GP study."""

from __future__ import annotations

import json
import re
from pathlib import Path

from models.spatiotemporal_gp.report.build_scorecard import (
    build_scorecard_html,
    load_all,
)
from models.spatiotemporal_gp.report.build_visuals import (
    build_hovmoller_and_trajectories_html,
    build_maps_html,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "docs/notes/spatiotemporal-location-premium-2026-12-13"
REPORT_HTML = ROOT / "docs/notes/spatiotemporal-location-premium-2026-12-13.html"


def _extract_body_and_style(html_doc: str, scope_prefix: str) -> tuple[str, str]:
    """Extract inner <style> and <body> contents cleanly (deduping tooltips)."""
    m_st = re.search(r"<style>(.*?)</style>", html_doc, flags=re.S)
    m_bd = re.search(r"<body>(.*?)</body>", html_doc, flags=re.S)
    css = m_st.group(1) if m_st else ""
    body = m_bd.group(1) if m_bd else ""
    # Strip standalone tooltip/script blocks since the combined report includes one shared tooltip handler
    body = re.sub(r'<div id="tooltip".*?</div>', "", body, flags=re.S)
    body = re.sub(r"<script>.*?</script>", "", body, flags=re.S)
    # Remove html/body reset rules so outer report layout owns page typography
    css = re.sub(r"html,\s*body\s*\{.*?\}", "", css, flags=re.S)
    css = re.sub(r"\*,\s*\*::before,\s*\*::after\s*\{.*?\}", "", css, flags=re.S)
    css = re.sub(r"#tooltip\s*\{.*?\}", "", css, flags=re.S)
    # Scope `.wrap`, `.band`, `.subcard`, `.leg-bar` lightly by wrapping each section
    return css, f'<section class="report-sec sec-{scope_prefix}">{body}</section>'


def build_report(variant: str = "GP1_pure_rw1") -> Path:
    atlas = json.loads((OUT_DIR / f"full_{variant}_summary_and_atlas.json").read_text())
    ablation = load_all()

    sc_css, sc_body = _extract_body_and_style(
        build_scorecard_html(ablation), "scorecard"
    )
    mp_css, mp_body = _extract_body_and_style(build_maps_html(atlas), "maps")
    hv_css, hv_body = _extract_body_and_style(
        build_hovmoller_and_trajectories_html(atlas), "hov"
    )

    # Build Variance Decomposition table rows
    vd = atlas["variance_decomposition"]
    vd_rows = []
    for row in vd["layers"]:
        if row["n_cols"] == 0 and row["variance_share_pct"] == 0.0:
            continue
        vd_rows.append(
            f"<tr><td>{row['layer']}</td>"
            f"<td class='r mono'>{row['n_cols']}</td>"
            f"<td class='r mono'>{row['sd_log']:.4f}</td>"
            f"<td class='r mono'><strong>{row['variance_share_pct']:.2f}%</strong></td></tr>"
        )

    # Top & Bottom iconic neighborhoods (2019Q1 -> 2026Q3 and 2015Q2 -> 2026Q3)
    hoods = atlas["iconic_hood_trajectories"]
    h_sorted = sorted(
        hoods, key=lambda h: h["chg_vs_2019Q1_mean_pct"][50], reverse=True
    )
    h_pick = h_sorted[:10] + h_sorted[-8:]
    h_rows = []
    for idx_h, h in enumerate(h_pick):
        t = h["chg_vs_2019Q1_mean_pct"]
        p26 = h["rel_prem_mean_pct"][50]
        sep = ' style="border-top: 2px solid var(--border);"' if idx_h == 10 else ""
        h_rows.append(
            f"<tr{sep}><td><strong>{h['hood']}</strong> <span class='muted'>({h['boro']})</span></td>"
            f"<td class='r mono'>{p26:+.1f}%</td>"
            f"<td class='r mono'>{t[27]:+.1f}%</td>"
            f"<td class='r mono'>{t[37]:+.1f}%</td>"
            f"<td class='r mono'><strong>{t[50]:+.1f}%</strong></td>"
            f"<td class='r mono'>{t[50] - t[5]:+.1f}%</td>"
            f"<td class='r mono'>{h['seas_rel_mean_pct']:+.2f}%</td></tr>"
        )

    conv = atlas["convergence"]
    html_out = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NYC Pure Spatiotemporal GP Location Premium Report ({variant})</title>
<style>
  :root {{
    --background: #ffffff;
    --foreground: #0f172a;
    --card: #f8fafc;
    --popover: #ffffff;
    --popover-foreground: #0f172a;
    --secondary: #e2e8f0;
    --secondary-foreground: #0f172a;
    --muted: #f1f5f9;
    --muted-foreground: #475569;
    --border: #cbd5e1;
    --chart-1: #2563eb;
    --chart-2: #059669;
    --chart-3: #d97706;
    --chart-4: #7c3aed;
    --chart-5: #e11d48;
    --radius: 10px;
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --background: #0b1120;
      --foreground: #f1f5f9;
      --card: #111827;
      --popover: #1e293b;
      --popover-foreground: #f8fafc;
      --secondary: #1e293b;
      --secondary-foreground: #e2e8f0;
      --muted: #1e293b;
      --muted-foreground: #94a3b8;
      --border: #334155;
      --chart-1: #60a5fa;
      --chart-2: #34d399;
      --chart-3: #fbbf24;
      --chart-4: #a78bfa;
      --chart-5: #fb7185;
    }}
  }}
  *, *::before, *::after {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 20px 14px 48px 14px;
    background: var(--background);
    color: var(--foreground);
    font-family: var(--font-sans);
    font-size: 13.5px;
    line-height: 1.5;
  }}
  .page {{
    max-width: 820px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}
  header.hero {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px 20px 16px 20px;
  }}
  header.hero h1 {{ margin: 4px 0 8px 0; font-size: 20px; line-height: 1.25; }}
  header.hero p {{ margin: 0; color: var(--muted-foreground); font-size: 13px; }}
  .eyebrow {{
    font-size: 10.5px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--chart-1);
  }}
  .meta-row {{
    display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px;
    font-size: 11px; font-family: var(--font-mono); color: var(--muted-foreground);
  }}
  .meta-chip {{
    background: var(--background); border: 1px solid var(--border);
    padding: 3px 8px; border-radius: 99px;
  }}
  .card-box {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 16px;
  }}
  .card-box h2 {{ margin: 0 0 10px 0; font-size: 15px; }}
  .tbl-scroll {{ overflow-x: auto; }}
  table.rep-tbl {{ width: 100%; border-collapse: collapse; font-size: 11.5px; }}
  table.rep-tbl th {{
    text-align: left; font-size: 10px; font-weight: 650; color: var(--muted-foreground);
    padding: 6px; border-bottom: 1px solid var(--border); white-space: nowrap;
  }}
  table.rep-tbl th.r, table.rep-tbl td.r {{ text-align: right; }}
  table.rep-tbl td {{ padding: 6px; border-bottom: 1px solid color-mix(in srgb, var(--border) 55%, transparent); }}
  table.rep-tbl tr:last-child td {{ border-bottom: none; }}
  #tooltip {{
    position: fixed; pointer-events: none;
    background: var(--popover); color: var(--popover-foreground);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 5px 8px; font-size: 11px; font-weight: 600;
    font-family: var(--font-mono);
    box-shadow: 0 4px 14px rgba(0,0,0,0.28);
    opacity: 0; transition: opacity 0.08s; z-index: 999; white-space: nowrap;
  }}
  {sc_css}
  {mp_css}
  {hv_css}
</style>
</head>
<body>
<div class="page">
  <header class="hero">
    <div class="eyebrow">NYC StreetEasy Asking-Rent Spatiotemporal Experiment · 2014–2026</div>
    <h1>Pure Continuous Spatiotemporal Gaussian Process Location Premium ({variant})</h1>
    <p>
      Controlled ablation on <strong>2,722,210 listings</strong> (143,151 buildings, 1,448,402 units) using an identical lean non-geographic structural control core and 3-level collapsed Student-<em>t</em> entity hierarchy (Building → Line → Unit). All 190 discrete StreetEasy neighborhood intercepts, borough×time splines, and borough seasonality dummies are removed in <strong>GP1–GP3</strong> so 100% of static and dynamic location premiums live inside a single doubly-centered (<strong>Q<sub>S</sub> ⊗ Q<sub>T</sub></strong>) barrier-aware multi-scale Gaussian Process.
    </p>
    <div class="meta-row">
      <span class="meta-chip">Winner: {variant} (P={atlas["n_params_fixed_st"]})</span>
      <span class="meta-chip">{conv["n_chains"]} H100 chains · {conv["total_post_draws"]} draws</span>
      <span class="meta-chip">max R̂(ST)={conv["max_rhat_st_loc"]:.3f} · p99 R̂={conv["p99_rhat_all_phi"]:.3f}</span>
      <span class="meta-chip">Fixed R²={100 * vd["r2_in_sample_fixed_only"]:.2f}% · Full R²={100 * vd["r2_in_sample_fixed_plus_3level_re"]:.2f}%</span>
    </div>
  </header>

  {sc_body}
  {mp_body}
  {hv_body}

  <div class="card-box">
    <h2>Exact Space-Time Variance Decomposition ({variant})</h2>
    <div class="tbl-scroll">
      <table class="rep-tbl">
        <thead>
          <tr><th>Model Layer</th><th class="r">Cols</th><th class="r">SD (log)</th><th class="r">Var Share</th></tr>
        </thead>
        <tbody>{"".join(vd_rows)}</tbody>
      </table>
    </div>
  </div>

  <div class="card-box">
    <h2>Top &amp; Bottom Neighborhood Trajectories (100% Pure Continuous GP, 2019Q1 Baseline)</h2>
    <div class="tbl-scroll">
      <table class="rep-tbl">
        <thead>
          <tr>
            <th>Neighborhood</th>
            <th class="r">2026 Level</th>
            <th class="r">19→20 COVID</th>
            <th class="r">19→23 WFH</th>
            <th class="r">19→26 Cumul.</th>
            <th class="r">15→26 Decade</th>
            <th class="r">Rel. Seas.</th>
          </tr>
        </thead>
        <tbody>{"".join(h_rows)}</tbody>
      </table>
    </div>
  </div>
</div>
<div id="tooltip"></div>
<script>
  const tip = document.getElementById('tooltip');
  document.querySelectorAll('[data-tip]').forEach(el => {{
    el.addEventListener('mouseenter', () => {{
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
    out_path = REPORT_HTML
    out_path.write_text(html_out)
    print(
        f"Wrote self-contained report: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)"
    )
    return out_path


if __name__ == "__main__":
    build_report("GP1_pure_rw1")
