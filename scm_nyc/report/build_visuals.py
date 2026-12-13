"""Generate publication-grade, theme-aware interactive HTML visualizations for the NYC SCM.

Produces 6 self-contained HTML visuals adhering strictly to T3 html_render theme & layout rules:
  1. 01_dag_and_variance_decomp.html       - Formal Structural Causal DAG + Exact Variance Decomposition
  2. 02_causal_forest_and_confounding.html - Structural Causal Effects (95% CI) vs Naive OLS Bias + RV
  3. 03_floor_elevator_and_mediation.html  - Nonlinear Walk-Up vs Elevator Curve + Sqft Mediation Paths
  4. 04_natural_experiments_event_studies.html - FARE Act (2025), 2nd Ave Subway (2017), COVID WFH (2015-26)
  5. 05_nyc_spatial_and_wfh_maps.html      - 2D NYC Pure Location Rent Field & 2019-2026 WFH Drift Map
  6. 06_search_equilibrium_and_oos.html    - Landlord Overpricing Equilibrium + 4-Split OOS Benchmarks
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from scm_nyc.config import MODEL_OUT_DIR, VISUAL_OUT_DIR, ensure_output_dirs

BASE_CSS = """
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  background: transparent;
  color: var(--foreground);
  font-family: var(--font-sans);
  font-size: 13px;
  line-height: 1.45;
}
.grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
@media (max-width: 600px) { .grid-2 { grid-template-columns: 1fr; } }
.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px;
}
.card-title {
  font-size: 13px;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--foreground);
  margin: 0 0 3px 0;
}
.card-sub {
  font-size: 11.5px;
  color: var(--muted-foreground);
  margin: 0 0 12px 0;
}
.kpi-row {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 8px;
  margin-bottom: 12px;
}
@media (max-width: 560px) { .kpi-row { grid-template-columns: repeat(2, 1fr); } }
.kpi {
  background: var(--secondary);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 10px 12px;
}
.kpi-label { font-size: 10.5px; color: var(--muted-foreground); text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-val { font-size: 17px; font-weight: 700; font-family: var(--font-mono); margin-top: 2px; color: var(--foreground); }
.kpi-sub { font-size: 10.5px; color: var(--muted-foreground); margin-top: 1px; }
.mono { font-family: var(--font-mono); }
.pill {
  display: inline-block;
  font-size: 10.5px;
  font-weight: 600;
  padding: 2px 7px;
  border-radius: 999px;
  background: var(--secondary);
  color: var(--foreground);
  border: 1px solid var(--border);
}
.legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 11px; color: var(--muted-foreground); margin: 4px 0 8px 0; }
.legend-item { display: inline-flex; align-items: center; gap: 5px; }
.swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.swatch-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
svg text { font-family: var(--font-sans); fill: var(--foreground); }
svg .axis-label { font-size: 10px; fill: var(--muted-foreground); font-family: var(--font-mono); }
svg .grid-line { stroke: var(--border); stroke-width: 1; stroke-dasharray: 2,3; }
svg .zero-line { stroke: var(--muted-foreground); stroke-width: 1.2; stroke-dasharray: 4,3; opacity: 0.7; }
.tooltip {
  position: fixed;
  pointer-events: none;
  background: var(--popover);
  color: var(--popover-foreground);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 8px 10px;
  font-size: 11.5px;
  box-shadow: 0 6px 20px rgba(0,0,0,0.35);
  z-index: 999;
  display: none;
  max-width: 260px;
}
table.data-tbl { width: 100%; border-collapse: collapse; font-size: 11.5px; }
table.data-tbl th {
  text-align: left; font-weight: 600; color: var(--muted-foreground);
  border-bottom: 1px solid var(--border); padding: 6px 6px; font-size: 10.5px; text-transform: uppercase;
}
table.data-tbl td { padding: 6px 6px; border-bottom: 1px solid var(--border); font-family: var(--font-mono); }
table.data-tbl td.txt { font-family: var(--font-sans); }
table.data-tbl tr:last-child td { border-bottom: none; }
.tabs { display: flex; gap: 6px; margin-bottom: 10px; flex-wrap: wrap; }
.tab-btn {
  border: 1px solid var(--border); background: var(--secondary); color: var(--muted-foreground);
  padding: 5px 10px; border-radius: var(--radius); font-size: 11.5px; font-weight: 600; cursor: pointer;
}
.tab-btn.active { background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); }
"""


def _wrap_html(body: str, script: str = "") -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>{BASE_CSS}</style>
</head>
<body>
{body}
<div id="tip" class="tooltip"></div>
<script>
const tip = document.getElementById('tip');
function showTip(ev, html) {{
  tip.innerHTML = html;
  tip.style.display = 'block';
  const w = tip.offsetWidth, h = tip.offsetHeight;
  const x = Math.min(ev.clientX + 12, window.innerWidth - w - 8);
  const y = Math.max(8, Math.min(ev.clientY - h - 10, window.innerHeight - h - 8));
  tip.style.left = x + 'px';
  tip.style.top = y + 'px';
}}
function hideTip() {{ tip.style.display = 'none'; }}
{script}
</script>
</body>
</html>"""


def build_01_dag_and_variance(scm: dict[str, Any]) -> Path:
    vd = scm["variance_decomposition"]
    layers = vd["layers"]
    conv = scm["convergence"]
    hyp = scm["hyperparameters"]

    # Sort layers for clean visual hierarchy and use crisp non-truncating display names
    short_names = {
        "Macro & Temporal Dynamics (Trend + Seasonality + Breaks)": "Macro & Temporal (Trend, Season, Breaks)",
        "Location & Spatial Field (2D GP + Hoods + Urban Amenities)": "Location & 2D Spatial Field (GP + Hoods)",
        "Spatiotemporal WFH & Gentrification Drift": "Spatiotemporal WFH & Gentrification Drift",
        "Building Capital, Amenities & Regulation": "Building Capital, Amenities & Regulation",
        "Unit Physical Capital (Beds, Baths, Sqft, Floor×Elev, Outdoor, Layout)": "Unit Physical Capital (Beds, Baths, Sqft, Floor)",
        "Time-Varying Unit Amenities & Condition": "Time-Varying Unit Upgrades & Condition",
        "Mundlak Confounding Projections (Correlated RE Selection)": "Mundlak CRE Confounding Projections",
        "Unobserved Building Quality (U_b / alpha_b)": "Unobserved Building Quality (α_b)",
        "Unobserved Unit Quality (U_u / alpha_u)": "Unobserved Unit Quality (α_u)",
        "Asking-Price & Search Friction (eps_i)": "Asking-Price & Search Friction (ε_i)",
    }
    clean_layers = [{**lr, "short_label": short_names.get(lr["layer"], lr["layer"])} for lr in layers]
    vd_json = json.dumps(clean_layers)
    body = f"""
<div class="kpi-row">
  <div class="kpi"><div class="kpi-label">MBQ Panel</div><div class="kpi-val">{scm['n_obs']:,}</div><div class="kpi-sub">{scm['n_bldgs']:,} bldgs · {scm['n_units']:,} units</div></div>
  <div class="kpi"><div class="kpi-label">Hierarchical Params</div><div class="kpi-val">{scm['total_hierarchical_params']:,}</div><div class="kpi-sub">Exact collapsed GPU Gibbs</div></div>
  <div class="kpi"><div class="kpi-label">MCMC Convergence</div><div class="kpi-val">R̂≤{conv['max_rhat_causal']:.3f}</div><div class="kpi-sub">Med ESS {conv['median_ess_causal']:.0f} ({conv['n_chains']} chains)</div></div>
  <div class="kpi"><div class="kpi-label">Tail & Noise</div><div class="kpi-val">ν={hyp['nu_eps']['mean']:.1f}</div><div class="kpi-sub">σ₀={100*hyp['sigma_0']['mean']:.1f}% · τ_b={100*hyp['tau_b']['mean']:.1f}% · τ_u={100*hyp['tau_u']['mean']:.1f}%</div></div>
</div>

<div class="card" style="margin-bottom:12px;">
  <div class="card-title">Structural Causal DAG of NYC Observed Asking Rents (Pearl SCM ℳ = ⟨U, V, F, P(U)⟩)</div>
  <div class="card-sub">Strict causal ordering: post-treatment search outcomes (DOM, Price Cuts, Concessions, Delisting) are modeled as downstream children of R* + overpricing δ₀ — never as RHS predictors (zero collider bias).</div>
  <svg viewBox="0 0 700 225" width="100%" height="225" style="display:block;">
    <defs>
      <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--muted-foreground)" />
      </marker>
      <marker id="arr-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--chart-1)" />
      </marker>
      <marker id="arr-d" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--destructive)" />
      </marker>
    </defs>

    <!-- Arrows -->
    <line x1="128" y1="36" x2="184" y2="36" stroke="var(--muted-foreground)" stroke-width="1.3" marker-end="url(#arr)" />
    <line x1="128" y1="112" x2="184" y2="112" stroke="var(--muted-foreground)" stroke-width="1.3" marker-end="url(#arr)" />
    <line x1="128" y1="100" x2="184" y2="48" stroke="var(--muted-foreground)" stroke-width="1.1" stroke-dasharray="3,2" marker-end="url(#arr)" />
    <line x1="305" y1="112" x2="352" y2="112" stroke="var(--muted-foreground)" stroke-width="1.3" marker-end="url(#arr)" />
    <line x1="305" y1="45" x2="352" y2="95" stroke="var(--muted-foreground)" stroke-width="1.2" marker-end="url(#arr)" />
    <line x1="305" y1="178" x2="352" y2="132" stroke="var(--muted-foreground)" stroke-width="1.2" marker-end="url(#arr)" />
    <line x1="415" y1="145" x2="415" y2="165" stroke="var(--chart-3)" stroke-width="1.4" marker-end="url(#arr)" />
    <line x1="482" y1="112" x2="530" y2="85" stroke="var(--chart-1)" stroke-width="1.8" marker-end="url(#arr-p)" />
    <line x1="482" y1="186" x2="530" y2="105" stroke="var(--chart-1)" stroke-width="1.5" marker-end="url(#arr-p)" />
    <line x1="305" y1="36" x2="530" y2="72" stroke="var(--chart-1)" stroke-width="1.5" marker-end="url(#arr-p)" />
    <line x1="598" y1="112" x2="598" y2="145" stroke="var(--destructive)" stroke-width="1.8" marker-end="url(#arr-d)" />

    <!-- Node: Macro T_t -->
    <rect x="8" y="10" width="120" height="52" rx="6" fill="var(--secondary)" stroke="var(--chart-2)" stroke-width="1.5" />
    <text x="68" y="29" text-anchor="middle" font-size="11" font-weight="700">Macro &amp; Policy Tₜ</text>
    <text x="68" y="43" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Trend · Season · COVID</text>
    <text x="68" y="55" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">HSTPA '19 · FARE '25</text>

    <!-- Node: Location L_g, U_g -->
    <rect x="8" y="84" width="120" height="56" rx="6" fill="var(--secondary)" stroke="var(--chart-1)" stroke-width="1.5" />
    <text x="68" y="103" text-anchor="middle" font-size="11" font-weight="700">Location L_g, U_g</text>
    <text x="68" y="117" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">2D GP · GTFS · Parks</text>
    <text x="68" y="129" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Jobs · Elev Rail · Truck</text>

    <!-- Node: Unobserved U_b, U_u -->
    <rect x="8" y="160" width="120" height="50" rx="6" fill="var(--secondary)" stroke="var(--muted-foreground)" stroke-width="1.2" stroke-dasharray="4,2" />
    <text x="68" y="179" text-anchor="middle" font-size="11" font-weight="700">Latent U_b, U_u</text>
    <text x="68" y="193" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">143k Bldg + 1.45M Unit</text>
    <text x="68" y="204" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Mundlak CRE De-conf.</text>
    <line x1="128" y1="185" x2="184" y2="185" stroke="var(--muted-foreground)" stroke-width="1.1" stroke-dasharray="3,2" marker-end="url(#arr)" />

    <!-- Node: Spatiotemporal Drift -->
    <rect x="186" y="10" width="119" height="52" rx="6" fill="var(--secondary)" stroke="var(--chart-2)" stroke-width="1.5" />
    <text x="245" y="29" text-anchor="middle" font-size="11" font-weight="700">WFH Drift S(x,y,t)</text>
    <text x="245" y="43" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">2D Space × Time GP</text>
    <text x="245" y="55" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Boro/Bed Repricing</text>

    <!-- Node: Building Capital B_b, Reg_b -->
    <rect x="186" y="84" width="119" height="56" rx="6" fill="var(--secondary)" stroke="var(--chart-4)" stroke-width="1.5" />
    <text x="245" y="103" text-anchor="middle" font-size="11" font-weight="700">Building B_b, Reg_b</text>
    <text x="245" y="117" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Era · Class · Elev · Gym</text>
    <text x="245" y="129" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Doorman · Rent Stab</text>

    <!-- Node: Time-varying M_ut -->
    <rect x="186" y="160" width="119" height="50" rx="6" fill="var(--secondary)" stroke="var(--chart-5)" stroke-width="1.5" />
    <text x="245" y="179" text-anchor="middle" font-size="11" font-weight="700">Upgrades M_ut</text>
    <text x="245" y="193" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">W/D · DW · AC · Reno</text>
    <text x="245" y="204" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Within-Unit Panel FE</text>

    <!-- Node: Unit Physical X_u -->
    <rect x="354" y="80" width="128" height="64" rx="6" fill="var(--secondary)" stroke="var(--chart-3)" stroke-width="1.5" />
    <text x="418" y="99" text-anchor="middle" font-size="11" font-weight="700">Unit Capital X_u</text>
    <text x="418" y="113" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Beds · Baths · Layout</text>
    <text x="418" y="125" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Floor × Elevator Curve</text>
    <text x="418" y="137" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Outdoor · Views</text>

    <!-- Node: Mediator Sqft -->
    <rect x="354" y="166" width="128" height="44" rx="6" fill="var(--secondary)" stroke="var(--warning)" stroke-width="1.5" />
    <text x="418" y="184" text-anchor="middle" font-size="10.5" font-weight="700">Area Mediator A_u</text>
    <text x="418" y="198" text-anchor="middle" font-size="9.2" fill="var(--muted-foreground)">log(sqft) · MNAR Heckman</text>

    <!-- Node: Latent Equilibrium Rent R* -->
    <rect x="532" y="48" width="158" height="64" rx="8" fill="var(--primary)" fill-opacity="0.16" stroke="var(--primary)" stroke-width="2" />
    <text x="611" y="70" text-anchor="middle" font-size="12" font-weight="700">Equilibrium Rent R*ᵢ</text>
    <text x="611" y="85" text-anchor="middle" font-size="9.8" fill="var(--muted-foreground)">Student-t Heteroskedastic</text>
    <text x="611" y="98" text-anchor="middle" font-size="9.8" fill="var(--muted-foreground)">Latent Market Clearing</text>

    <!-- Node: Post-treatment Colliders -->
    <rect x="532" y="147" width="158" height="66" rx="6" fill="var(--destructive-surface)" stroke="var(--destructive)" stroke-width="1.5" />
    <text x="611" y="166" text-anchor="middle" font-size="10.8" font-weight="700" fill="var(--destructive)">Search Outcomes (Colliders)</text>
    <text x="611" y="180" text-anchor="middle" font-size="9.3" fill="var(--muted-foreground)">Ask P₀ = R*·exp(δ₀) → Cut</text>
    <text x="611" y="193" text-anchor="middle" font-size="9.3" fill="var(--muted-foreground)">Concessions · DOM (AFT)</text>
    <text x="611" y="205" text-anchor="middle" font-size="9.3" fill="var(--muted-foreground)">RENTED vs DELISTED</text>
  </svg>
</div>

<div class="card">
  <div class="card-title">Exact DAG-Layer Variance Decomposition of NYC Log Asking Rents (N = {scm['n_obs']:,})</div>
  <div class="card-sub">Covariance-exact attribution Cov(Component_k, log R) / Var(log R) summing to 100.0%. Total log-rent SD = {vd['total_log_rent_sd']:.3f} ({100*(math.exp(vd['total_log_rent_sd'])-1):.1f}%). In-sample R² (Fixed + RE) = {100*vd['r2_in_sample_fixed_plus_re']:.1f}%.</div>
  <div id="vd-chart" style="height:265px;"></div>
</div>
"""
    script = f"""
const layers = {vd_json};
const colors = ['var(--chart-1)','var(--chart-2)','var(--chart-3)','var(--chart-4)','var(--chart-5)','var(--chart-6)','var(--info)','var(--warning)','var(--muted-foreground)','var(--destructive)'];
const el = document.getElementById('vd-chart');
const W = 680, H = 260, ml = 285, mr = 75, mt = 8, mb = 24;
const maxV = Math.max(...layers.map(d => Math.max(0, d.variance_share_pct)), 35);
const minV = Math.min(...layers.map(d => Math.min(0, d.variance_share_pct)), 0);
const xScale = v => ml + ((v - minV) / (maxV - minV)) * (W - ml - mr);
const rowH = (H - mt - mb) / layers.length;

let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
for (let t = 0; t <= Math.ceil(maxV/10)*10; t += 10) {{
  const x = xScale(t);
  svg += `<line x1="${{x}}" y1="${{mt}}" x2="${{x}}" y2="${{H-mb}}" class="${{t===0?'zero-line':'grid-line'}}" />`;
  svg += `<text x="${{x}}" y="${{H-6}}" text-anchor="middle" class="axis-label">${{t}}%</text>`;
}}
layers.forEach((d, i) => {{
  const y = mt + i * rowH;
  const x0 = xScale(0), xv = xScale(d.variance_share_pct);
  const bx = Math.min(x0, xv), bw = Math.max(Math.abs(xv - x0), 1.5);
  const col = colors[i % colors.length];
  const shortLbl = d.short_label || d.layer;
  svg += `<g class="vd-bar" data-idx="${{i}}" style="cursor:pointer;">
    <text x="${{ml-8}}" y="${{y + rowH*0.64}}" text-anchor="end" font-size="10.5">${{shortLbl}}</text>
    <rect x="${{bx}}" y="${{y + 4}}" width="${{bw}}" height="${{rowH - 8}}" rx="3" fill="${{col}}" fill-opacity="0.88" />
    <text x="${{Math.max(x0, xv) + 6}}" y="${{y + rowH*0.64}}" class="axis-label" font-weight="600">${{d.variance_share_pct.toFixed(1)}}% (σ=${{d.sd_log.toFixed(3)}})</text>
  </g>`;
}});
svg += '</svg>';
el.innerHTML = svg;
el.querySelectorAll('.vd-bar').forEach(g => {{
  const d = layers[+g.dataset.idx];
  g.addEventListener('mousemove', ev => showTip(ev, `<b>${{d.layer}}</b><br/>Variance Share: <span class="mono">${{d.variance_share_pct.toFixed(2)}}%</span><br/>Layer SD: <span class="mono">${{d.sd_log.toFixed(4)}} log (${{d.sd_pct_spread.toFixed(1)}}%)</span>`));
  g.addEventListener('mouseleave', hideTip);
}});
"""
    p = VISUAL_OUT_DIR / "01_dag_and_variance_decomp.html"
    p.write_text(_wrap_html(body, script))
    return p


def build_02_causal_forest_and_confounding(scm: dict[str, Any]) -> Path:
    audit = scm["sensitivity_and_confounding"]["audit_table"]
    # Pick 20 high-impact causal effects spanning Unit Upgrades, Unit Structure, Building Capital & Urban Amenities
    wanted = [
        "In-Unit Laundry (Within-Unit FE)",
        "In-Unit Laundry (Within-Bldg FE)",
        "Dishwasher (Within-Unit FE)",
        "Central AC (Within-Bldg FE)",
        "Gut Renovated (Within-Unit FE)",
        "2nd Full Bathroom (Within-Bldg FE)",
        "Half Bath / Powder Room (Within-Bldg FE)",
        "Private Terrace (Within-Bldg FE)",
        "Private Garden (Within-Bldg FE)",
        "Private Balcony (Within-Bldg FE)",
        "Park View (Within-Bldg FE)",
        "Penthouse (Within-Bldg FE)",
        "Railroad Layout (Within-Bldg FE)",
        "Basement / Garden Level (Within-Bldg FE)",
        "Walk-up Floor 5 vs Floor 2",
        "Elevator Floor 26-35 vs Floor 2",
        "Elevator Floor 36+ vs Floor 2",
        "Building Elevator (Within-Hood FE)",
        "Full-Time Doorman (Within-Hood FE)",
        "New Dev 2015+ vs Pre-War (Within-Hood)",
        "Major Park Frontage <50m",
        "Elevated Subway Track <40m (Noise)",
        "Through Truck Route <35m",
        "LPC Historic District",
        "Statutory Rent-Stab Eligible (Within-Hood)",
    ]
    row_map = {r["label"]: r for r in audit}
    rows = [row_map[k] for k in wanted if k in row_map]
    rows_json = json.dumps(rows)

    body = f"""
<div class="card">
  <div class="card-title">Structural Causal Effects (95% Bayesian Credible Intervals) vs. Confounded Naive OLS</div>
  <div class="card-sub">Comparing Mundlak-deconfounded SCM causal effects (●) against naive cross-sectional OLS (◇). Gaps expose massive omitted-variable bias in naive regressions; RV (Cinelli-Hazlett) gives minimum unobserved confounder partial R² required to explain away each causal effect.</div>
  <div class="legend">
    <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-1)"></span>SCM Positive Causal Effect (95% CI)</span>
    <span class="legend-item"><span class="swatch-dot" style="background:var(--destructive)"></span>SCM Negative Causal Effect (95% CI)</span>
    <span class="legend-item"><span class="swatch" style="background:var(--warning); transform:rotate(45deg); width:8px; height:8px;"></span>Confounded Naive OLS</span>
  </div>
  <div id="forest" style="height:560px;"></div>
</div>
"""
    script = f"""
const rows = {rows_json};
const el = document.getElementById('forest');
const W = 700, H = 556, ml = 232, mr = 105, mt = 10, mb = 26;
const vals = rows.flatMap(r => [r.scm_pct, r.naive_ols_pct ?? r.scm_pct, (Math.exp(r.scm_ci95_lo)-1)*100, (Math.exp(r.scm_ci95_hi)-1)*100]);
const minX = Math.floor(Math.min(...vals, -15) / 5) * 5;
const maxX = Math.ceil(Math.max(...vals, 25) / 5) * 5;
const xS = v => ml + ((v - minX) / (maxX - minX)) * (W - ml - mr);
const rowH = (H - mt - mb) / rows.length;

let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
for (let t = minX; t <= maxX; t += 5) {{
  const x = xS(t);
  svg += `<line x1="${{x}}" y1="${{mt}}" x2="${{x}}" y2="${{H-mb}}" class="${{t===0?'zero-line':'grid-line'}}" />`;
  if (t % 10 === 0 || t === 0) svg += `<text x="${{x}}" y="${{H-7}}" text-anchor="middle" class="axis-label">${{t>0?'+':''}}${{t}}%</text>`;
}}
rows.forEach((r, i) => {{
  const yc = mt + (i + 0.5) * rowH;
  const lo = (Math.exp(r.scm_ci95_lo)-1)*100, hi = (Math.exp(r.scm_ci95_hi)-1)*100;
  const col = r.scm_pct >= 0 ? 'var(--chart-1)' : 'var(--destructive)';
  if (i % 2 === 1) svg += `<rect x="0" y="${{mt + i*rowH}}" width="${{W}}" height="${{rowH}}" fill="var(--secondary)" fill-opacity="0.35" />`;
  svg += `<g class="frow" data-i="${{i}}" style="cursor:pointer;">
    <text x="${{ml-8}}" y="${{yc+3.5}}" text-anchor="end" font-size="10.2">${{r.label}}</text>`;
  if (r.naive_ols_pct !== null) {{
    const xo = xS(r.naive_ols_pct), xs = xS(r.scm_pct);
    svg += `<line x1="${{xs}}" y1="${{yc}}" x2="${{xo}}" y2="${{yc}}" stroke="var(--warning)" stroke-width="1.2" stroke-opacity="0.55" />`;
    svg += `<polygon points="${{xo}},${{yc-4}} ${{xo+4}},${{yc}} ${{xo}},${{yc+4}} ${{xo-4}},${{yc}}" fill="var(--warning)" fill-opacity="0.9" />`;
  }}
  svg += `<line x1="${{xS(lo)}}" y1="${{yc}}" x2="${{xS(hi)}}" y2="${{yc}}" stroke="${{col}}" stroke-width="2.2" />
    <circle cx="${{xS(r.scm_pct)}}" cy="${{yc}}" r="3.8" fill="${{col}}" />
    <text x="${{W - mr + 8}}" y="${{yc+3.5}}" class="axis-label" font-weight="600">${{r.scm_pct>=0?'+':''}}${{r.scm_pct.toFixed(1)}}% <tspan fill="var(--muted-foreground)" font-weight="400">RV ${{r.rv_q1_pct.toFixed(1)}}%</tspan></text>
  </g>`;
}});
svg += '</svg>';
el.innerHTML = svg;
el.querySelectorAll('.frow').forEach(g => {{
  const r = rows[+g.dataset.i];
  const lo = (Math.exp(r.scm_ci95_lo)-1)*100, hi = (Math.exp(r.scm_ci95_hi)-1)*100;
  const olsStr = r.naive_ols_pct !== null ? `<br/>Naive OLS: <span class="mono">${{r.naive_ols_pct>=0?'+':''}}${{r.naive_ols_pct.toFixed(2)}}%</span> (Bias: <span class="mono">${{((r.naive_ols_pct-r.scm_pct)>=0?'+':'')}}${{(r.naive_ols_pct-r.scm_pct).toFixed(2)}}pp</span>)` : '';
  g.addEventListener('mousemove', ev => showTip(ev, `<b>${{r.label}}</b><br/>SCM Causal: <span class="mono">${{r.scm_pct>=0?'+':''}}${{r.scm_pct.toFixed(2)}}%</span> [${{lo.toFixed(2)}}%, ${{hi.toFixed(2)}}%]${{olsStr}}<br/>Cinelli-Hazlett RV(q=1): <span class="mono">${{r.rv_q1_pct.toFixed(2)}}%</span>`));
  g.addEventListener('mouseleave', hideTip);
}});
"""
    p = VISUAL_OUT_DIR / "02_causal_forest_and_confounding.html"
    p.write_text(_wrap_html(body, script))
    return p


def build_03_floor_elevator_and_mediation(scm: dict[str, Any], causal: dict[str, Any]) -> Path:
    fe = scm["floor_elevator_curves"]
    sq = causal["sqft_mediator"]
    med = sq["mediation_decomposition"]
    heck = sq["heckman_selection_check"]

    med_keys = [
        ("bed_0", "Studio vs 1BR"),
        ("bed_2", "2BR vs 1BR"),
        ("bed_3", "3BR vs 1BR"),
        ("bed_4", "4BR vs 1BR"),
        ("full_bath_2", "2nd Full Bath"),
        ("full_bath_3", "3rd Full Bath"),
        ("has_half_bath", "+ Half Bath"),
    ]
    med_rows = [{"label": lbl, **med[k]} for k, lbl in med_keys if k in med]

    body = f"""
<div class="grid-2">
  <div class="card">
    <div class="card-title">Nonlinear Floor × Elevator Causal Curve</div>
    <div class="card-sub">Within-building structural effect vs Floor 2 (95% CI). In walk-ups, extra light &amp; quiet nearly offset stair fatigue (−0.4% to −0.5% on F5–F6 vs −3.1% in naive OLS); elevator towers climb monotonically from −1.5% (F1) to +11.9% (F40).</div>
    <div class="legend">
      <span class="legend-item"><span class="swatch-dot" style="background:var(--destructive)"></span>Walk-Up (Floors 1–6)</span>
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-1)"></span>Elevator Tower (Floors 1–40)</span>
    </div>
    <div id="fl-chart" style="height:260px;"></div>
  </div>

  <div class="card">
    <div class="card-title">Pearlian Mediation: Layout vs. Interior Area</div>
    <div class="card-sub">Decomposing Within-Building Total Effect into Direct Partitioning Effect (fixed sqft) + Indirect Area Effect (via log sqft). Pure sqft elasticity η = {heck['sqft_elasticity_heckman_imr']:.3f} (Heckman MNAR bias Δ = {heck['selection_bias_delta']:+.4f}).</div>
    <div class="legend">
      <span class="legend-item"><span class="swatch" style="background:var(--chart-2)"></span>Direct Partitioning (Fixed Sqft)</span>
      <span class="legend-item"><span class="swatch" style="background:var(--chart-3)"></span>Mediated via Interior Sqft</span>
    </div>
    <div id="med-chart" style="height:260px;"></div>
  </div>
</div>
"""
    script = f"""
// Left chart: Walk-up (1..6) and Elevator (1..40) on sqrt-compressed floor axis so floors 1..6 and 10..40 are both crisp!
const wu = {json.dumps(fe['walkup'])};
const elv = {json.dumps(fe['elevator_40story'])};
(function() {{
  const el = document.getElementById('fl-chart');
  const W = 340, H = 255, ml = 42, mr = 14, mt = 14, mb = 30;
  const fMap = f => Math.sqrt(f);
  const xS = f => ml + ((fMap(f) - fMap(1)) / (fMap(40) - fMap(1))) * (W - ml - mr);
  const allY = [...wu, ...elv].flatMap(d => [d.pct_ci95_lo, d.pct_ci95_hi]);
  const minY = Math.floor(Math.min(...allY, -4) / 5) * 5;
  const maxY = Math.ceil(Math.max(...allY, 13) / 5) * 5;
  const yS = v => mt + ((maxY - v) / (maxY - minY)) * (H - mt - mb);

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let y = minY; y <= maxY; y += 5) {{
    const py = yS(y);
    s += `<line x1="${{ml}}" y1="${{py}}" x2="${{W-mr}}" y2="${{py}}" class="${{y===0?'zero-line':'grid-line'}}" />`;
    if (y % 5 === 0) s += `<text x="${{ml-5}}" y="${{py+3.5}}" text-anchor="end" class="axis-label">${{y>0?'+':''}}${{y}}%</text>`;
  }}
  [1, 2, 4, 6, 10, 20, 30, 40].forEach(f => {{
    const px = xS(f);
    s += `<line x1="${{px}}" y1="${{mt}}" x2="${{px}}" y2="${{H-mb}}" class="grid-line" />`;
    s += `<text x="${{px}}" y="${{H-12}}" text-anchor="middle" class="axis-label">F${{f}}</text>`;
  }});
  function drawSeries(arr, color, tag) {{
    const bandTop = arr.map(d => `${{xS(d.floor).toFixed(1)}},${{yS(d.pct_ci95_hi).toFixed(1)}}`).join(' ');
    const bandBot = [...arr].reverse().map(d => `${{xS(d.floor).toFixed(1)}},${{yS(d.pct_ci95_lo).toFixed(1)}}`).join(' ');
    s += `<polygon points="${{bandTop}} ${{bandBot}}" fill="${{color}}" fill-opacity="0.18" />`;
    const pts = arr.map(d => `${{xS(d.floor).toFixed(1)}},${{yS(d.pct_mean).toFixed(1)}}`).join(' ');
    s += `<polyline points="${{pts}}" fill="none" stroke="${{color}}" stroke-width="2.2" />`;
    arr.forEach((d, idx) => {{
      s += `<circle cx="${{xS(d.floor)}}" cy="${{yS(d.pct_mean)}}" r="3.4" fill="${{color}}" class="flpt" data-tag="${{tag}}" data-i="${{idx}}" style="cursor:pointer;" />`;
    }});
  }}
  drawSeries(elv, 'var(--chart-1)', 'elv');
  drawSeries(wu, 'var(--destructive)', 'wu');
  s += `<text x="${{(ml+W-mr)/2}}" y="${{H-1}}" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Floor Number (√ scale, ref = Floor 2)</text></svg>`;
  el.innerHTML = s;
  el.querySelectorAll('.flpt').forEach(c => {{
    const arr = c.dataset.tag === 'wu' ? wu : elv;
    const d = arr[+c.dataset.i];
    const lbl = c.dataset.tag === 'wu' ? 'Walk-Up' : 'Elevator (40-story)';
    c.addEventListener('mousemove', ev => showTip(ev, `<b>${{lbl}} — Floor ${{d.floor}}</b><br/>vs Floor 2: <span class="mono">${{d.pct_mean>=0?'+':''}}${{d.pct_mean.toFixed(2)}}%</span><br/>95% CI: [${{d.pct_ci95_lo.toFixed(2)}}%, ${{d.pct_ci95_hi.toFixed(2)}}%]`));
    c.addEventListener('mouseleave', hideTip);
  }});
}})();

// Right chart: Stacked mediation bars
const mrows = {json.dumps(med_rows)};
(function() {{
  const el = document.getElementById('med-chart');
  const W = 340, H = 255, ml = 88, mr = 42, mt = 10, mb = 28;
  const vals = mrows.flatMap(r => [r.total_effect_sqft_sample*100, r.controlled_direct_effect_fixed_sqft*100, r.indirect_mediated_via_sqft*100]);
  const minX = Math.floor(Math.min(...vals, -25) / 10) * 10;
  const maxX = Math.ceil(Math.max(...vals, 55) / 10) * 10;
  const xS = v => ml + ((v - minX) / (maxX - minX)) * (W - ml - mr);
  const rowH = (H - mt - mb) / mrows.length;

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let t = minX; t <= maxX; t += 20) {{
    const x = xS(t);
    s += `<line x1="${{x}}" y1="${{mt}}" x2="${{x}}" y2="${{H-mb}}" class="${{t===0?'zero-line':'grid-line'}}" />`;
    s += `<text x="${{x}}" y="${{H-10}}" text-anchor="middle" class="axis-label">${{t>0?'+':''}}${{t}}</text>`;
  }}
  mrows.forEach((r, i) => {{
    const y = mt + i * rowH;
    const dir = r.controlled_direct_effect_fixed_sqft * 100;
    const ind = r.indirect_mediated_via_sqft * 100;
    const tot = r.total_effect_sqft_sample * 100;
    const x0 = xS(0);
    // Draw direct bar from 0 to dir, then indirect stacked from dir to dir+ind (if same sign) or from 0
    const d1x = Math.min(x0, xS(dir)), d1w = Math.max(Math.abs(xS(dir) - x0), 1);
    const sameSign = (dir * ind >= 0);
    const iStart = sameSign ? xS(dir) : x0;
    const iEnd = sameSign ? xS(dir + ind) : xS(ind);
    const d2x = Math.min(iStart, iEnd), d2w = Math.max(Math.abs(iEnd - iStart), 1);
    s += `<g class="mrow" data-i="${{i}}" style="cursor:pointer;">
      <text x="${{ml-6}}" y="${{y+rowH*0.62}}" text-anchor="end" font-size="10.2">${{r.label}}</text>
      <rect x="${{d1x}}" y="${{y+5}}" width="${{d1w}}" height="${{rowH-10}}" rx="2" fill="var(--chart-2)" fill-opacity="0.9" />
      <rect x="${{d2x}}" y="${{y+5}}" width="${{d2w}}" height="${{rowH-10}}" rx="2" fill="var(--chart-3)" fill-opacity="0.9" />
      <circle cx="${{xS(tot)}}" cy="${{y+rowH/2}}" r="3.2" fill="var(--foreground)" />
      <text x="${{W-mr+5}}" y="${{y+rowH*0.62}}" class="axis-label">${{tot>=0?'+':''}}${{tot.toFixed(0)}}lp</text>
    </g>`;
  }});
  s += `<text x="${{(ml+W-mr)/2}}" y="${{H-1}}" text-anchor="middle" font-size="9.2" fill="var(--muted-foreground)">Log-Points (×100) · ● Total Effect</text></svg>`;
  el.innerHTML = s;
  el.querySelectorAll('.mrow').forEach(g => {{
    const r = mrows[+g.dataset.i];
    g.addEventListener('mousemove', ev => showTip(ev, `<b>${{r.label}}</b><br/>Total Effect: <span class="mono">${{(100*r.total_effect_sqft_sample).toFixed(1)}} lp</span><br/>Direct (fixed sqft): <span class="mono">${{(100*r.controlled_direct_effect_fixed_sqft).toFixed(1)}} lp</span><br/>Mediated via Sqft (Δ=${{(100*r.delta_log_sqft).toFixed(1)}}%): <span class="mono">${{(100*r.indirect_mediated_via_sqft).toFixed(1)}} lp (${{r.share_mediated_pct!==null?r.share_mediated_pct.toFixed(0)+'%':'—'}})</span>`));
    g.addEventListener('mouseleave', hideTip);
  }});
}})();
"""
    p = VISUAL_OUT_DIR / "03_floor_elevator_and_mediation.html"
    p.write_text(_wrap_html(body, script))
    return p


def build_04_natural_experiments(causal: dict[str, Any]) -> Path:
    qe = causal["quasi_experiments"]
    s1 = qe["study_1_fare_act"]
    s2 = qe["study_2_second_ave_subway"]
    s3 = qe["study_3_covid_wfh"]
    s4 = qe["study_4_within_unit_upgrades"]
    s5 = qe["study_5_rdds"]

    fare_u = s1["did_specs"].get("unit_fe_continuous_season_adj", s1["did_specs"]["unit_fe_continuous"])["log_latest_net"]
    fare_g = s1["did_specs"].get("unit_fe_continuous_season_adj", s1["did_specs"]["unit_fe_continuous"])["log_latest_gross"]
    fare_ev_use = s1.get("event_study_monthly_season_adj", s1["event_study_monthly"])
    fare_pre_p = s1.get("pre_trend_sa_pvalue", s1["pre_trend_pvalue"])
    sas_u = s2["did_specs"]["unit_fe_binary_150m"]
    etpa_rdd = s5["rdd_rs_6unit_cutoff"]

    body = f"""
<div class="kpi-row">
  <div class="kpi"><div class="kpi-label">FARE Act (Jun '25)</div><div class="kpi-val">{fare_u['pct_effect']:+.2f}%</div><div class="kpi-sub">Net (Gross {fare_g['pct_effect']:+.2f}%) · Unit FE</div></div>
  <div class="kpi"><div class="kpi-label">2nd Ave Subway ('17)</div><div class="kpi-val">{sas_u['pct_effect']:+.2f}%</div><div class="kpi-sub">≥150m walk cut · Unit FE</div></div>
  <div class="kpi"><div class="kpi-label">W/D Upgrade (0→1)</div><div class="kpi-val">{s4['in_unit_laundry']['att_pct']:+.2f}%</div><div class="kpi-sub">{s4['in_unit_laundry']['n_switcher_units']:,} switching units</div></div>
  <div class="kpi"><div class="kpi-label">ETPA Rent-Stab RDD</div><div class="kpi-val">{etpa_rdd['pct_effect']:+.2f}%</div><div class="kpi-sub">3–5 vs 6–9 units · Pre-1974</div></div>
</div>

<div class="card" style="margin-bottom:12px;">
  <div class="card-title">Quasi-Experimental Event Study #1: NYC FARE Act Broker-Fee Ban (June 11, 2025)</div>
  <div class="card-sub">Seasonality-adjusted monthly Building FE + Borough×Bed×Month FE event study comparing historically broker-fee vs historically no-fee/feed buildings (ref = May 2025, controlling for differential winter concession seasonality). Pre-trend Wald p = {fare_pre_p:.3f}.</div>
  <div class="legend">
    <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-1)"></span>Net Effective Rent (% Δ)</span>
    <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-4)"></span>Gross Asking Rent (% Δ)</span>
  </div>
  <div id="fare-ev" style="height:210px;"></div>
</div>

<div class="grid-2">
  <div class="card">
    <div class="card-title">Event Study #2: 2nd Ave Subway (Jan 2017)</div>
    <div class="card-sub">Upper East Side Building FE + Bed×Month FE: rent gain per km reduction in subway walking distance (ref = 2016H2).</div>
    <div id="sas-ev" style="height:210px;"></div>
  </div>
  <div class="card">
    <div class="card-title">Event Study #3: COVID-19 WFH Repricing</div>
    <div class="card-sub">Unit FE + Month FE (2015–2026, ref = 2019): 2BR &amp; 3BR+ space surge, Brooklyn convergence &amp; commute-gradient flattening.</div>
    <div class="legend" style="margin-bottom:4px;">
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-1)"></span>3BR+ vs 1BR</span>
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-2)"></span>2BR vs 1BR</span>
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-3)"></span>BK vs MN</span>
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-5)"></span>+10m Midtown</span>
    </div>
    <div id="wfh-ev" style="height:190px;"></div>
  </div>
</div>
"""
    script = f"""
// 1. FARE Act monthly event study (seasonality-adjusted)
const fareEv = {json.dumps(fare_ev_use)};
(function() {{
  const el = document.getElementById('fare-ev');
  const W = 680, H = 205, ml = 44, mr = 14, mt = 14, mb = 28;
  const xs = fareEv.map(d => d.rel_month);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const xS = m => ml + ((m - minX) / (maxX - minX)) * (W - ml - mr);
  const vals = fareEv.flatMap(d => [(d.net_coef - 1.96*d.net_se)*100, (d.net_coef + 1.96*d.net_se)*100, (d.gross_coef + 1.96*d.gross_se)*100]);
  const minY = Math.floor(Math.min(...vals, -2) / 2) * 2;
  const maxY = Math.ceil(Math.max(...vals, 6) / 2) * 2;
  const yS = v => mt + ((maxY - v) / (maxY - minY)) * (H - mt - mb);

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let y = minY; y <= maxY; y += 2) {{
    const py = yS(y);
    s += `<line x1="${{ml}}" y1="${{py}}" x2="${{W-mr}}" y2="${{py}}" class="${{y===0?'zero-line':'grid-line'}}" />`;
    s += `<text x="${{ml-5}}" y="${{py+3.5}}" text-anchor="end" class="axis-label">${{y>0?'+':''}}${{y}}%</text>`;
  }}
  // Vertical policy line at rel_month = -0.5 (June 11, 2025)
  const xp = xS(-0.5);
  s += `<rect x="${{xp}}" y="${{mt}}" width="${{W-mr-xp}}" height="${{H-mt-mb}}" fill="var(--chart-1)" fill-opacity="0.06" />`;
  s += `<line x1="${{xp}}" y1="${{mt}}" x2="${{xp}}" y2="${{H-mb}}" stroke="var(--destructive)" stroke-width="1.5" stroke-dasharray="4,2" />`;
  s += `<text x="${{xp+5}}" y="${{mt+11}}" font-size="9.5" font-weight="700" fill="var(--destructive)">FARE Act Effective (Jun 11, 2025)</text>`;

  // Gross line
  s += `<polyline points="${{fareEv.map(d => `${{xS(d.rel_month).toFixed(1)}},${{yS(d.gross_coef*100).toFixed(1)}}`).join(' ')}}" fill="none" stroke="var(--chart-4)" stroke-width="1.8" stroke-dasharray="4,2" />`;
  // Net CI band & line
  const top = fareEv.map(d => `${{xS(d.rel_month).toFixed(1)}},${{yS((d.net_coef+1.96*d.net_se)*100).toFixed(1)}}`).join(' ');
  const bot = [...fareEv].reverse().map(d => `${{xS(d.rel_month).toFixed(1)}},${{yS((d.net_coef-1.96*d.net_se)*100).toFixed(1)}}`).join(' ');
  s += `<polygon points="${{top}} ${{bot}}" fill="var(--chart-1)" fill-opacity="0.18" />`;
  s += `<polyline points="${{fareEv.map(d => `${{xS(d.rel_month).toFixed(1)}},${{yS(d.net_coef*100).toFixed(1)}}`).join(' ')}}" fill="none" stroke="var(--chart-1)" stroke-width="2.2" />`;

  fareEv.forEach((d, i) => {{
    if (d.rel_month % 4 === 0) {{
      s += `<text x="${{xS(d.rel_month)}}" y="${{H-8}}" text-anchor="middle" class="axis-label">${{d.ym}}</text>`;
    }}
    s += `<circle cx="${{xS(d.rel_month)}}" cy="${{yS(d.net_coef*100)}}" r="3" fill="var(--chart-1)" class="fpt" data-i="${{i}}" style="cursor:pointer;" />`;
  }});
  s += '</svg>';
  el.innerHTML = s;
  el.querySelectorAll('.fpt').forEach(c => {{
    const d = fareEv[+c.dataset.i];
    c.addEventListener('mousemove', ev => showTip(ev, `<b>${{d.ym}} (t=${{d.rel_month>=0?'+':''}}${{d.rel_month}}m)</b><br/>Net Rent Δ: <span class="mono">${{(d.net_coef*100).toFixed(2)}}% ± ${{(1.96*d.net_se*100).toFixed(2)}}%</span><br/>Gross Rent Δ: <span class="mono">${{(d.gross_coef*100).toFixed(2)}}%</span><br/>Concession Prob Δ: <span class="mono">${{(d.conc_coef*100).toFixed(1)}} pp</span>`));
    c.addEventListener('mouseleave', hideTip);
  }});
}})();

// 2. Second Ave Subway event study
const sasEv = {json.dumps(s2['event_study_halfyear'])};
(function() {{
  const el = document.getElementById('sas-ev');
  const W = 340, H = 205, ml = 42, mr = 12, mt = 14, mb = 28;
  const xS = i => ml + (i / (sasEv.length - 1)) * (W - ml - mr);
  const vals = sasEv.flatMap(d => [(d.coef_per_km - 1.96*d.se_per_km)*100, (d.coef_per_km + 1.96*d.se_per_km)*100]);
  const minY = Math.floor(Math.min(...vals, -4) / 2) * 2;
  const maxY = Math.ceil(Math.max(...vals, 8) / 2) * 2;
  const yS = v => mt + ((maxY - v) / (maxY - minY)) * (H - mt - mb);

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let y = minY; y <= maxY; y += 2) {{
    const py = yS(y);
    s += `<line x1="${{ml}}" y1="${{py}}" x2="${{W-mr}}" y2="${{py}}" class="${{y===0?'zero-line':'grid-line'}}" />`;
    if (y % 4 === 0 || y === 0) s += `<text x="${{ml-5}}" y="${{py+3.5}}" text-anchor="end" class="axis-label">${{y>0?'+':''}}${{y}}%</text>`;
  }}
  const xOpen = xS(5.5);
  s += `<line x1="${{xOpen}}" y1="${{mt}}" x2="${{xOpen}}" y2="${{H-mb}}" stroke="var(--success)" stroke-width="1.5" stroke-dasharray="4,2" />`;
  s += `<text x="${{xOpen+4}}" y="${{mt+11}}" font-size="9" font-weight="700" fill="var(--success)">Q Opens Jan '17</text>`;

  const top = sasEv.map((d,i) => `${{xS(i).toFixed(1)}},${{yS((d.coef_per_km+1.96*d.se_per_km)*100).toFixed(1)}}`).join(' ');
  const bot = [...sasEv].reverse().map((d,j) => `${{xS(sasEv.length-1-j).toFixed(1)}},${{yS((d.coef_per_km-1.96*d.se_per_km)*100).toFixed(1)}}`).join(' ');
  s += `<polygon points="${{top}} ${{bot}}" fill="var(--success)" fill-opacity="0.18" />`;
  s += `<polyline points="${{sasEv.map((d,i) => `${{xS(i).toFixed(1)}},${{yS(d.coef_per_km*100).toFixed(1)}}`).join(' ')}}" fill="none" stroke="var(--success)" stroke-width="2.2" />`;
  sasEv.forEach((d, i) => {{
    if (i % 2 === 0) s += `<text x="${{xS(i)}}" y="${{H-8}}" text-anchor="middle" class="axis-label">${{d.half_year}}</text>`;
    s += `<circle cx="${{xS(i)}}" cy="${{yS(d.coef_per_km*100)}}" r="3.2" fill="var(--success)" class="spt" data-i="${{i}}" style="cursor:pointer;" />`;
  }});
  s += '</svg>';
  el.innerHTML = s;
  el.querySelectorAll('.spt').forEach(c => {{
    const d = sasEv[+c.dataset.i];
    c.addEventListener('mousemove', ev => showTip(ev, `<b>${{d.half_year}}</b><br/>Gain per km subway cut: <span class="mono">${{(d.coef_per_km*100).toFixed(2)}}% ± ${{(1.96*d.se_per_km*100).toFixed(2)}}%</span>`));
    c.addEventListener('mouseleave', hideTip);
  }});
}})();

// 3. COVID-19 WFH tracks
const wfh = {json.dumps(s3['tracks'])};
(function() {{
  const el = document.getElementById('wfh-ev');
  const W = 340, H = 186, ml = 40, mr = 12, mt = 10, mb = 26;
  const yrs = wfh['bed_2'].map(d => d.year);
  const xS = y => ml + ((y - 2015) / (2026 - 2015)) * (W - ml - mr);
  const series = [
    ['bed_3p', 'var(--chart-1)', '3BR+ vs 1BR'],
    ['bed_2', 'var(--chart-2)', '2BR vs 1BR'],
    ['boro_bk', 'var(--chart-3)', 'Brooklyn vs MN'],
    ['gtfs_mid_10m', 'var(--chart-5)', '+10m Midtown Commute'],
  ];
  const allV = series.flatMap(([k]) => wfh[k].map(d => d.coef*100));
  const minY = Math.floor(Math.min(...allV, -4) / 4) * 4;
  const maxY = Math.ceil(Math.max(...allV, 12) / 4) * 4;
  const yS = v => mt + ((maxY - v) / (maxY - minY)) * (H - mt - mb);

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let y = minY; y <= maxY; y += 4) {{
    const py = yS(y);
    s += `<line x1="${{ml}}" y1="${{py}}" x2="${{W-mr}}" y2="${{py}}" class="${{y===0?'zero-line':'grid-line'}}" />`;
    s += `<text x="${{ml-5}}" y="${{py+3.5}}" text-anchor="end" class="axis-label">${{y>0?'+':''}}${{y}}%</text>`;
  }}
  const xc = xS(2020);
  s += `<line x1="${{xc}}" y1="${{mt}}" x2="${{xc}}" y2="${{H-mb}}" stroke="var(--warning)" stroke-width="1.3" stroke-dasharray="3,2" />`;
  series.forEach(([k, col, lbl]) => {{
    const arr = wfh[k];
    s += `<polyline points="${{arr.map(d => `${{xS(d.year).toFixed(1)}},${{yS(d.coef*100).toFixed(1)}}`).join(' ')}}" fill="none" stroke="${{col}}" stroke-width="2" />`;
    arr.forEach((d, idx) => {{
      s += `<circle cx="${{xS(d.year)}}" cy="${{yS(d.coef*100)}}" r="2.6" fill="${{col}}" class="wpt" data-k="${{k}}" data-lbl="${{lbl}}" data-i="${{idx}}" style="cursor:pointer;" />`;
    }});
  }});
  [2016, 2018, 2020, 2022, 2024, 2026].forEach(y => {{
    s += `<text x="${{xS(y)}}" y="${{H-7}}" text-anchor="middle" class="axis-label">${{y}}</text>`;
  }});
  s += '</svg>';
  el.innerHTML = s;
  el.querySelectorAll('.wpt').forEach(c => {{
    const d = wfh[c.dataset.k][+c.dataset.i];
    c.addEventListener('mousemove', ev => showTip(ev, `<b>${{c.dataset.lbl}} (${{d.year}})</b><br/>vs 2019: <span class="mono">${{(d.coef*100).toFixed(2)}}% ± ${{(1.96*d.se*100).toFixed(2)}}%</span>`));
    c.addEventListener('mouseleave', hideTip);
  }});
}})();
"""
    p = VISUAL_OUT_DIR / "04_natural_experiments_event_studies.html"
    p.write_text(_wrap_html(body, script))
    return p


def build_05_spatial_and_wfh_maps(scm: dict[str, Any]) -> Path:
    raw_cells = scm["spatial_maps"]["cells"]
    params = scm["parameters"]
    bk26 = float(params.get("bk_t_2026.5", params.get("bk_t_2026.0", {"mean": 0.0}))["mean"])
    qn26 = float(params.get("qn_t_2026.5", params.get("qn_t_2026.0", {"mean": 0.0}))["mean"])

    # Combine 2D WFH GP drift + borough 2019->2026 trajectory and center at building-weighted MBQ mean
    tot_wfh = [
        c["wfh_2019_2026_log_shift"] + (bk26 if c["boro"] == "BK" else (qn26 if c["boro"] == "QN" else 0.0))
        for c in raw_cells
    ]
    w_sum = sum(c["n_bldgs"] for c in raw_cells)
    wfh_mean = sum(v * c["n_bldgs"] for v, c in zip(tot_wfh, raw_cells)) / max(w_sum, 1)
    cells = [
        {**c, "wfh_rel_log_shift": float(v - wfh_mean)}
        for c, v in zip(raw_cells, tot_wfh)
    ]
    cells_json = json.dumps(cells)

    body = f"""
<div class="grid-2">
  <div class="card">
    <div class="card-title">Pure Location Structural Rent Field S(x, y)</div>
    <div class="card-sub">Multi-scale 2D Matérn-3/2 GP + Neighborhood RE across Manhattan, Brooklyn &amp; Queens ({len(cells):,} populated ~450m cells, relative to MBQ median, holding unit &amp; building traits constant).</div>
    <div id="map-loc" style="height:330px;"></div>
  </div>
  <div class="card">
    <div class="card-title">2019 → 2026 Post-COVID WFH Spatial Drift ΔS(x, y)</div>
    <div class="card-sub">Total spatiotemporal appreciation (2D GP + borough curve) centered at the MBQ mean — Williamsburg/Greenpoint (+14 lp) &amp; Brownstone BK surged while Outer Queens (−14 lp) lagged.</div>
    <div id="map-wfh" style="height:330px;"></div>
  </div>
</div>
"""
    script = f"""
const cells = {cells_json};
function lerpColor(t, stops) {{
  t = Math.max(0, Math.min(1, t));
  const scaled = t * (stops.length - 1);
  const idx = Math.min(Math.floor(scaled), stops.length - 2);
  const f = scaled - idx;
  const c0 = stops[idx], c1 = stops[idx + 1];
  const r = Math.round(c0[0] + f * (c1[0] - c0[0]));
  const g = Math.round(c0[1] + f * (c1[1] - c0[1]));
  const b = Math.round(c0[2] + f * (c1[2] - c0[2]));
  return `rgb(${{r}},${{g}},${{b}})`;
}}
const viridisLike = [[45,55,140],[38,130,142],[53,183,121],[210,200,55],[240,95,45]];
const divScale = [[59,130,246],[147,197,253],[215,215,215],[251,146,60],[220,38,38]];

function drawMap(containerId, field, vmin, vmax, stops, titleFmt) {{
  const el = document.getElementById(containerId);
  const W = 340, H = 325, pad = 12;
  const lons = cells.map(c => c.lon), lats = cells.map(c => c.lat);
  const minLon = Math.min(...lons), maxLon = Math.max(...lons);
  const minLat = Math.min(...lats), maxLat = Math.max(...lats);
  // Preserve NYC aspect ratio (cos(40.75) = 0.757)
  const spanX = (maxLon - minLon) * 0.757, spanY = (maxLat - minLat);
  const scale = Math.min((W - 2*pad)/spanX, (H - 36 - pad)/spanY);
  const ox = (W - spanX * scale) / 2;
  const oy = pad;
  const px = lon => ox + (lon - minLon) * 0.757 * scale;
  const py = lat => oy + (maxLat - lat) * scale;

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  cells.forEach((c, i) => {{
    const t = (c[field] - vmin) / (vmax - vmin);
    const col = lerpColor(t, stops);
    const r = Math.min(3.4, 1.5 + Math.log10(c.n_bldgs) * 0.9);
    s += `<circle cx="${{px(c.lon).toFixed(1)}}" cy="${{py(c.lat).toFixed(1)}}" r="${{r.toFixed(1)}}" fill="${{col}}" fill-opacity="0.88" class="mcell" data-f="${{field}}" data-i="${{i}}" style="cursor:pointer;" />`;
  }});
  // Color bar legend
  const bx = 50, bw = W - 100, by = H - 20;
  for (let k = 0; k < 40; k++) {{
    s += `<rect x="${{bx + k*(bw/40)}}" y="${{by}}" width="${{bw/40 + 0.6}}" height="8" fill="${{lerpColor(k/39, stops)}}" />`;
  }}
  s += `<text x="${{bx}}" y="${{by-3}}" class="axis-label">${{titleFmt(vmin)}}</text>`;
  s += `<text x="${{bx+bw/2}}" y="${{by-3}}" text-anchor="middle" class="axis-label">${{titleFmt((vmin+vmax)/2)}}</text>`;
  s += `<text x="${{bx+bw}}" y="${{by-3}}" text-anchor="end" class="axis-label">${{titleFmt(vmax)}}</text>`;
  s += '</svg>';
  el.innerHTML = s;
  el.querySelectorAll('.mcell').forEach(node => {{
    const c = cells[+node.dataset.i];
    node.addEventListener('mousemove', ev => showTip(ev, `<b>${{c.hood}} (${{c.boro}})</b><br/>Buildings in cell: <span class="mono">${{c.n_bldgs}}</span><br/>Location Rent Premium: <span class="mono">${{((Math.exp(c.spatial_log_premium)-1)*100)>=0?'+':''}}${{((Math.exp(c.spatial_log_premium)-1)*100).toFixed(1)}}%</span><br/>2019→2026 WFH Drift (vs NYC): <span class="mono">${{(c.wfh_rel_log_shift*100)>=0?'+':''}}${{(c.wfh_rel_log_shift*100).toFixed(1)}} lp</span><br/>COVID 2020 Shock: <span class="mono">${{(c.covid_2020_log_shock*100).toFixed(1)}} lp</span>`));
    node.addEventListener('mouseleave', hideTip);
  }});
}}
drawMap('map-loc', 'spatial_log_premium', -0.14, 0.44, viridisLike, v => (v>=0?'+':'') + Math.round((Math.exp(v)-1)*100) + '%');
drawMap('map-wfh', 'wfh_rel_log_shift', -0.14, 0.14, divScale, v => (v>=0?'+':'') + Math.round(v*100) + 'lp');
"""
    p = VISUAL_OUT_DIR / "05_nyc_spatial_and_wfh_maps.html"
    p.write_text(_wrap_html(body, script))
    return p


def build_06_search_and_oos(search: dict[str, Any], oos: dict[str, Any]) -> Path:
    curve = search["nonparametric_overpricing_curve"]
    wu_s = search["within_unit_causal_search_slopes"]
    expA = oos["experiment_A_structural_splits"]
    expB = oos["experiment_B_oot_2026"]["M2_full_scm_student_t_het"]

    def _row_html(name: str, split_name: str, d: dict[str, Any], bold: bool = False) -> str:
        st = "font-weight:700;" if bold else ""
        return (
            f"<tr style='{st}'><td class='txt'>{name}</td><td class='txt'>{split_name}</td>"
            f"<td>{d['rmse_log']:.4f}</td><td>{d['mdape_pct']:.2f}%</td>"
            f"<td>{d['r2']:.4f}</td><td>{d['elpd_mean']:+.3f}</td><td>{100*d['cov95']:.1f}%</td></tr>"
        )

    tbl_rows = "".join([
        _row_html("M0 Naive OLS", "Out-of-Building (10% Lots)", expA["M0_naive_ols"]["oob_unseen_buildings"]),
        _row_html("M1 Hier Gaussian CRE", "Out-of-Building (10% Lots)", expA["M1_hier_gaussian_homosked_cre"]["oob_unseen_buildings"]),
        _row_html("M2 Full Student-t SCM", "Out-of-Building (10% Lots)", expA["M2_full_scm_student_t_het"]["oob_unseen_buildings"], bold=True),
        _row_html("M0 Naive OLS", "Out-of-Unit (Seen Bldg)", expA["M0_naive_ols"]["oou_within_building"]),
        _row_html("M2 Full Student-t SCM", "Out-of-Unit (Seen Bldg)", expA["M2_full_scm_student_t_het"]["oou_within_building"], bold=True),
        _row_html("M0 Naive OLS", "Within-Unit Future", expA["M0_naive_ols"]["within_unit_future"]),
        _row_html("M2 Full Student-t SCM", "Within-Unit Future", expA["M2_full_scm_student_t_het"]["within_unit_future"], bold=True),
        _row_html("M2 Full Student-t SCM", "Out-of-Time 2026 (All)", expB["all_2026"], bold=True),
        _row_html("M2 Full Student-t SCM", "Out-of-Time 2026 (Seen Unit)", expB["2026_seen_unit"], bold=True),
    ])

    body = f"""
<div class="card" style="margin-bottom:12px;">
  <div class="card-title">Structural Search &amp; Pricing Friction: Causal Response to Initial Overpricing δ₀ = log(P₀ / R*)</div>
  <div class="card-sub">Within-unit FE (+10% initial overpricing on the same apartment): +{wu_s['dom_days']['overpricing_slope_per_10pct']:.1f} Days on Market, +{100*wu_s['had_price_cut']['overpricing_slope_per_10pct']:.1f}pp Price Cut Risk, +{100*wu_s['is_delisted']['overpricing_slope_per_10pct']:.1f}pp Delisting Risk.</div>
  <div class="legend">
    <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-1)"></span>Mean Days on Market (Left)</span>
    <span class="legend-item"><span class="swatch-dot" style="background:var(--destructive)"></span>Price-Cut Probability % (Right)</span>
    <span class="legend-item"><span class="swatch-dot" style="background:var(--warning)"></span>Delisting Failure % (Right)</span>
  </div>
  <div id="search-chart" style="height:215px;"></div>
</div>

<div class="card">
  <div class="card-title">Strict Zero-Leakage 4-Split Out-of-Sample Generalization &amp; Posterior Calibration</div>
  <div class="card-sub">All splits evaluated strictly out-of-sample (unseen BBLs, unseen units, repeat future listings, and forward-looking 2026 forecast trained ≤ 2025). Ideal 95% empirical coverage = 95.0%.</div>
  <table class="data-tbl">
    <thead>
      <tr><th>Model</th><th>Holdout Regime</th><th>RMSE (log)</th><th>MdAPE</th><th>R²</th><th>ELPD</th><th>95% Cov</th></tr>
    </thead>
    <tbody>{tbl_rows}</tbody>
  </table>
</div>
"""
    script = f"""
const curve = {json.dumps(curve)};
(function() {{
  const el = document.getElementById('search-chart');
  const W = 680, H = 210, ml = 46, mr = 46, mt = 14, mb = 28;
  const xs = curve.map(d => d.delta0_mean * 100);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const xS = v => ml + ((v - minX) / (maxX - minX)) * (W - ml - mr);
  const maxDom = Math.ceil(Math.max(...curve.map(d => d.mean_dom), 50) / 10) * 10;
  const yDom = v => mt + ((maxDom - v) / maxDom) * (H - mt - mb);
  const maxP = Math.ceil(Math.max(...curve.map(d => Math.max(d.p_price_cut, d.p_delisted) * 100), 50) / 10) * 10;
  const yProb = v => mt + ((maxP - v) / maxP) * (H - mt - mb);

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let k = 0; k <= 4; k++) {{
    const dv = (maxDom / 4) * k, pv = (maxP / 4) * k;
    const py = yDom(dv);
    s += `<line x1="${{ml}}" y1="${{py}}" x2="${{W-mr}}" y2="${{py}}" class="grid-line" />`;
    s += `<text x="${{ml-5}}" y="${{py+3.5}}" text-anchor="end" class="axis-label" fill="var(--chart-1)">${{Math.round(dv)}}d</text>`;
    s += `<text x="${{W-mr+5}}" y="${{py+3.5}}" text-anchor="start" class="axis-label" fill="var(--destructive)">${{Math.round(pv)}}%</text>`;
  }}
  const x0 = xS(0);
  s += `<line x1="${{x0}}" y1="${{mt}}" x2="${{x0}}" y2="${{H-mb}}" class="zero-line" />`;
  s += `<text x="${{x0+4}}" y="${{mt+11}}" font-size="9.2" fill="var(--muted-foreground)">Fair Market Rent (δ₀ = 0%)</text>`;

  s += `<polyline points="${{curve.map(d => `${{xS(d.delta0_mean*100).toFixed(1)}},${{yDom(d.mean_dom).toFixed(1)}}`).join(' ')}}" fill="none" stroke="var(--chart-1)" stroke-width="2.3" />`;
  s += `<polyline points="${{curve.map(d => `${{xS(d.delta0_mean*100).toFixed(1)}},${{yProb(d.p_price_cut*100).toFixed(1)}}`).join(' ')}}" fill="none" stroke="var(--destructive)" stroke-width="2" />`;
  s += `<polyline points="${{curve.map(d => `${{xS(d.delta0_mean*100).toFixed(1)}},${{yProb(d.p_delisted*100).toFixed(1)}}`).join(' ')}}" fill="none" stroke="var(--warning)" stroke-width="1.8" stroke-dasharray="4,2" />`;

  curve.forEach((d, i) => {{
    const cx = xS(d.delta0_mean * 100);
    s += `<circle cx="${{cx}}" cy="${{yDom(d.mean_dom)}}" r="3.2" fill="var(--chart-1)" class="spt" data-i="${{i}}" style="cursor:pointer;" />`;
    s += `<circle cx="${{cx}}" cy="${{yProb(d.p_price_cut*100)}}" r="2.8" fill="var(--destructive)" class="spt" data-i="${{i}}" style="cursor:pointer;" />`;
  }});
  [-15, -10, -5, 0, 5, 10, 15, 20].forEach(t => {{
    if (t >= minX - 1 && t <= maxX + 1) {{
      s += `<text x="${{xS(t)}}" y="${{H-8}}" text-anchor="middle" class="axis-label">${{t>0?'+':''}}${{t}}%</text>`;
    }}
  }});
  s += '</svg>';
  el.innerHTML = s;
  el.querySelectorAll('.spt').forEach(c => {{
    const d = curve[+c.dataset.i];
    c.addEventListener('mousemove', ev => showTip(ev, `<b>Initial Markup δ₀ = ${{(d.delta0_mean*100)>=0?'+':''}}${{(d.delta0_mean*100).toFixed(1)}}% (n=${{d.n.toLocaleString()}})</b><br/>Mean DOM: <span class="mono">${{d.mean_dom.toFixed(1)}} days</span> (med ${{d.median_dom.toFixed(0)}}d)<br/>Price Cut Prob: <span class="mono">${{(100*d.p_price_cut).toFixed(1)}}%</span><br/>Concession Prob: <span class="mono">${{(100*d.p_concession).toFixed(1)}}%</span><br/>Delisted Risk: <span class="mono">${{(100*d.p_delisted).toFixed(1)}}%</span><br/>Realized Net / R*: <span class="mono">${{(100*d.realized_net_to_rstar).toFixed(1)}}%</span>`));
    c.addEventListener('mouseleave', hideTip);
  }});
}})();
"""
    p = VISUAL_OUT_DIR / "06_search_equilibrium_and_oos.html"
    p.write_text(_wrap_html(body, script))
    return p


def build_07_market_index_and_triangulation(
    scm: dict[str, Any],
    sens_gross: dict[str, Any] | None,
    sens_init: dict[str, Any] | None,
    sens_rented: dict[str, Any] | None,
    causal: dict[str, Any],
) -> Path:
    params = scm["parameters"]
    # Extract monthly market index (2014-01..2026-12, anchored at 2019-01 = 0)
    months = []
    for m_idx in range(156):
        yr = 2014 + m_idx // 12
        mo = m_idx % 12 + 1
        key = f"month_{yr}_{mo:02d}"
        if m_idx == 60:
            val, lo, hi = 0.0, 0.0, 0.0
        elif key in params:
            val = params[key]["mean"]
            lo = params[key]["ci95_lo"]
            hi = params[key]["ci95_hi"]
        else:
            continue
        # Interpolate BK and QN semi-annual deviation knots (2014.0..2026.95)
        yf = yr + (mo - 0.5) / 12.0
        bk_dev = _interp_seg_curve(params, "bk_t_", yf)
        qn_dev = _interp_seg_curve(params, "qn_t_", yf)
        months.append({
            "ym": f"{yr}-{mo:02d}",
            "yf": yf,
            "mn": float(100.0 * math.exp(val)),
            "mn_lo": float(100.0 * math.exp(lo)),
            "mn_hi": float(100.0 * math.exp(hi)),
            "bk": float(100.0 * math.exp(val + bk_dev)),
            "qn": float(100.0 * math.exp(val + qn_dev)),
        })

    # Build outcome sensitivity & quasi-experimental triangulation table
    qe = causal["quasi_experiments"]
    tri_specs = [
        ("In-Unit Laundry (Within-Unit)", "tv_in_unit_laundry__within_unit", qe["study_4_within_unit_upgrades"]["in_unit_laundry"]["att_pct"]),
        ("Dishwasher (Within-Unit)", "tv_dishwasher__within_unit", qe["study_4_within_unit_upgrades"]["dishwasher"]["att_pct"]),
        ("Gut Renovation (Within-Unit)", "tv_gut_renovated__within_unit", qe["study_4_within_unit_upgrades"]["gut_renovated"]["att_pct"]),
        ("Walk-up Floor 5 vs Floor 2", "floor_wu_5", None),
        ("Elevator Floor 26–35 vs Floor 2", "floor_el_26_35", None),
        ("Elevator Floor 36+ vs Floor 2", "floor_el_36p", None),
        ("2nd Full Bathroom", "unit_full_bath_2", None),
        ("Private Terrace", "unit_terrace", None),
        ("Major Park Frontage (<50m)", "urban_major_park_front_50m", qe["study_5_rdds"]["spatial_rdd_major_park"]["0_50m_frontage"]["pct"]),
        ("Elevated Subway Track (<40m)", "urban_elev_track_40m", qe["study_5_rdds"]["spatial_rdd_elevated_rail_noise"]["0_40m"]["pct"]),
        ("Through Truck Route (<35m)", "urban_through_truck_35m", qe["study_5_rdds"]["spatial_rdd_through_truck_route"]["0_35m_directly_on"]["pct"]),
        ("LPC Historic District", "urban_historic_district", qe["study_5_rdds"]["spatial_rdd_historic_district_border"]["pct"]),
        ("FARE Act Fee Pass-Through", "fare_act_x_fee_exposure", qe["study_1_fare_act"]["did_specs"].get("unit_fe_continuous_season_adj", qe["study_1_fare_act"]["did_specs"]["unit_fe_continuous"])["log_latest_net"]["pct_effect"]),
    ]

    def _pct(d: dict[str, Any] | None, k: str) -> str:
        if d is None or k not in d.get("parameters", {}):
            return "—"
        v = (math.exp(d["parameters"][k]["mean"]) - 1.0) * 100.0
        return f"{v:+.2f}%"

    trows = []
    for lbl, k, qe_val in tri_specs:
        qe_s = f"{qe_val:+.2f}%" if qe_val is not None else "—"
        trows.append(
            f"<tr><td class='txt'>{lbl}</td>"
            f"<td style='font-weight:700;'>{_pct(scm, k)}</td>"
            f"<td>{_pct(sens_gross, k)}</td>"
            f"<td>{_pct(sens_init, k)}</td>"
            f"<td>{_pct(sens_rented, k)}</td>"
            f"<td style='color:var(--chart-1); font-weight:600;'>{qe_s}</td></tr>"
        )

    body = f"""
<div class="card" style="margin-bottom:12px;">
  <div class="card-title">Quality-Adjusted Structural NYC Rent Index by Borough (2014–2026, Jan 2019 = 100)</div>
  <div class="card-sub">Pure composition-adjusted structural market trajectory controlling for unit/building random effects, 2D spatial field, layout &amp; amenities. Shaded vertical markers highlight HSTPA ('19), COVID-19 ('20) &amp; FARE Act ('25).</div>
  <div class="legend">
    <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-1)"></span>Manhattan</span>
    <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-2)"></span>Brooklyn</span>
    <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-3)"></span>Queens</span>
  </div>
  <div id="mkt-idx" style="height:220px;"></div>
</div>

<div class="card">
  <div class="card-title">Outcome-Definition Sensitivity &amp; Quasi-Experimental Triangulation Audit</div>
  <div class="card-sub">Checking structural invariance across Net Effective Rent (main), Gross Final Ask, Initial Ask, RENTED-only subset (collider check), and independent Quasi-Experimental DiD / RDD estimates.</div>
  <table class="data-tbl">
    <thead>
      <tr><th>Causal Parameter</th><th>Main (Net)</th><th>Gross Ask</th><th>Initial Ask</th><th>RENTED Only</th><th>Quasi-Exp (DiD/RDD)</th></tr>
    </thead>
    <tbody>{''.join(trows)}</tbody>
  </table>
</div>
"""
    script = f"""
const mdata = {json.dumps(months)};
(function() {{
  const el = document.getElementById('mkt-idx');
  const W = 680, H = 215, ml = 42, mr = 14, mt = 14, mb = 26;
  const xS = yf => ml + ((yf - 2014) / (2027 - 2014)) * (W - ml - mr);
  const allY = mdata.flatMap(d => [d.mn, d.bk, d.qn]);
  const minY = Math.floor(Math.min(...allY, 80) / 10) * 10;
  const maxY = Math.ceil(Math.max(...allY, 145) / 10) * 10;
  const yS = v => mt + ((maxY - v) / (maxY - minY)) * (H - mt - mb);

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let y = minY; y <= maxY; y += 10) {{
    const py = yS(y);
    s += `<line x1="${{ml}}" y1="${{py}}" x2="${{W-mr}}" y2="${{py}}" class="${{y===100?'zero-line':'grid-line'}}" />`;
    if (y % 20 === 0 || y === 100) s += `<text x="${{ml-5}}" y="${{py+3.5}}" text-anchor="end" class="axis-label">${{y}}</text>`;
  }}
  [[2019.45,'HSTPA','var(--muted-foreground)'],[2020.2,'COVID','var(--destructive)'],[2025.44,'FARE Act','var(--warning)']].forEach(([yr, lbl, col]) => {{
    const xp = xS(yr);
    s += `<line x1="${{xp}}" y1="${{mt}}" x2="${{xp}}" y2="${{H-mb}}" stroke="${{col}}" stroke-width="1.2" stroke-dasharray="3,2" />`;
    s += `<text x="${{xp+3}}" y="${{mt+10}}" font-size="8.8" font-weight="600" fill="${{col}}">${{lbl}}</text>`;
  }});
  [['qn','var(--chart-3)'],['bk','var(--chart-2)'],['mn','var(--chart-1)']].forEach(([k, col]) => {{
    s += `<polyline points="${{mdata.map(d => `${{xS(d.yf).toFixed(1)}},${{yS(d[k]).toFixed(1)}}`).join(' ')}}" fill="none" stroke="${{col}}" stroke-width="2.1" />`;
  }});
  // Invisible hover columns per quarter for smooth tooltip
  mdata.forEach((d, i) => {{
    if (i % 2 === 0) {{
      const cx = xS(d.yf);
      s += `<rect x="${{cx-4}}" y="${{mt}}" width="8" height="${{H-mt-mb}}" fill="transparent" class="mcol" data-i="${{i}}" style="cursor:crosshair;" />`;
    }}
  }});
  for (let y = 2014; y <= 2026; y += 2) {{
    s += `<text x="${{xS(y)}}" y="${{H-7}}" text-anchor="middle" class="axis-label">${{y}}</text>`;
  }}
  s += '</svg>';
  el.innerHTML = s;
  el.querySelectorAll('.mcol').forEach(r => {{
    const d = mdata[+r.dataset.i];
    r.addEventListener('mousemove', ev => showTip(ev, `<b>${{d.ym}} (Jan 2019 = 100)</b><br/>Manhattan: <span class="mono">${{d.mn.toFixed(1)}}</span><br/>Brooklyn: <span class="mono">${{d.bk.toFixed(1)}}</span><br/>Queens: <span class="mono">${{d.qn.toFixed(1)}}</span>`));
    r.addEventListener('mouseleave', hideTip);
  }});
}})();
"""
    p = VISUAL_OUT_DIR / "07_market_index_and_triangulation.html"
    p.write_text(_wrap_html(body, script))
    return p


def _interp_seg_curve(params: dict[str, Any], prefix: str, yf: float) -> float:
    pts = [(2019.0, 0.0)]
    for k, v in params.items():
        if k.startswith(prefix):
            try:
                pts.append((float(k[len(prefix):]), float(v["mean"])))
            except ValueError:
                pass
    pts.sort()
    if yf <= pts[0][0]:
        return pts[0][1]
    if yf >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 <= yf <= x1:
            t = (yf - x0) / max(x1 - x0, 1e-9)
            return y0 + t * (y1 - y0)
    return 0.0


def build_all_visuals() -> list[Path]:
    ensure_output_dirs()
    with open(MODEL_OUT_DIR / "scm_M2_full_scm_net.json") as f:
        scm = json.load(f)
    with open(MODEL_OUT_DIR / "causal_studies.json") as f:
        causal = json.load(f)
    with open(MODEL_OUT_DIR / "search_equilibrium_M2_full_scm_net.json") as f:
        search = json.load(f)
    with open(MODEL_OUT_DIR / "oos_benchmarks.json") as f:
        oos = json.load(f)

    def _opt(name: str) -> dict[str, Any] | None:
        fp = MODEL_OUT_DIR / name
        return json.load(open(fp)) if fp.exists() else None

    paths = [
        build_01_dag_and_variance(scm),
        build_02_causal_forest_and_confounding(scm),
        build_03_floor_elevator_and_mediation(scm, causal),
        build_04_natural_experiments(causal),
        build_05_spatial_and_wfh_maps(scm),
        build_06_search_and_oos(search, oos),
        build_07_market_index_and_triangulation(
            scm,
            _opt("scm_M3_sens_gross_ask.json"),
            _opt("scm_M3_sens_initial_ask.json"),
            _opt("scm_M3_sens_rented_only.json"),
            causal,
        ),
    ]
    for p in paths:
        print(f"Built visual: {p}")
    return paths


if __name__ == "__main__":
    build_all_visuals()
