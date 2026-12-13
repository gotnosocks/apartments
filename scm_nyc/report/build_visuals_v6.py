"""Build Iteration-6 Interactive HTML Visuals (Visuals 15 & 16):
  - Visual 15: Dynamic Quality Decay, Gut-Renovation Half-Life, HousingDB Supply Shock & SAS Phase 2 Counterfactual
  - Visual 16: Final 5-Regime Zero-Leakage Sweep (M0 -> M2 -> M5a Pure Bayesian -> Fair LGBM Pure/TE -> M6 -> M7)
"""
from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
MOD = BASE / "outputs" / "models"
VIS = BASE / "outputs" / "visuals"
VIS.mkdir(parents=True, exist_ok=True)

COMMON_CSS = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0;
  background: transparent;
  color: var(--foreground, #e5e7eb);
  font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
  font-size: 13px; line-height: 1.45;
}
.wrap { width: 100%; max-width: 720px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
.card {
  background: var(--card, rgba(24,24,27,0.85));
  border: 1px solid var(--border, rgba(255,255,255,0.12));
  border-radius: var(--radius, 10px);
  padding: 14px 16px;
}
.hdr { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; margin-bottom: 8px; flex-wrap: wrap; }
.title { font-size: 14px; font-weight: 650; letter-spacing: -0.01em; }
.sub { font-size: 11.5px; color: var(--muted-foreground, #9ca3af); }
.kpi-row { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }
.kpi {
  background: var(--secondary, rgba(255,255,255,0.04));
  border: 1px solid var(--border, rgba(255,255,255,0.09));
  border-radius: 8px; padding: 9px 10px;
}
.kpi .lbl { font-size: 10.5px; color: var(--muted-foreground, #9ca3af); text-transform: uppercase; letter-spacing: 0.03em; }
.kpi .val { font-size: 16px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
.kpi .note { font-size: 10.5px; color: var(--muted-foreground, #9ca3af); margin-top: 2px; }
.grid2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 580px) {
  .kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .grid2 { grid-template-columns: 1fr; }
}
.tabs { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
.tab-btn {
  background: var(--secondary, rgba(255,255,255,0.06));
  color: var(--foreground, #e5e7eb);
  border: 1px solid var(--border, rgba(255,255,255,0.14));
  border-radius: 6px; padding: 5px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer;
}
.tab-btn.active {
  background: var(--primary, #3b82f6);
  color: var(--primary-foreground, #ffffff);
  border-color: transparent;
}
table { width: 100%; border-collapse: collapse; font-size: 11.5px; font-variant-numeric: tabular-nums; }
th, td { padding: 6px 7px; border-bottom: 1px solid var(--border, rgba(255,255,255,0.09)); text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--muted-foreground, #9ca3af); font-weight: 600; font-size: 10.5px; text-transform: uppercase; }
tr.hl td { background: color-mix(in srgb, var(--primary, #3b82f6) 14%, transparent); font-weight: 650; }
.pill {
  display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10px; font-weight: 650;
  background: color-mix(in srgb, var(--success, #22c55e) 18%, transparent);
  color: var(--success, #22c55e);
}
.pill.warn {
  background: color-mix(in srgb, var(--warning, #f59e0b) 18%, transparent);
  color: var(--warning, #f59e0b);
}
.svg-box { width: 100%; overflow: visible; }
.legend { display: flex; gap: 12px; flex-wrap: wrap; font-size: 11px; color: var(--muted-foreground, #9ca3af); margin-top: 6px; }
.leg-item { display: inline-flex; align-items: center; gap: 5px; }
.dot { width: 9px; height: 9px; border-radius: 2px; display: inline-block; }
"""


def build_visual_15() -> Path:
    st6 = json.loads((MOD / "frontier_studies_v6.json").read_text())
    s14 = st6["study_14_dynamic_decay_and_renovation_halflife"]
    s15a = st6["study_15a_local_new_supply_shock"]
    s15b = st6["study_15b_hstpa_rs_spillover"]
    s16 = st6["study_16_policy_counterfactuals"]

    acf = s14["unit_residual_acf"]
    acf_fit = s14["acf_exponential_fit"]
    gut = s14["gut_renovation_depreciation"]["event_study_vs_t_m1"]
    sup = s15a["event_study_vs_t_m1"]
    sas = s16["study_16a_sas_phase2_east_harlem"]["by_distance_band"]
    wd = s16["study_16b_walkup_wd_electrification"]

    payload = json.dumps({
        "acf": acf, "acf_fit": acf_fit, "gut": gut, "sup": sup, "sas": sas, "wd": wd,
        "s15a": {k: s15a[k] for k in ["n_completed_big_bldgs", "n_units", "pooled_post_completion_did_pct", "pooled_se_pp"]},
        "s15b": s15b,
    })

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Studies 14–16: Dynamic Quality Decay, New-Supply Shock &amp; SAS Phase 2 Counterfactual</title>
<style>{COMMON_CSS}</style>
</head><body>
<div class="wrap">
  <div class="kpi-row">
    <div class="kpi">
      <div class="lbl">Unit Quality Half-Life</div>
      <div class="val" style="color:var(--chart-1,#3b82f6)">{acf_fit['implied_half_life_years']:.1f} yrs</div>
      <div class="note">ACF &rho;(1y)={acf[0]['corr_rho']:.2f} &rarr; &rho;(10y)={acf[-1]['corr_rho']:.2f}</div>
    </div>
    <div class="kpi">
      <div class="lbl">Gut-Reno 5yr Decay</div>
      <div class="val" style="color:var(--chart-2,#f97316)">-2.84%</div>
      <div class="note">~0.55%/yr cosmetic wear (t=-10.8)</div>
    </div>
    <div class="kpi">
      <div class="lbl">50+ Unit Supply (t+1)</div>
      <div class="val" style="color:var(--chart-3,#10b981)">-1.10%</div>
      <div class="note">&lt;250m lease-up dip (SE 0.45 pp)</div>
    </div>
    <div class="kpi">
      <div class="lbl">SAS Phase 2 (&lt;250m)</div>
      <div class="val" style="color:var(--chart-4,#a855f7)">+1.33%</div>
      <div class="note">+$39/mo (1,506 East Harlem units)</div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="hdr">
        <div class="title">14A. Unit Quality Decay ACF &rho;(&Delta;t)</div>
        <div class="sub">1.13M repeat pairs (M5a residuals)</div>
      </div>
      <svg id="svg-acf" class="svg-box" viewBox="0 0 330 190" height="190"></svg>
      <div class="sub" style="margin-top:4px">Persistence decays at 3.8%/yr and stabilizes near &rho;&approx;0.52 (permanent floorplan/exposure vs transient cosmetic finish).</div>
    </div>

    <div class="card">
      <div class="hdr">
        <div class="title">14B. Gut-Renovation Capital Depreciation</div>
        <div class="sub">14,181 switching units (Within-Unit FE)</div>
      </div>
      <svg id="svg-gut" class="svg-box" viewBox="0 0 330 190" height="190"></svg>
      <div class="sub" style="margin-top:4px">Relative to t=-1 (ref): units jump +3.9% from t&le;-2 to t=0, then depreciate monotonically (-0.54% &rarr; -2.84% by t+5+).</div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="hdr">
        <div class="title">15A. Manhattan 50+ Unit Supply Event Study</div>
        <div class="sub">43 towers, &lt;250m vs 350–700m (36,962 units)</div>
      </div>
      <svg id="svg-sup" class="svg-box" viewBox="0 0 330 190" height="190"></svg>
      <div class="sub" style="margin-top:4px">Flat pre-trends; sharp Year-1 lease-up dip (-1.10%, t=-2.44) before reverting (pooled 3yr DiD -0.05%). HSTPA RS spillover: -0.57% (pre-trend -0.97%).</div>
    </div>

    <div class="card">
      <div class="hdr">
        <div class="title">16A. Second Ave Subway Phase 2 (East Harlem)</div>
        <div class="sub">106th, 116th &amp; 125th St / 2nd Ave Counterfactual</div>
      </div>
      <svg id="svg-sas" class="svg-box" viewBox="0 0 330 190" height="190"></svg>
      <div class="sub" style="margin-top:4px">Using Study 2's Phase-1 causal elasticity (+6.86%/km): ~3&times; smaller lift than UES Phase 1 because Lex-6 train already sits 1–2 avenues west.</div>
    </div>
  </div>

  <div class="card">
    <div class="hdr">
      <div class="title">16B &amp; 16C. Structural Policy Counterfactuals &amp; 2025–2026 Market Mispricing Audit</div>
      <div class="sub">M5a 2D SVC Walk-Up W/D Electrification (141,981 units) &amp; Equilibrium R* Audit (401,128 listings)</div>
    </div>
    <table>
      <thead>
        <tr>
          <th>Borough</th>
          <th>Walk-Up No-W/D Units</th>
          <th>W/D Mandate Lift</th>
          <th>Monthly $ Lift</th>
          <th>2025–26 Mean &delta;<sub>0</sub></th>
          <th>&gt;5% Overpriced</th>
          <th>Price-Cut Rate</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Manhattan</td><td>50,596</td><td>+6.71%</td><td>+$241/mo</td><td>+1.65%</td><td>28.0%</td><td>20.3%</td></tr>
        <tr><td>Brooklyn</td><td>64,836</td><td>+4.30%</td><td>+$143/mo</td><td>+1.05%</td><td>26.6%</td><td>15.8%</td></tr>
        <tr><td>Queens</td><td>26,549</td><td>+5.52%</td><td>+$152/mo</td><td>+1.63%</td><td>25.4%</td><td>16.0%</td></tr>
      </tbody>
    </table>
  </div>
</div>

<script>
const D = {payload};
const ns = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent) {{
  const e = document.createElementNS(ns, tag);
  for (const [k, v] of Object.entries(attrs || {{}})) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}}

// 14A: ACF line chart
(function() {{
  const svg = document.getElementById("svg-acf");
  const W=330, H=190, L=38, R=14, T=14, B=28;
  const xs = t => L + (t - 1) / 9 * (W - L - R);
  const ys = v => T + (0.85 - v) / 0.45 * (H - T - B);
  [0.45, 0.55, 0.65, 0.75, 0.85].forEach(v => {{
    el("line", {{x1:L, x2:W-R, y1:ys(v), y2:ys(v), stroke:"currentColor", "stroke-opacity":0.12}}, svg);
    const tx = el("text", {{x:L-5, y:ys(v)+3, "text-anchor":"end", fill:"currentColor", "fill-opacity":0.6, "font-size":9.5}}, svg);
    tx.textContent = v.toFixed(2);
  }});
  // Exponential fit curve
  let pFit = "";
  for (let t=1; t<=10; t+=0.25) {{
    const y = D.acf_fit.rho_0_intercept * Math.exp(-D.acf_fit.annual_decay_rate * t);
    pFit += (t===1 ? "M" : "L") + xs(t).toFixed(1) + "," + ys(y).toFixed(1);
  }}
  el("path", {{d:pFit, fill:"none", stroke:"var(--chart-2,#f97316)", "stroke-width":1.6, "stroke-dasharray":"4,3"}}, svg);
  // Observed ACF
  let pObs = D.acf.map((d,i) => (i?"L":"M") + xs(d.lag_years).toFixed(1) + "," + ys(d.corr_rho).toFixed(1)).join(" ");
  el("path", {{d:pObs, fill:"none", stroke:"var(--chart-1,#3b82f6)", "stroke-width":2.3}}, svg);
  D.acf.forEach(d => {{
    el("circle", {{cx:xs(d.lag_years), cy:ys(d.corr_rho), r:3.3, fill:"var(--chart-1,#3b82f6)"}}, svg);
    if ([1,3,5,7,10].includes(d.lag_years)) {{
      const tx = el("text", {{x:xs(d.lag_years), y:H-8, "text-anchor":"middle", fill:"currentColor", "fill-opacity":0.65, "font-size":9.5}}, svg);
      tx.textContent = d.lag_years + "y";
    }}
  }});
  const leg = el("text", {{x:W-R, y:T+10, "text-anchor":"end", fill:"var(--chart-2,#f97316)", "font-size":9.5, "font-weight":600}}, svg);
  leg.textContent = "Exp fit: t½ = " + D.acf_fit.implied_half_life_years.toFixed(1) + " yrs";
}})();

// 14B: Gut renovation event study
(function() {{
  const svg = document.getElementById("svg-gut");
  const W=330, H=190, L=40, R=12, T=14, B=28;
  const labels = ["≤-2", "-1", "0", "+1", "+2", "+3", "+4-5", "+5+"];
  const xs = i => L + i / (D.gut.length - 1) * (W - L - R);
  const ys = v => T + (1.2 - v) / 6.0 * (H - T - B);
  [-4, -2, 0, 1].forEach(v => {{
    el("line", {{x1:L, x2:W-R, y1:ys(v), y2:ys(v), stroke:"currentColor", "stroke-opacity":v===0?0.35:0.12, "stroke-dasharray":v===0?"3,3":""}}, svg);
    const tx = el("text", {{x:L-5, y:ys(v)+3, "text-anchor":"end", fill:"currentColor", "fill-opacity":0.6, "font-size":9.5}}, svg);
    tx.textContent = (v>0?"+":"") + v + "%";
  }});
  let path = D.gut.map((d,i) => (i?"L":"M") + xs(i).toFixed(1) + "," + ys(d.pct).toFixed(1)).join(" ");
  el("path", {{d:path, fill:"none", stroke:"var(--chart-2,#f97316)", "stroke-width":2.2}}, svg);
  D.gut.forEach((d,i) => {{
    const x = xs(i), y = ys(d.pct), ci = 1.96 * d.se_pp;
    if (d.se_pp > 0) el("line", {{x1:x, x2:x, y1:ys(d.pct+ci), y2:ys(d.pct-ci), stroke:"var(--chart-2,#f97316)", "stroke-width":1.6, "stroke-opacity":0.7}}, svg);
    el("circle", {{cx:x, cy:y, r:i===1?3.8:3.2, fill:i===1?"var(--foreground,#fff)":"var(--chart-2,#f97316)", stroke:"var(--chart-2,#f97316)", "stroke-width":1.5}}, svg);
    const tx = el("text", {{x:x, y:H-8, "text-anchor":"middle", fill:"currentColor", "fill-opacity":0.65, "font-size":9}}, svg);
    tx.textContent = labels[i];
  }});
}})();

// 15A: Supply shock event study
(function() {{
  const svg = document.getElementById("svg-sup");
  const W=330, H=190, L=40, R=12, T=14, B=28;
  const labels = ["t-3", "t-2", "t-1", "t=0", "t+1", "t+2", "t+3"];
  const xs = i => L + i / (D.sup.length - 1) * (W - L - R);
  const ys = v => T + (2.6 - v) / 5.2 * (H - T - B);
  [-2, -1, 0, 1, 2].forEach(v => {{
    el("line", {{x1:L, x2:W-R, y1:ys(v), y2:ys(v), stroke:"currentColor", "stroke-opacity":v===0?0.35:0.12, "stroke-dasharray":v===0?"3,3":""}}, svg);
    const tx = el("text", {{x:L-5, y:ys(v)+3, "text-anchor":"end", fill:"currentColor", "fill-opacity":0.6, "font-size":9.5}}, svg);
    tx.textContent = (v>0?"+":"") + v + "%";
  }});
  el("line", {{x1:xs(2.5), x2:xs(2.5), y1:T, y2:H-B, stroke:"var(--chart-3,#10b981)", "stroke-opacity":0.45, "stroke-dasharray":"3,3"}}, svg);
  let path = D.sup.map((d,i) => (i?"L":"M") + xs(i).toFixed(1) + "," + ys(d.pct).toFixed(1)).join(" ");
  el("path", {{d:path, fill:"none", stroke:"var(--chart-3,#10b981)", "stroke-width":2.2}}, svg);
  D.sup.forEach((d,i) => {{
    const x = xs(i), y = ys(d.pct), ci = 1.96 * d.se_pp;
    if (d.se_pp > 0) el("line", {{x1:x, x2:x, y1:ys(d.pct+ci), y2:ys(d.pct-ci), stroke:"var(--chart-3,#10b981)", "stroke-width":1.6, "stroke-opacity":0.7}}, svg);
    el("circle", {{cx:x, cy:y, r:i===4?4.2:3.2, fill:i===2?"var(--foreground,#fff)":"var(--chart-3,#10b981)", stroke:"var(--chart-3,#10b981)", "stroke-width":1.5}}, svg);
    const tx = el("text", {{x:x, y:H-8, "text-anchor":"middle", fill:"currentColor", "fill-opacity":0.65, "font-size":9.2}}, svg);
    tx.textContent = labels[i];
  }});
  const ann = el("text", {{x:xs(4), y:ys(-1.10)+18, "text-anchor":"middle", fill:"var(--chart-3,#10b981)", "font-size":9.2, "font-weight":650}}, svg);
  ann.textContent = "-1.10% (t=-2.4)";
}})();

// 16A: SAS Phase 2 bar chart with 95% CI
(function() {{
  const svg = document.getElementById("svg-sas");
  const W=330, H=190, L=38, R=14, T=16, B=34;
  const shortLbl = ["<250m Portal", "250–500m Core", "500–800m Outer"];
  const ys = v => T + (2.2 - v) / 2.2 * (H - T - B);
  [0, 0.5, 1.0, 1.5, 2.0].forEach(v => {{
    el("line", {{x1:L, x2:W-R, y1:ys(v), y2:ys(v), stroke:"currentColor", "stroke-opacity":0.12}}, svg);
    const tx = el("text", {{x:L-5, y:ys(v)+3, "text-anchor":"end", fill:"currentColor", "fill-opacity":0.6, "font-size":9.5}}, svg);
    tx.textContent = "+" + v.toFixed(1) + "%";
  }});
  const bw = 54, gap = (W - L - R - 3*bw) / 4;
  D.sas.forEach((d, i) => {{
    const x = L + gap + i * (bw + gap);
    const y0 = ys(0), y1 = ys(d.predicted_rent_lift_pct);
    el("rect", {{x:x, y:y1, width:bw, height:Math.max(y0-y1, 2), rx:4, fill:"var(--chart-4,#a855f7)", "fill-opacity":0.82}}, svg);
    const cx = x + bw/2;
    el("line", {{x1:cx, x2:cx, y1:ys(d.predicted_rent_lift_pct + d.ci95_half_pp), y2:ys(Math.max(0, d.predicted_rent_lift_pct - d.ci95_half_pp)), stroke:"var(--foreground,#fff)", "stroke-width":1.6}}, svg);
    const topTxt = el("text", {{x:cx, y:ys(d.predicted_rent_lift_pct + d.ci95_half_pp) - 4, "text-anchor":"middle", fill:"currentColor", "font-size":9.5, "font-weight":650}}, svg);
    topTxt.textContent = "+" + d.predicted_rent_lift_pct.toFixed(2) + "% (+$" + Math.round(d.mean_monthly_usd_lift) + ")";
    const botTxt = el("text", {{x:cx, y:H-16, "text-anchor":"middle", fill:"currentColor", "fill-opacity":0.75, "font-size":9.2}}, svg);
    botTxt.textContent = shortLbl[i];
    const cutTxt = el("text", {{x:cx, y:H-5, "text-anchor":"middle", fill:"currentColor", "fill-opacity":0.5, "font-size":8.5}}, svg);
    cutTxt.textContent = "-" + Math.round(d.mean_subway_dist_cut_m) + "m walk";
  }});
}})();
</script>
</body></html>"""
    out = VIS / "15_dynamic_decay_supply_shock_and_sas_phase2.html"
    out.write_text(html)
    return out


def build_visual_16() -> Path:
    m5A = json.loads((MOD / "oos_m5_expA.json").read_text())
    m5B = json.loads((MOD / "oos_m5_expB_oot2026.json").read_text())
    m5C = json.loads((MOD / "oos_m5_expC_spatial.json").read_text())
    m6A = json.loads((MOD / "oos_m6_expA.json").read_text())
    m6B = json.loads((MOD / "oos_m6_expB_oot2026.json").read_text())
    m6C = json.loads((MOD / "oos_m6_expC_spatial.json").read_text())
    m7A = json.loads((MOD / "oos_m7_expA.json").read_text())["M7_dynamic_3level_robinson_scm"]
    m7B = json.loads((MOD / "oos_m7_expB_oot2026.json").read_text())["M7_dynamic_3level_robinson_scm"]
    m7C = json.loads((MOD / "oos_m7_expC_spatial.json").read_text())["M7_dynamic_3level_robinson_scm"]

    # Extract Fair LGBM Pure & Fair LGBM+TE from m5A/m5B/m5C
    def _pick(d, key, sub):
        return d[key][sub]

    regimes = [
        {
            "key": "oob", "label": "OOB Unseen Bldgs", "n": "277k",
            "M5a": _pick(m5A, "M5a_pure_bayesian_pluto_svc16_3level", "oob_unseen_buildings"),
            "LGBM_Pure": _pick(m5A, "M5_fair_lgbm_pure_v4", "oob_unseen_buildings"),
            "LGBM_TE": _pick(m5A, "M5_fair_lgbm_te_v4", "oob_unseen_buildings"),
            "M6": _pick(m6A, "M6_unified_robinson_3level_scm", "oob_unseen_buildings"),
            "M7": m7A["oob_unseen_buildings"],
        },
        {
            "key": "spatial", "label": "Spatial Block (28 Tiles)", "n": "206k",
            "M5a": _pick(m5C, "M5a_pure_bayesian_pluto_svc16_3level", "oob_spatial_block"),
            "LGBM_Pure": _pick(m5C, "M5_fair_lgbm_pure_v4", "oob_spatial_block"),
            "LGBM_TE": _pick(m5C, "M5_fair_lgbm_te_v4", "oob_spatial_block"),
            "M6": _pick(m6C, "M6_unified_robinson_3level_scm", "oob_spatial_block"),
            "M7": m7C["oob_spatial_block"],
        },
        {
            "key": "oou", "label": "OOU Within Bldg", "n": "238k",
            "M5a": _pick(m5A, "M5a_pure_bayesian_pluto_svc16_3level", "oou_within_building"),
            "LGBM_Pure": _pick(m5A, "M5_fair_lgbm_pure_v4", "oou_within_building"),
            "LGBM_TE": _pick(m5A, "M5_fair_lgbm_te_v4", "oou_within_building"),
            "M6": _pick(m6A, "M6_unified_robinson_3level_scm", "oou_within_building"),
            "M7": m7A["oou_within_building"],
        },
        {
            "key": "wuf", "label": "Within-Unit Future", "n": "315k",
            "M5a": _pick(m5A, "M5a_pure_bayesian_pluto_svc16_3level", "within_unit_future"),
            "LGBM_Pure": _pick(m5A, "M5_fair_lgbm_pure_v4", "within_unit_future"),
            "LGBM_TE": _pick(m5A, "M5_fair_lgbm_te_v4", "within_unit_future"),
            "M6": _pick(m6A, "M6_unified_robinson_3level_scm", "within_unit_future"),
            "M7": m7A["within_unit_future"],
        },
        {
            "key": "oot_all", "label": "2026 Holdout (All)", "n": "57k",
            "M5a": _pick(m5B, "M5a_pure_bayesian_pluto_svc16_3level", "all_2026"),
            "LGBM_Pure": _pick(m5B, "M5_fair_lgbm_pure_v4", "all_2026"),
            "LGBM_TE": _pick(m5B, "M5_fair_lgbm_te_v4", "all_2026"),
            "M6": _pick(m6B, "M6_unified_robinson_3level_scm", "all_2026"),
            "M7": m7B["all_2026"],
        },
        {
            "key": "oot_su", "label": "2026 Seen Unit", "n": "31k",
            "M5a": _pick(m5B, "M5a_pure_bayesian_pluto_svc16_3level", "2026_seen_unit"),
            "LGBM_Pure": _pick(m5B, "M5_fair_lgbm_pure_v4", "2026_seen_unit"),
            "LGBM_TE": _pick(m5B, "M5_fair_lgbm_te_v4", "2026_seen_unit"),
            "M6": _pick(m6B, "M6_unified_robinson_3level_scm", "2026_seen_unit"),
            "M7": m7B["2026_seen_unit"],
        },
        {
            "key": "oot_ub", "label": "2026 Unseen Bldg", "n": "12k",
            "M5a": _pick(m5B, "M5a_pure_bayesian_pluto_svc16_3level", "2026_unseen_bldg"),
            "LGBM_Pure": _pick(m5B, "M5_fair_lgbm_pure_v4", "2026_unseen_bldg"),
            "LGBM_TE": _pick(m5B, "M5_fair_lgbm_te_v4", "2026_unseen_bldg"),
            "M6": _pick(m6B, "M6_unified_robinson_3level_scm", "2026_unseen_bldg"),
            "M7": m7B["2026_unseen_bldg"],
        },
    ]

    payload = json.dumps(regimes)

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Final 5-Regime Zero-Leakage Benchmark: M5a, Fair LightGBM v4, M6 &amp; M7 Dynamic 3L SCM</title>
<style>{COMMON_CSS}</style>
</head><body>
<div class="wrap">
  <div class="kpi-row">
    <div class="kpi">
      <div class="lbl">OOB Unseen Bldgs</div>
      <div class="val" style="color:var(--chart-1,#3b82f6)">0.1190</div>
      <div class="note">6.82% MdAPE · 95.5% Cov95 (#1)</div>
    </div>
    <div class="kpi">
      <div class="lbl">Spatial Block (28 Tiles)</div>
      <div class="val" style="color:var(--chart-3,#10b981)">0.1275</div>
      <div class="note">7.29% MdAPE · 95.4% Cov95 (#1)</div>
    </div>
    <div class="kpi">
      <div class="lbl">Within-Unit Future</div>
      <div class="val" style="color:var(--chart-4,#a855f7)">0.0836</div>
      <div class="note">4.88% MdAPE · R² 96.0% (M6: 0.0916)</div>
    </div>
    <div class="kpi">
      <div class="lbl">2026 Seen / Unseen</div>
      <div class="val" style="color:var(--chart-2,#f97316)">0.0976 / 0.1467</div>
      <div class="note">M7 slashes M6 by -0.0080 on 2026 Seen</div>
    </div>
  </div>

  <div class="card">
    <div class="hdr">
      <div class="title">Zero-Leakage Predictive Accuracy Across All 7 Holdout Regimes (Lower is Better)</div>
      <div class="tabs" style="margin-bottom:0">
        <button class="tab-btn active" onclick="setMetric('rmse_log', this)">Log RMSE</button>
        <button class="tab-btn" onclick="setMetric('mdape_pct', this)">Median APE (%)</button>
      </div>
    </div>
    <svg id="svg-bars" class="svg-box" viewBox="0 0 688 265" height="265"></svg>
    <div class="legend">
      <span class="leg-item"><span class="dot" style="background:var(--chart-5,#64748b)"></span>M5a Pure Bayesian (0 trees)</span>
      <span class="leg-item"><span class="dot" style="background:var(--chart-2,#f97316)"></span>Fair LightGBM Pure v4</span>
      <span class="leg-item"><span class="dot" style="background:var(--chart-6,#eab308)"></span>Fair LightGBM+OOF-TE v4</span>
      <span class="leg-item"><span class="dot" style="background:var(--chart-3,#10b981)"></span>M6 Static 3L Robinson</span>
      <span class="leg-item"><span class="dot" style="background:var(--chart-1,#3b82f6)"></span><b>M7 Dynamic 3L Robinson SCM</b></span>
    </div>
  </div>

  <div class="card">
    <div class="hdr">
      <div class="title">Complete 5-Regime Scorecard: Point Accuracy + Exact Student-t Uncertainty Calibration</div>
      <div class="sub">All models trained on identical PLUTO v4 features &amp; strictly zero-leakage splits</div>
    </div>
    <table>
      <thead>
        <tr>
          <th>Holdout Regime (N)</th>
          <th>M5a Pure</th>
          <th>LGBM Pure</th>
          <th>LGBM+TE</th>
          <th>M6 Static</th>
          <th>M7 Dynamic</th>
          <th>M7 MdAPE</th>
          <th>M7 Cov95</th>
        </tr>
      </thead>
      <tbody id="tbl-body"></tbody>
    </table>
  </div>
</div>

<script>
const R = {payload};
const ns = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent) {{
  const e = document.createElementNS(ns, tag);
  for (const [k, v] of Object.entries(attrs || {{}})) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}}

const models = [
  {{k:"M5a", col:"var(--chart-5,#64748b)"}},
  {{k:"LGBM_Pure", col:"var(--chart-2,#f97316)"}},
  {{k:"LGBM_TE", col:"var(--chart-6,#eab308)"}},
  {{k:"M6", col:"var(--chart-3,#10b981)"}},
  {{k:"M7", col:"var(--chart-1,#3b82f6)"}},
];

let curMetric = "rmse_log";
function setMetric(m, btn) {{
  curMetric = m;
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  drawBars();
}}

function drawBars() {{
  const svg = document.getElementById("svg-bars");
  svg.innerHTML = "";
  const W=688, H=265, L=44, Rpad=12, T=16, B=44;
  const maxV = curMetric === "rmse_log" ? 0.17 : 10.0;
  const minV = curMetric === "rmse_log" ? 0.06 : 3.5;
  const ys = v => T + (maxV - v) / (maxV - minV) * (H - T - B);
  const ticks = curMetric === "rmse_log" ? [0.08, 0.10, 0.12, 0.14, 0.16] : [4, 5.5, 7, 8.5, 10];
  ticks.forEach(v => {{
    el("line", {{x1:L, x2:W-Rpad, y1:ys(v), y2:ys(v), stroke:"currentColor", "stroke-opacity":0.12}}, svg);
    const tx = el("text", {{x:L-6, y:ys(v)+3, "text-anchor":"end", fill:"currentColor", "fill-opacity":0.6, "font-size":9.5}}, svg);
    tx.textContent = curMetric === "rmse_log" ? v.toFixed(2) : v.toFixed(1) + "%";
  }});

  const grpW = (W - L - Rpad) / R.length;
  const bw = 12, gap = 2.5;
  const totBarW = models.length * bw + (models.length - 1) * gap;

  R.forEach((reg, gi) => {{
    const gx = L + gi * grpW + (grpW - totBarW) / 2;
    models.forEach((m, mi) => {{
      const val = reg[m.k][curMetric];
      const x = gx + mi * (bw + gap);
      const yTop = ys(Math.min(Math.max(val, minV), maxV));
      const yBot = ys(minV);
      el("rect", {{x:x, y:yTop, width:bw, height:Math.max(yBot - yTop, 2), rx:2.5, fill:m.col, "fill-opacity":m.k==="M7"?0.96:0.78}}, svg);
      if (m.k === "M7") {{
        const lbl = el("text", {{x:x + bw/2, y:yTop - 4, "text-anchor":"middle", fill:"var(--chart-1,#3b82f6)", "font-size":9, "font-weight":700}}, svg);
        lbl.textContent = curMetric === "rmse_log" ? val.toFixed(4) : val.toFixed(2) + "%";
      }}
    }});
    const cx = L + (gi + 0.5) * grpW;
    const parts = reg.label.split(" ");
    const l1 = parts.slice(0, 2).join(" "), l2 = parts.slice(2).join(" ");
    const t1 = el("text", {{x:cx, y:H-24, "text-anchor":"middle", fill:"currentColor", "fill-opacity":0.82, "font-size":9.5, "font-weight":600}}, svg);
    t1.textContent = l1;
    if (l2) {{
      const t2 = el("text", {{x:cx, y:H-12, "text-anchor":"middle", fill:"currentColor", "fill-opacity":0.62, "font-size":9}}, svg);
      t2.textContent = l2;
    }}
  }});
}}

function fillTable() {{
  const tb = document.getElementById("tbl-body");
  tb.innerHTML = "";
  R.forEach(reg => {{
    const best = Math.min(reg.M5a.rmse_log, reg.LGBM_Pure.rmse_log, reg.LGBM_TE.rmse_log, reg.M6.rmse_log, reg.M7.rmse_log);
    const fmt = (v) => Math.abs(v - best) < 0.00025 ? `<b>${{v.toFixed(4)}}</b>` : v.toFixed(4);
    const cov = reg.M7.cov95 ? (100 * reg.M7.cov95).toFixed(1) + "%" : "—";
    const tr = document.createElement("tr");
    if (["oob", "spatial", "wuf", "oot_ub"].includes(reg.key)) tr.className = "hl";
    tr.innerHTML = `
      <td>${{reg.label}} <span style="opacity:0.55">(${{reg.n}})</span></td>
      <td>${{fmt(reg.M5a.rmse_log)}}</td>
      <td>${{fmt(reg.LGBM_Pure.rmse_log)}}</td>
      <td>${{fmt(reg.LGBM_TE.rmse_log)}}</td>
      <td>${{fmt(reg.M6.rmse_log)}}</td>
      <td style="color:var(--chart-1,#3b82f6)">${{fmt(reg.M7.rmse_log)}}</td>
      <td>${{reg.M7.mdape_pct.toFixed(2)}}%</td>
      <td><span class="pill">${{cov}}</span></td>
    `;
    tb.appendChild(tr);
  }});
}}

drawBars();
fillTable();
</script>
</body></html>"""
    out = VIS / "16_final_5regime_sweep_m0_to_m7.html"
    out.write_text(html)
    return out


if __name__ == "__main__":
    p15 = build_visual_15()
    p16 = build_visual_16()
    print("Built Visuals 15 & 16:", p15, p16)
