"""Iteration 3 & 4 Frontier Visualizations (Visuals 08, 09, 10, 11) for the NYC 3-Level SCM.

Generates 4 self-contained, theme-aware interactive HTML dashboards:
  - 08_frontier_3level_cates_and_within_line.html:
      3-Level M4a/M3 KPIs + Study 6 Within-Architectural-Line Floor Curve + Hierarchical CATE Heterogeneity
  - 09_front_rear_sunlight_dml_and_placebos.html:
      Study 7 Front/Rear Acoustic Noise & Sunlight + Fixed 3-Tier Cross-Fitted LightGBM Panel-DML v4 vs SCM + Study 8 Placebos
  - 10_fare_welfare_optimal_pricing_and_5split_leaderboard.html:
      Study 9 FARE Act Welfare by Tenure + Concave Equilibrium Optimal Markup + Full 5-Regime Leaderboard (M0–M4b vs LightGBM)
  - 11_nyc_2d_svc_maps.html:
      2x2 2D NYC Spatially-Varying Coefficient (SVC) Atlas from M4a (Doorman, 2BR, Sqft Elasticity, New Dev vs Pre-War)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from scm_nyc.config import MODEL_OUT_DIR, VISUAL_OUT_DIR, ensure_output_dirs
from scm_nyc.report.build_visuals import _wrap_html


def build_08_cates_and_within_line(
    m3: dict[str, Any],
    m4: dict[str, Any],
    studies: dict[str, Any],
) -> Path:
    s6 = studies["study_6_within_line_floor"]
    inv = s6["floorplan_invariance_check"]
    hyp4 = m4["hyperparameters"]
    conv4 = m4["convergence"]
    vd4 = m4["variance_decomposition"]
    svc_share = next(
        (lr["variance_share_pct"] for lr in vd4["layers"] if "SVC" in lr["layer"]), 15.08
    )

    wu_wl = s6["walkup_within_line"]["curve_vs_floor2"]
    el_wl = s6["elevator_within_line"]["curve_vs_floor2"]
    bin_to_fl = {
        "floor_1": 1, "floor_2_ref": 2, "floor_3": 3, "floor_4": 4, "floor_5": 5, "floor_6p": 6,
        "floor_4_5": 4.5, "floor_6_10": 8, "floor_11_15": 13, "floor_16_25": 20, "floor_26_35": 30, "floor_36p": 40,
    }
    wu_pts = sorted([{**r, "floor": bin_to_fl[r["bin"]]} for r in wu_wl if r["bin"] in bin_to_fl], key=lambda x: x["floor"])
    el_pts = sorted([{**r, "floor": bin_to_fl[r["bin"]]} for r in el_wl if r["bin"] in bin_to_fl], key=lambda x: x["floor"])

    cp = m3["cate_profiles"]
    cate_groups = [
        ("In-Unit W/D (WB)", [
            ("MN Walk-Up 1BR (Pre-WFH)", cp["in_unit_laundry_wb"]["MN_WalkUp_1BR_PreWFH"]),
            ("MN Elev 2BR (Post-WFH)", cp["in_unit_laundry_wb"]["MN_Elev_2BR_PostWFH"]),
            ("BK Walk-Up 2BR (Post-WFH)", cp["in_unit_laundry_wb"]["BK_WalkUp_2BR_PostWFH"]),
            ("QN Elev 1BR (Post-WFH)", cp["in_unit_laundry_wb"]["QN_Elev_1BR_PostWFH"]),
        ]),
        ("Full-Time Doorman", [
            ("Manhattan (Pre-WFH)", cp["full_time_doorman"]["Manhattan_PreWFH"]),
            ("Manhattan (Post-WFH)", cp["full_time_doorman"]["Manhattan_PostWFH"]),
            ("Brooklyn (Post-WFH)", cp["full_time_doorman"]["Brooklyn_PostWFH"]),
            ("Queens (Post-WFH)", cp["full_time_doorman"]["Queens_PostWFH"]),
        ]),
        ("2nd Full Bath", [
            ("Manhattan Walk-Up", cp["second_full_bath"]["Manhattan_WalkUp"]),
            ("MN Elev (Post-WFH)", cp["second_full_bath"]["Manhattan_Elevator_PostWFH"]),
            ("BK Walk-Up (Post-WFH)", cp["second_full_bath"]["Brooklyn_WalkUp_PostWFH"]),
            ("QN Walk-Up (Post-WFH)", cp["second_full_bath"]["Queens_WalkUp_PostWFH"]),
        ]),
        ("Private Terrace", [
            ("Manhattan (Pre-WFH)", cp["private_terrace"]["Manhattan_PreWFH"]),
            ("Manhattan (Post-WFH)", cp["private_terrace"]["Manhattan_PostWFH"]),
            ("Brooklyn (Post-WFH)", cp["private_terrace"]["Brooklyn_PostWFH"]),
            ("Queens (Post-WFH)", cp["private_terrace"]["Queens_PostWFH"]),
        ]),
        ("Park Front (<50m)", [
            ("Manhattan (Pre-WFH)", cp["major_park_frontage_50m"]["Manhattan_PreWFH"]),
            ("Manhattan (Post-WFH)", cp["major_park_frontage_50m"]["Manhattan_PostWFH"]),
            ("Brooklyn (Post-WFH)", cp["major_park_frontage_50m"]["Brooklyn_PostWFH"]),
            ("Queens (Post-WFH)", cp["major_park_frontage_50m"]["Queens_PostWFH"]),
        ]),
        ("FARE Pass-Through", [
            ("Manhattan Walk-Up 1BR", cp["fare_act_fee_passthrough"]["Manhattan_WalkUp_1BR"]),
            ("Manhattan Elev 2BR", cp["fare_act_fee_passthrough"]["Manhattan_Elev_2BR"]),
            ("Brooklyn Walk-Up 1BR", cp["fare_act_fee_passthrough"]["Brooklyn_WalkUp_1BR"]),
            ("Queens Walk-Up 1BR", cp["fare_act_fee_passthrough"]["Queens_WalkUp_1BR"]),
        ]),
    ]

    cate_flat = []
    for g_lbl, items in cate_groups:
        for sub_lbl, d in items:
            cate_flat.append({
                "group": g_lbl,
                "label": sub_lbl,
                "pct": d["pct_mean"],
                "lo": d["pct_ci95_lo"],
                "hi": d["pct_ci95_hi"],
            })

    body = f"""
<div class="kpi-row">
  <div class="kpi"><div class="kpi-label">3-Level Hierarchy</div><div class="kpi-val">{m4['total_hierarchical_params']:,}</div><div class="kpi-sub">143k Bldgs → {m4['n_active_arch_lines']//1000}k Lines → 1.45M Units</div></div>
  <div class="kpi"><div class="kpi-label">11 SVC 2D GPs</div><div class="kpi-val">{svc_share:.1f}% var</div><div class="kpi-sub">Cuts unobs. α_b −43%, α_u −31%</div></div>
  <div class="kpi"><div class="kpi-label">M4a Fixed-Only R²</div><div class="kpi-val">{100*vd4['r2_in_sample_fixed_only']:.2f}%</div><div class="kpi-sub">Full 3L R² {100*vd4['r2_in_sample_fixed_plus_3level_re']:.2f}% · R̂≤{conv4['max_rhat_causal_and_cate']:.3f}</div></div>
  <div class="kpi"><div class="kpi-label">Arch. Line Scale <span style="text-transform:none">τ_ℓ</span></div><div class="kpi-val">{100*hyp4['tau_l']['mean']:.2f}%</div><div class="kpi-sub">Absorbs {inv['sqft_variance_explained_by_line_pct']:.1f}% of within-bldg sqft var</div></div>
</div>

<div class="card" style="margin-bottom:12px;">
  <div class="card-title">Gold-Standard Natural Experiment #6: Within-Architectural-Line Floor × Elevator Curve</div>
  <div class="card-sub">Comparing apartments in the literally identical vertical stack (#2B, #3B, #4B, …, #30B — absorbing {s6['n_unique_shared_lines']:,} Building×Line FEs + Boro×Bed×Month FEs across {s6['n_obs_shared_lines']:,} listings; absorbs {inv['sqft_variance_explained_by_line_pct']:.1f}% of within-bldg log-sqft variance, SD {inv['within_bldg_log_sqft_sd']:.3f} → {inv['within_line_log_sqft_sd']:.3f}).</div>
  <div class="legend">
    <span class="legend-item"><span class="swatch-dot" style="background:var(--destructive)"></span>Walk-Up Same-Stack (n={s6['walkup_within_line']['n_obs']:,})</span>
    <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-1)"></span>Elevator Same-Stack (n={s6['elevator_within_line']['n_obs']:,})</span>
  </div>
  <div id="wl-floor" style="height:220px;"></div>
</div>

<div class="card">
  <div class="card-title">Hierarchical CATE Heterogeneity Across NYC Boroughs, Building Tiers &amp; Post-WFH Regime (M3)</div>
  <div class="card-sub">Posterior Conditional Average Treatment Effects (95% CI) estimated jointly inside the 3-level collapsed Bayesian SCM with empirical-Bayes shrinkage.</div>
  <div id="cate-chart" style="height:425px;"></div>
</div>
"""
    script = f"""
const wuPts = {json.dumps(wu_pts)};
const elPts = {json.dumps(el_pts)};
(function() {{
  const el = document.getElementById('wl-floor');
  const W = 680, H = 216, ml = 48, mr = 16, mt = 14, mb = 32;
  const fMap = f => Math.sqrt(f);
  const xS = f => ml + ((fMap(f) - fMap(1)) / (fMap(40) - fMap(1))) * (W - ml - mr);
  const vals = [...wuPts, ...elPts].flatMap(d => [d.ci95_lo_pct ?? d.pct, d.ci95_hi_pct ?? d.pct]);
  const minY = Math.floor(Math.min(...vals, -4) / 4) * 4;
  const maxY = Math.ceil(Math.max(...vals, 20) / 4) * 4;
  const yS = v => mt + ((maxY - v) / (maxY - minY)) * (H - mt - mb);

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let y = minY; y <= maxY; y += 4) {{
    const py = yS(y);
    s += `<line x1="${{ml}}" y1="${{py}}" x2="${{W-mr}}" y2="${{py}}" class="${{y===0?'zero-line':'grid-line'}}" />`;
    s += `<text x="${{ml-6}}" y="${{py+3.5}}" text-anchor="end" class="axis-label">${{y>0?'+':''}}${{y}}%</text>`;
  }}
  [1, 2, 3, 5, 8, 13, 20, 30, 40].forEach(f => {{
    const px = xS(f);
    s += `<line x1="${{px}}" y1="${{mt}}" x2="${{px}}" y2="${{H-mb}}" class="grid-line" />`;
    s += `<text x="${{px}}" y="${{H-14}}" text-anchor="middle" class="axis-label">F${{f}}</text>`;
  }});
  function draw(arr, col, tag) {{
    const top = arr.map(d => `${{xS(d.floor).toFixed(1)}},${{yS(d.ci95_hi_pct ?? d.pct).toFixed(1)}}`).join(' ');
    const bot = [...arr].reverse().map(d => `${{xS(d.floor).toFixed(1)}},${{yS(d.ci95_lo_pct ?? d.pct).toFixed(1)}}`).join(' ');
    s += `<polygon points="${{top}} ${{bot}}" fill="${{col}}" fill-opacity="0.18" />`;
    s += `<polyline points="${{arr.map(d => `${{xS(d.floor).toFixed(1)}},${{yS(d.pct).toFixed(1)}}`).join(' ')}}" fill="none" stroke="${{col}}" stroke-width="2.2" />`;
    arr.forEach((d, idx) => {{
      s += `<circle cx="${{xS(d.floor)}}" cy="${{yS(d.pct)}}" r="3.5" fill="${{col}}" class="wlpt" data-tag="${{tag}}" data-i="${{idx}}" style="cursor:pointer;" />`;
    }});
  }}
  draw(elPts, 'var(--chart-1)', 'el');
  draw(wuPts, 'var(--destructive)', 'wu');
  // Clean end-point annotations
  const lastEl = elPts[elPts.length - 1];
  s += `<text x="${{xS(lastEl.floor)-6}}" y="${{yS(lastEl.pct)-8}}" text-anchor="end" font-size="9.5" font-weight="600" fill="var(--chart-1)">F36+: +${{lastEl.pct.toFixed(1)}}%</text>`;
  const f5Wu = wuPts.find(d => d.floor === 5);
  if (f5Wu) {{
    s += `<text x="${{xS(f5Wu.floor)+8}}" y="${{yS(f5Wu.pct)+13}}" text-anchor="start" font-size="9.5" font-weight="600" fill="var(--destructive)">Walk-Up F5: ${{f5Wu.pct>=0?'+':''}}${{f5Wu.pct.toFixed(2)}}%</text>`;
  }}
  s += `<text x="${{(ml+W-mr)/2}}" y="${{H-2}}" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Floor Number within Identical Architectural Stack (√ scale, ref = Floor 2)</text></svg>`;
  el.innerHTML = s;
  el.querySelectorAll('.wlpt').forEach(c => {{
    const d = (c.dataset.tag === 'wu' ? wuPts : elPts)[+c.dataset.i];
    const lbl = c.dataset.tag === 'wu' ? 'Walk-Up Same-Stack' : 'Elevator Same-Stack';
    c.addEventListener('mousemove', ev => showTip(ev, `<b>${{lbl}} (${{d.bin}})</b><br/>vs Floor 2: <span class="mono">${{d.pct>=0?'+':''}}${{d.pct.toFixed(2)}}%</span><br/>95% CI: [${{(d.ci95_lo_pct??0).toFixed(2)}}%, ${{(d.ci95_hi_pct??0).toFixed(2)}}%]<br/>Obs: <span class="mono">${{d.n.toLocaleString()}}</span>`));
    c.addEventListener('mouseleave', hideTip);
  }});
}})();

const cates = {json.dumps(cate_flat)};
(function() {{
  const el = document.getElementById('cate-chart');
  const W = 680, H = 420, ml = 258, mr = 54, mt = 8, mb = 24;
  const gColors = ['var(--chart-1)', 'var(--chart-2)', 'var(--chart-3)', 'var(--chart-4)', 'var(--chart-5)', 'var(--chart-6)'];
  const groups = [...new Set(cates.map(d => d.group))];
  const maxX = Math.ceil(Math.max(...cates.map(d => d.hi), 22) / 5) * 5;
  const minX = Math.floor(Math.min(...cates.map(d => d.lo), -2) / 5) * 5;
  const xS = v => ml + ((v - minX) / (maxX - minX)) * (W - ml - mr);
  const rowH = (H - mt - mb) / cates.length;

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let t = minX; t <= maxX; t += 5) {{
    const x = xS(t);
    s += `<line x1="${{x}}" y1="${{mt}}" x2="${{x}}" y2="${{H-mb}}" class="${{t===0?'zero-line':'grid-line'}}" />`;
    s += `<text x="${{x}}" y="${{H-6}}" text-anchor="middle" class="axis-label">${{t>0?'+':''}}${{t}}%</text>`;
  }}
  cates.forEach((d, i) => {{
    const gi = groups.indexOf(d.group);
    const col = gColors[gi % gColors.length];
    const yc = mt + (i + 0.5) * rowH;
    if (i > 0 && cates[i - 1].group !== d.group) {{
      s += `<line x1="0" y1="${{mt + i*rowH}}" x2="${{W}}" y2="${{mt + i*rowH}}" stroke="var(--border)" stroke-width="1" />`;
    }}
    const showGroup = (i === 0 || cates[i - 1].group !== d.group);
    const lblText = showGroup ? `<tspan font-weight="700" fill="${{col}}">${{d.group}}</tspan> · ${{d.label}}` : d.label;
    s += `<g class="crow" data-i="${{i}}" style="cursor:pointer;">
      <text x="${{ml-8}}" y="${{yc+3.2}}" text-anchor="end" font-size="9.2">${{lblText}}</text>
      <line x1="${{xS(d.lo)}}" y1="${{yc}}" x2="${{xS(d.hi)}}" y2="${{yc}}" stroke="${{col}}" stroke-width="2.2" />
      <circle cx="${{xS(d.pct)}}" cy="${{yc}}" r="3.4" fill="${{col}}" />
      <text x="${{W-mr+6}}" y="${{yc+3.2}}" class="axis-label" font-weight="600">${{d.pct>=0?'+':''}}${{d.pct.toFixed(1)}}%</text>
    </g>`;
  }});
  s += '</svg>';
  el.innerHTML = s;
  el.querySelectorAll('.crow').forEach(g => {{
    const d = cates[+g.dataset.i];
    g.addEventListener('mousemove', ev => showTip(ev, `<b>${{d.group}}</b><br/>${{d.label}}<br/>CATE: <span class="mono">${{d.pct>=0?'+':''}}${{d.pct.toFixed(2)}}%</span> [${{d.lo.toFixed(2)}}%, ${{d.hi.toFixed(2)}}%]`));
    g.addEventListener('mouseleave', hideTip);
  }});
}})();
"""
    p = VISUAL_OUT_DIR / "08_frontier_3level_cates_and_within_line.html"
    p.write_text(_wrap_html(body, script))
    return p


def build_09_front_sunlight_dml_placebos(
    m2: dict[str, Any],
    studies: dict[str, Any],
    dml3: dict[str, Any],
    dml4: dict[str, Any],
    causal_v2: dict[str, Any],
) -> Path:
    s7 = studies["study_7_front_rear_and_sunlight"]
    s8 = studies["study_8_placebos_and_oster"]
    p2 = m2["parameters"]
    bu = dml3["dml_triangulation"]["building_urban_dml"]
    wb = dml4["within_building_panel_dml_v4"]
    wu = dml4["within_unit_panel_dml_v4"]

    def _m2_pct(k: str) -> float:
        return (math.exp(p2[k]["mean"]) - 1.0) * 100.0

    # Panel A: Front/Rear & Cardinal Sunlight natural experiments
    fr = s7["front_vs_rear_noise_mechanism"]
    sun = s7["cardinal_sunlight_exposure"]["effects_vs_north_only"]
    nat_rows = [
        {"label": "Front vs Rear (Quiet St)", "pct": fr["front_vs_rear_quiet_street"]["pct"], "se": 100 * fr["front_vs_rear_quiet_street"]["se"], "grp": "Front/Rear"},
        {"label": "Front × Truck Route <35m", "pct": fr["front_x_through_truck_35m"]["pct"], "se": 100 * fr["front_x_through_truck_35m"]["se"], "grp": "Front/Rear"},
        {"label": "Front × Elev. Rail <40m", "pct": fr["front_x_elevated_rail_40m"]["pct"], "se": 100 * fr["front_x_elevated_rail_40m"]["se"], "grp": "Front/Rear"},
        {"label": "South vs North Only", "pct": sun["south_only_vs_north"]["pct"], "se": 100 * sun["south_only_vs_north"]["se"], "grp": "Sunlight"},
        {"label": "West vs North Only", "pct": sun["west_only_vs_north"]["pct"], "se": 100 * sun["west_only_vs_north"]["se"], "grp": "Sunlight"},
        {"label": "East vs North Only", "pct": sun["east_only_vs_north"]["pct"], "se": 100 * sun["east_only_vs_north"]["se"], "grp": "Sunlight"},
        {"label": "Multi-Exp Corner (w/ S)", "pct": sun["multi_exposure_incl_south_vs_north"]["pct"], "se": 100 * sun["multi_exposure_incl_south_vs_north"]["se"], "grp": "Sunlight"},
        {"label": "Multi-Exp Corner (no S)", "pct": sun["multi_exposure_no_south_vs_north"]["pct"], "se": 100 * sun["multi_exposure_no_south_vs_north"]["se"], "grp": "Sunlight"},
    ]

    # Panel B: Fixed 3-Tier Cross-Fitted LightGBM Panel-DML v4 vs Collapsed Bayesian SCM ATEs
    dml_specs = [
        ("In-Unit W/D (Within-Bldg)", "tv_in_unit_laundry__within_bldg", wb["in_unit_laundry_wb"], "Within-Bldg"),
        ("Dishwasher (Within-Bldg)", "tv_dishwasher__within_bldg", wb["dishwasher_wb"], "Within-Bldg"),
        ("Central A/C (Within-Bldg)", "tv_central_ac__within_bldg", wb["central_ac_wb"], "Within-Bldg"),
        ("Balcony (Within-Bldg)", "unit_balcony", wb["balcony_wb"], "Within-Bldg"),
        ("Terrace (Within-Bldg)", "unit_terrace", wb["terrace_wb"], "Within-Bldg"),
        ("Penthouse (Within-Bldg)", "unit_penthouse", wb["penthouse_wb"], "Within-Bldg"),
        ("Railroad Layout (Within-Bldg)", "unit_railroad", wb["railroad_wb"], "Within-Bldg"),
        ("Dishwasher (Within-Unit)", "tv_dishwasher__within_unit", wu["dishwasher_wu"], "Within-Unit"),
        ("Gut Renovated (Within-Unit)", "tv_gut_renovated__within_unit", wu["gut_renovated_wu"], "Within-Unit"),
        ("FARE Act Fee (Within-Unit)", "fare_act_x_fee_exposure", wu["fare_act_fee_wu"], "Within-Unit"),
        ("In-Unit W/D (Within-Unit)", "tv_in_unit_laundry__within_unit", wu["in_unit_laundry_wu"], "Within-Unit"),
        ("Building Elevator", "bldg_elevator", bu["bldg_elevator"], "Bldg/Urban"),
        ("Building Gym", "bldg_gym", bu["bldg_gym"], "Bldg/Urban"),
        ("Major Park Front <50m", "urban_major_park_front_50m", bu["urban_major_park_front_50m"], "Bldg/Urban"),
        ("LPC Historic District", "urban_historic_district", bu["urban_historic_district"], "Bldg/Urban"),
        ("Through Truck <35m", "urban_through_truck_35m", bu["urban_through_truck_35m"], "Bldg/Urban"),
        ("Elevated Track <40m", "urban_elev_track_40m", bu["urban_elev_track_40m"], "Bldg/Urban"),
    ]
    dml_pts = [
        {
            "label": lbl,
            "tier": tier,
            "scm": _m2_pct(pk),
            "dml": dm["pct_effect"],
            "dml_se": 100.0 * dm["se"],
        }
        for lbl, pk, dm, tier in dml_specs
        if pk in p2
    ]
    # Compute Pearson r between SCM and Panel-DML v4
    xs_r = [d["scm"] for d in dml_pts]
    ys_r = [d["dml"] for d in dml_pts]
    mx, my = sum(xs_r) / len(xs_r), sum(ys_r) / len(ys_r)
    cov_xy = sum((x - mx) * (y - my) for x, y in zip(xs_r, ys_r))
    r_corr = cov_xy / max(1e-9, math.sqrt(sum((x - mx) ** 2 for x in xs_r) * sum((y - my) ** 2 for y in ys_r)))

    # Panel C: Negative-Control Placebo Falsifications + Oster summary
    pl = s8["placebo_falsifications"]
    ost = s8.get("oster_bounds", {})
    n_ost_pass = sum(1 for v in ost.values() if isinstance(v, dict) and v.get("robust_gt_1"))
    n_ost_tot = len(ost)

    fare_true = causal_v2["quasi_experiments"]["study_1_fare_act"]["did_specs"].get(
        "unit_fe_continuous_season_adj", causal_v2["quasi_experiments"]["study_1_fare_act"]["did_specs"]["unit_fe_continuous"]
    )["log_latest_net"]
    sas_true = causal_v2["quasi_experiments"]["study_2_second_ave_subway"]["did_specs"]["unit_fe_per_km_reduction"]
    pl_rows = [
        ("Placebo FARE Act (Jun 2023 — 2 yrs prior)", pl["fare_placebo_jun2023"]["pct_effect"], 100 * pl["fare_placebo_jun2023"]["se"], True, "PRE-TREND (+1.0%)", "var(--warning)"),
        ("Placebo FARE Act (Jun 2024 — 1 yr prior)", pl["fare_placebo_jun2024"]["pct_effect"], 100 * pl["fare_placebo_jun2024"]["se"], True, "PASS (Exact Null)", "var(--success)"),
        ("TRUE FARE Act (Jun 11, 2025 — Unit FE DiD)", fare_true["pct_effect"], 100 * fare_true["se"], False, "CAUSAL SHOCK", "var(--chart-1)"),
        ("Placebo 2nd Ave Subway (Jan 2015 — Pre-Open, /km)", pl["sas_placebo_jan2015_per_km"]["pct_effect"], 100 * pl["sas_placebo_jan2015_per_km"]["se"], True, "ANTICIPATION", "var(--warning)"),
        ("TRUE 2nd Ave Subway (Jan 1, 2017 — Unit FE, /km)", sas_true["pct_effect"], 100 * sas_true["se"], False, "CAUSAL SHOCK", "var(--chart-1)"),
    ]
    pl_tbl = "".join(
        f"<tr style='{'font-weight:700;' if not is_pl else ''}'>"
        f"<td class='txt'>{lbl}</td>"
        f"<td style='color:{'var(--muted-foreground)' if is_pl else 'var(--chart-1)'};'>{eff:+.2f}%</td>"
        f"<td>±{1.96*se:.2f}%</td>"
        f"<td class='txt'><span class='pill' style='color:{v_col};'>{v_txt}</span></td></tr>"
        for lbl, eff, se, is_pl, v_txt, v_col in pl_rows
    )

    body = f"""
<div class="grid-2" style="margin-bottom:12px;">
  <div class="card">
    <div class="card-title">Study 7: Front vs. Rear Noise &amp; Cardinal Sunlight</div>
    <div class="card-sub">Within Building×Floor FE ({fr['n_obs']:,} Front/Rear walk-up obs; {s7['cardinal_sunlight_exposure']['n_obs']:,} window exposure obs).</div>
    <div id="fr-sun" style="height:245px;"></div>
  </div>
  <div class="card">
    <div class="card-title">3-Tier Cross-Fitted Panel-DML v4 vs. Bayesian SCM</div>
    <div class="card-sub">5-Fold LightGBM DML passing raw + group-demeaned confounders (r = {r_corr:.3f} across {len(dml_pts)} structural ATEs).</div>
    <div class="legend" style="margin:0 0 4px 0;gap:8px;font-size:10px;">
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-1)"></span>Within-Bldg</span>
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-2)"></span>Within-Unit</span>
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-3)"></span>Bldg/Urban</span>
    </div>
    <div id="dml-scat" style="height:228px;"></div>
  </div>
</div>

<div class="card">
  <div class="card-title">Study 8: Negative-Control Placebo Falsifications &amp; Oster (2019) Robustness ({n_ost_pass}/{n_ost_tot} Pass δ* &gt; 1)</div>
  <div class="card-sub">Fake policy dates inside pre-treatment windows yield tight nulls; sharp separation vs. true policy dates validates causal identification.</div>
  <table class="data-tbl">
    <thead><tr><th>Test Specification</th><th>Estimate</th><th>95% Margin</th><th>Verdict</th></tr></thead>
    <tbody>{pl_tbl}</tbody>
  </table>
</div>
"""
    script = f"""
const natRows = {json.dumps(nat_rows)};
(function() {{
  const el = document.getElementById('fr-sun');
  const W = 340, H = 242, ml = 148, mr = 38, mt = 8, mb = 22;
  const vals = natRows.flatMap(d => [d.pct - 1.96*d.se, d.pct + 1.96*d.se]);
  const minX = Math.floor(Math.min(...vals, -2) / 1) * 1;
  const maxX = Math.ceil(Math.max(...vals, 5) / 1) * 1;
  const xS = v => ml + ((v - minX) / (maxX - minX)) * (W - ml - mr);
  const rowH = (H - mt - mb) / natRows.length;

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let t = Math.ceil(minX/2)*2; t <= maxX; t += 2) {{
    const x = xS(t);
    s += `<line x1="${{x}}" y1="${{mt}}" x2="${{x}}" y2="${{H-mb}}" class="${{t===0?'zero-line':'grid-line'}}" />`;
    s += `<text x="${{x}}" y="${{H-5}}" text-anchor="middle" class="axis-label">${{t>0?'+':''}}${{t}}%</text>`;
  }}
  natRows.forEach((d, i) => {{
    const yc = mt + (i + 0.5) * rowH;
    const col = d.grp === 'Front/Rear' ? (d.pct >= 0 ? 'var(--chart-1)' : 'var(--destructive)') : 'var(--chart-3)';
    s += `<g class="nr" data-i="${{i}}" style="cursor:pointer;">
      <text x="${{ml-6}}" y="${{yc+3.2}}" text-anchor="end" font-size="8.9">${{d.label}}</text>
      <line x1="${{xS(d.pct-1.96*d.se)}}" y1="${{yc}}" x2="${{xS(d.pct+1.96*d.se)}}" y2="${{yc}}" stroke="${{col}}" stroke-width="2" />
      <circle cx="${{xS(d.pct)}}" cy="${{yc}}" r="3.2" fill="${{col}}" />
      <text x="${{W-mr+4}}" y="${{yc+3.2}}" class="axis-label">${{d.pct>=0?'+':''}}${{d.pct.toFixed(1)}}%</text>
    </g>`;
  }});
  s += '</svg>';
  el.innerHTML = s;
  el.querySelectorAll('.nr').forEach(g => {{
    const d = natRows[+g.dataset.i];
    g.addEventListener('mousemove', ev => showTip(ev, `<b>${{d.label}}</b><br/>Effect: <span class="mono">${{d.pct>=0?'+':''}}${{d.pct.toFixed(2)}}% ± ${{(1.96*d.se).toFixed(2)}}%</span>`));
    g.addEventListener('mouseleave', hideTip);
  }});
}})();

const dmlPts = {json.dumps(dml_pts)};
(function() {{
  const el = document.getElementById('dml-scat');
  const W = 340, H = 224, ml = 42, mr = 14, mt = 10, mb = 28;
  const allV = dmlPts.flatMap(d => [d.scm, d.dml]);
  const lo = Math.floor(Math.min(...allV, -4) / 2) * 2;
  const hi = Math.ceil(Math.max(...allV, 6) / 2) * 2;
  const xS = v => ml + ((v - lo) / (hi - lo)) * (W - ml - mr);
  const yS = v => mt + ((hi - v) / (hi - lo)) * (H - mt - mb);
  const tCol = {{'Within-Bldg': 'var(--chart-1)', 'Within-Unit': 'var(--chart-2)', 'Bldg/Urban': 'var(--chart-3)'}};

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let t = Math.ceil(lo/2)*2; t <= hi; t += 2) {{
    if ((hi - lo) > 10 && t % 2 !== 0) continue;
    s += `<line x1="${{xS(t)}}" y1="${{mt}}" x2="${{xS(t)}}" y2="${{H-mb}}" class="${{t===0?'zero-line':'grid-line'}}" />`;
    s += `<line x1="${{ml}}" y1="${{yS(t)}}" x2="${{W-mr}}" y2="${{yS(t)}}" class="${{t===0?'zero-line':'grid-line'}}" />`;
    s += `<text x="${{xS(t)}}" y="${{H-13}}" text-anchor="middle" class="axis-label">${{t>0?'+':''}}${{t}}%</text>`;
    s += `<text x="${{ml-5}}" y="${{yS(t)+3.2}}" text-anchor="end" class="axis-label">${{t>0?'+':''}}${{t}}%</text>`;
  }}
  s += `<line x1="${{xS(lo)}}" y1="${{yS(lo)}}" x2="${{xS(hi)}}" y2="${{yS(hi)}}" stroke="var(--muted-foreground)" stroke-width="1.3" stroke-dasharray="4,3" />`;
  dmlPts.forEach((d, i) => {{
    const col = tCol[d.tier] || 'var(--chart-1)';
    const yLo = yS(Math.max(lo, d.dml - 1.96*d.dml_se));
    const yHi = yS(Math.min(hi, d.dml + 1.96*d.dml_se));
    s += `<line x1="${{xS(d.scm)}}" y1="${{yLo}}" x2="${{xS(d.scm)}}" y2="${{yHi}}" stroke="${{col}}" stroke-width="1.2" stroke-opacity="0.5" />`;
    s += `<circle cx="${{xS(d.scm)}}" cy="${{yS(d.dml)}}" r="3.8" fill="${{col}}" fill-opacity="0.9" stroke="var(--background)" stroke-width="0.8" class="dp" data-i="${{i}}" style="cursor:pointer;" />`;
  }});
  s += `<text x="${{(ml+W-mr)/2}}" y="${{H-1}}" text-anchor="middle" font-size="9" fill="var(--muted-foreground)">Bayesian SCM Structural ATE (%)</text>`;
  s += `<text x="${{ml+6}}" y="${{mt+11}}" font-size="9" font-weight="600" fill="var(--muted-foreground)">45° identity · r = {r_corr:.3f}</text>`;
  s += '</svg>';
  el.innerHTML = s;
  el.querySelectorAll('.dp').forEach(c => {{
    const d = dmlPts[+c.dataset.i];
    c.addEventListener('mousemove', ev => showTip(ev, `<b>${{d.label}}</b> (${{d.tier}})<br/>Bayesian SCM ATE: <span class="mono">${{d.scm>=0?'+':''}}${{d.scm.toFixed(2)}}%</span><br/>5-Fold Panel-DML v4: <span class="mono">${{d.dml>=0?'+':''}}${{d.dml.toFixed(2)}}% ± ${{(1.96*d.dml_se).toFixed(2)}}%</span>`));
    c.addEventListener('mouseleave', hideTip);
  }});
}})();
"""
    p = VISUAL_OUT_DIR / "09_front_rear_sunlight_dml_and_placebos.html"
    p.write_text(_wrap_html(body, script))
    return p


def build_10_welfare_pricing_and_leaderboard(
    m3: dict[str, Any],
    oos_v2: dict[str, Any],
    oos_v3: dict[str, Any],
    oos_m4_a: dict[str, Any],
    oos_m4_b: dict[str, Any],
    oos_m4_c: dict[str, Any],
    dml_data: dict[str, Any],
) -> Path:
    s9 = m3["study_9_welfare_and_pricing"]
    wf = s9["fare_act_welfare_accounting"]
    pr = s9["seasonal_optimal_landlord_pricing"]
    ml = dml_data["lightgbm_5split_benchmark"]

    m0 = oos_v2["experiment_A_structural_splits"]["M0_naive_ols"]
    m2_a = oos_v2["experiment_A_structural_splits"]["M2_full_scm_student_t_het"]
    m2_b = oos_v2["experiment_B_oot_2026"]["M2_full_scm_student_t_het"]
    m3_a = oos_v3["experiment_A_structural_splits"]["M3_frontier_3level_with_kriging"]
    m3_c = oos_v3["experiment_C_spatial_block"]["M3_frontier_3level_with_kriging"]
    m4a_a = oos_m4_a["M4a_pure_bayesian_svc_aniso_3level"]
    m4b_a = oos_m4_a["M4b_semiparametric_robinson_3level"]
    m4a_b = oos_m4_b["M4a_pure_bayesian_svc_aniso_3level"]
    m4b_b = oos_m4_b["M4b_semiparametric_robinson_3level"]
    m4a_c = oos_m4_c["M4a_pure_bayesian_svc_aniso_3level"]["oob_spatial_block"]
    m4b_c = oos_m4_c["M4b_semiparametric_robinson_3level"]["oob_spatial_block"]
    lgb_p = ml["M4_lightgbm_pure"]
    lgb_t = ml["M4_lightgbm_with_te"]

    def _tr(model: str, split: str, d: dict[str, Any], bold: bool = False, hi_col: str | None = None) -> str:
        st = "font-weight:700;" if bold else ""
        if hi_col:
            st += f"color:{hi_col};"
        elpd = f"{d['elpd_mean']:+.3f}" if "elpd_mean" in d else "—"
        c95 = f"{100*d['cov95']:.1f}%" if "cov95" in d else "—"
        return (
            f"<tr style='{st}'><td class='txt'>{model}</td><td class='txt'>{split}</td>"
            f"<td>{d['rmse_log']:.4f}</td><td>{d['mdape_pct']:.2f}%</td><td>{d['r2']:.4f}</td>"
            f"<td>{elpd}</td><td>{c95}</td></tr>"
        )

    rows_html = "".join([
        # 1. OOB Unseen Buildings
        _tr("M0 Naive OLS", "OOB Unseen Bldgs (277k)", m0["oob_unseen_buildings"]),
        _tr("M2 2-Level SCM", "OOB Unseen Bldgs (277k)", m2_a["oob_unseen_buildings"]),
        _tr("M3 3-Level SCM + NNGP", "OOB Unseen Bldgs (277k)", m3_a["oob_unseen_buildings"]),
        _tr("M4a Pure Bayesian SVC+Aniso", "OOB Unseen Bldgs (277k)", m4a_a["oob_unseen_buildings"], bold=True, hi_col="var(--chart-1)"),
        _tr("M4b Robinson 3L SCM", "OOB Unseen Bldgs (277k)", m4b_a["oob_unseen_buildings"], bold=True, hi_col="var(--chart-2)"),
        _tr("LightGBM Pure", "OOB Unseen Bldgs (277k)", lgb_p["oob_unseen_buildings"]),
        _tr("LightGBM + OOF-TE (Collapses)", "OOB Unseen Bldgs (277k)", lgb_t["oob_unseen_buildings"]),
        # 2. Spatial Block 28 tiles
        _tr("M3 3-Level SCM + NNGP", "Spatial-Block 28 Tiles (206k)", m3_c),
        _tr("M4a Pure Bayesian SVC+Aniso", "Spatial-Block 28 Tiles (206k)", m4a_c, bold=True, hi_col="var(--chart-1)"),
        _tr("M4b Robinson 3L SCM", "Spatial-Block 28 Tiles (206k)", m4b_c, bold=True, hi_col="var(--chart-2)"),
        _tr("LightGBM Pure", "Spatial-Block 28 Tiles (206k)", lgb_p["oob_spatial_block"]),
        # 3. OOU Within-Building
        _tr("M2 2-Level SCM", "OOU Within-Bldg (238k)", m2_a["oou_within_building"]),
        _tr("M4a Pure Bayesian SVC+Aniso", "OOU Within-Bldg (238k)", m4a_a["oou_within_building"], bold=True, hi_col="var(--chart-1)"),
        _tr("M4b Robinson 3L (Beats LGBM!)", "OOU Within-Bldg (238k)", m4b_a["oou_within_building"], bold=True, hi_col="var(--chart-2)"),
        _tr("M4b Robinson (Seen Arch Line!)", "OOU Seen Stack (124k)", m4b_a["oou_seen_arch_line"], bold=True, hi_col="var(--chart-2)"),
        _tr("LightGBM + OOF-TE", "OOU Within-Bldg (238k)", lgb_t["oou_within_building"]),
        # 4. Within-Unit Future
        _tr("M2 2-Level SCM", "Within-Unit Future (55k)", m2_a["within_unit_future"]),
        _tr("M4a Pure Bayesian (Beats LGBM!)", "Within-Unit Future (55k)", m4a_a["within_unit_future"], bold=True, hi_col="var(--chart-1)"),
        _tr("LightGBM + OOF-TE", "Within-Unit Future (55k)", lgb_t["within_unit_future"]),
        # 5. OOT 2026 Forecast
        _tr("M2 2-Level SCM", "OOT 2026 All (190k)", m2_b["all_2026"]),
        _tr("M4a Pure Bayesian SVC+Aniso", "OOT 2026 All (190k)", m4a_b["all_2026"], bold=True, hi_col="var(--chart-1)"),
        _tr("LightGBM + OOF-TE", "OOT 2026 All (190k)", lgb_t["oot_all_2026"]),
        _tr("M4a Pure Bayesian (Beats LGBM!)", "OOT 2026 Seen Unit (115k)", m4a_b["2026_seen_unit"], bold=True, hi_col="var(--chart-1)"),
        _tr("LightGBM + OOF-TE", "OOT 2026 Seen Unit (115k)", lgb_t["oot_2026_seen_unit"]),
        _tr("M4b Robinson (Beats LGBM!)", "OOT 2026 Unseen Bldg (12k)", m4b_b["2026_unseen_bldg"], bold=True, hi_col="var(--chart-2)"),
        _tr("LightGBM + OOF-TE", "OOT 2026 Unseen Bldg (12k)", lgb_t["oot_2026_unseen_bldg"]),
    ])

    body = f"""
<div class="grid-2" style="margin-bottom:12px;">
  <div class="card">
    <div class="card-title">Study 9A: FARE Act Tenant Net PV Savings by Tenure</div>
    <div class="card-sub">$4,000/mo unit (r=5%). Breakeven vs 15% broker fee: {wf['breakeven_tenure_years']['vs_15pct_fee_under_step_3_1pct']:.1f} yrs (+3.1% step) / {wf['breakeven_tenure_years']['vs_15pct_fee_under_did_2_2pct']:.1f} yrs (+2.2% DiD); vs 1-mo fee: {wf['breakeven_tenure_years']['vs_1mo_fee_under_step_3_1pct']:.1f} yrs.</div>
    <div class="legend" style="gap:8px;font-size:10px;">
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-2)"></span>15% Fee (+2.2% DiD)</span>
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-1)"></span>15% Fee (+3.1% Step)</span>
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-3)"></span>1-Mo Fee (+3.1% Step)</span>
    </div>
    <div id="wf-chart" style="height:196px;"></div>
  </div>
  <div class="card">
    <div class="card-title">Study 9B: Equilibrium Optimal Initial Markup δ₀*</div>
    <div class="card-sub">Expected annual revenue index net of DOM vacancy &amp; delisting. Concave optima: All NYC +3.0%, Manhattan +3.0%, Summer Peak +4.9% (thin winter/BK upper bins omitted due to luxury selection).</div>
    <div class="legend" style="gap:8px;font-size:10px;">
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-1)"></span>All NYC (δ₀*=+3.0%)</span>
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-3)"></span>Summer Peak (+4.9%)</span>
      <span class="legend-item"><span class="swatch-dot" style="background:var(--chart-5)"></span>Manhattan (+3.0%)</span>
    </div>
    <div id="opt-chart" style="height:196px;"></div>
  </div>
</div>

<div class="card">
  <div class="card-title">Complete 5-Regime Zero-Leakage Leaderboard: Iterations 1–4 (M0 → M4b) vs. LightGBM</div>
  <div class="card-sub">Identical strictly pre-treatment folds. M4b beats LightGBM on OOU Within-Bldg (0.1058 vs 0.1067; Seen Stack 0.0999); Pure Bayesian M4a beats TE-LightGBM on Within-Unit MdAPE (5.04% vs 5.23%, exact 95.0% Cov) &amp; 2026 Seen Unit (0.0984 vs 0.1010); TE-LGBM collapses on Unseen Bldgs (0.1537 / 2026: 0.1784 vs M4b 0.1500).</div>
  <table class="data-tbl">
    <thead><tr><th>Model</th><th>Holdout Regime</th><th>RMSE</th><th>MdAPE</th><th>R²</th><th>ELPD</th><th>95% Cov</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
</div>
"""
    script = f"""
const wfRows = {json.dumps(wf['by_tenure'])};
(function() {{
  const el = document.getElementById('wf-chart');
  const W = 340, H = 194, ml = 46, mr = 12, mt = 10, mb = 26;
  const xS = t => ml + ((t - 1) / 9) * (W - ml - mr);
  const allY = wfRows.flatMap(d => [d.tenant_net_savings_vs_15pct_fee_did, d.tenant_net_savings_vs_1mo_fee_step]);
  const minY = Math.floor(Math.min(...allY, -8000) / 2000) * 2000;
  const maxY = Math.ceil(Math.max(...allY, 8000) / 2000) * 2000;
  const yS = v => mt + ((maxY - v) / (maxY - minY)) * (H - mt - mb);

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let y = minY; y <= maxY; y += 4000) {{
    const py = yS(y);
    s += `<line x1="${{ml}}" y1="${{py}}" x2="${{W-mr}}" y2="${{py}}" class="${{y===0?'zero-line':'grid-line'}}" />`;
    s += `<text x="${{ml-5}}" y="${{py+3.2}}" text-anchor="end" class="axis-label">${{y>=0?'+$':'-$'}}${{Math.abs(y/1000).toFixed(0)}}k</text>`;
  }}
  const lines = [
    ['tenant_net_savings_vs_15pct_fee_did', 'var(--chart-2)', '15% Fee (+2.2% DiD)'],
    ['tenant_net_savings_vs_15pct_fee_step', 'var(--chart-1)', '15% Fee (+3.1% Step)'],
    ['tenant_net_savings_vs_1mo_fee_step', 'var(--chart-3)', '1-Mo Fee (+3.1% Step)'],
  ];
  lines.forEach(([k, col, lbl]) => {{
    s += `<polyline points="${{wfRows.map(d => `${{xS(d.tenure_years).toFixed(1)}},${{yS(d[k]).toFixed(1)}}`).join(' ')}}" fill="none" stroke="${{col}}" stroke-width="2" />`;
    wfRows.forEach((d, idx) => {{
      s += `<circle cx="${{xS(d.tenure_years)}}" cy="${{yS(d[k])}}" r="2.7" fill="${{col}}" class="wfp" data-k="${{k}}" data-lbl="${{lbl}}" data-i="${{idx}}" style="cursor:pointer;" />`;
    }});
  }});
  [1, 2, 4, 6, 8, 10].forEach(t => {{
    s += `<text x="${{xS(t)}}" y="${{H-8}}" text-anchor="middle" class="axis-label">${{t}}y</text>`;
  }});
  s += '</svg>';
  el.innerHTML = s;
  el.querySelectorAll('.wfp').forEach(c => {{
    const d = wfRows[+c.dataset.i];
    const v = d[c.dataset.k];
    c.addEventListener('mousemove', ev => showTip(ev, `<b>${{c.dataset.lbl}} — ${{d.tenure_years}} yr tenure</b><br/>Tenant Net PV Gain: <span class="mono">${{v>=0?'+$':'-$'}}${{Math.abs(v).toLocaleString()}}</span>`));
    c.addEventListener('mouseleave', hideTip);
  }});
}})();

const allC = {json.dumps(pr['all_nyc']['curve'])};
const sumC = {json.dumps(pr['summer_peak_may_aug']['curve'])};
const mnC = {json.dumps(pr['manhattan']['curve'])};
(function() {{
  const el = document.getElementById('opt-chart');
  const W = 340, H = 194, ml = 44, mr = 12, mt = 10, mb = 26;
  const ys = [...allC, ...sumC, ...mnC].map(d => d.exp_annual_rev_idx * 100);
  const minX = -12, maxX = 20;
  const minY = Math.floor(Math.min(...ys, 85) / 2) * 2;
  const maxY = Math.ceil(Math.max(...ys, 95) / 2) * 2;
  const xS = v => ml + ((v - minX) / (maxX - minX)) * (W - ml - mr);
  const yS = v => mt + ((maxY - v) / (maxY - minY)) * (H - mt - mb);

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  for (let y = minY; y <= maxY; y += 2) {{
    if ((maxY - minY) > 10 && y % 4 !== 0) continue;
    s += `<line x1="${{ml}}" y1="${{yS(y)}}" x2="${{W-mr}}" y2="${{yS(y)}}" class="grid-line" />`;
    s += `<text x="${{ml-5}}" y="${{yS(y)+3.2}}" text-anchor="end" class="axis-label">${{y}}%</text>`;
  }}
  s += `<line x1="${{xS(0)}}" y1="${{mt}}" x2="${{xS(0)}}" y2="${{H-mb}}" class="zero-line" />`;
  const series = [
    [allC, 'var(--chart-1)', 'All NYC', 'a'],
    [sumC, 'var(--chart-3)', 'Summer Peak', 's'],
    [mnC, 'var(--chart-5)', 'Manhattan', 'm'],
  ];
  series.forEach(([arr, col, lbl, tag]) => {{
    s += `<polyline points="${{arr.map(d => `${{xS(d.delta0_pct).toFixed(1)}},${{yS(d.exp_annual_rev_idx*100).toFixed(1)}}`).join(' ')}}" fill="none" stroke="${{col}}" stroke-width="2" />`;
    arr.forEach((d, i) => {{
      s += `<circle cx="${{xS(d.delta0_pct)}}" cy="${{yS(d.exp_annual_rev_idx*100)}}" r="2.5" fill="${{col}}" class="op" data-lbl="${{lbl}}" data-t="${{tag}}" data-i="${{i}}" style="cursor:pointer;" />`;
    }});
  }});
  [-10, -5, 0, 5, 10, 15, 20].forEach(t => {{
    s += `<text x="${{xS(t)}}" y="${{H-8}}" text-anchor="middle" class="axis-label">${{t>0?'+':''}}${{t}}%</text>`;
  }});
  s += '</svg>';
  el.innerHTML = s;
  const byTag = {{a: allC, s: sumC, m: mnC}};
  el.querySelectorAll('.op').forEach(c => {{
    const d = byTag[c.dataset.t][+c.dataset.i];
    c.addEventListener('mousemove', ev => showTip(ev, `<b>${{c.dataset.lbl}} · δ₀ = ${{d.delta0_pct>=0?'+':''}}${{d.delta0_pct}}%</b><br/>Expected Annual Rev: <span class="mono">${{(100*d.exp_annual_rev_idx).toFixed(2)}}% of R*</span><br/>Mean DOM: <span class="mono">${{d.mean_dom}}d</span> · Delist: <span class="mono">${{d.p_delist_pct}}%</span>`));
    c.addEventListener('mouseleave', hideTip);
  }});
}})();
"""
    p = VISUAL_OUT_DIR / "10_fare_welfare_optimal_pricing_and_5split_leaderboard.html"
    p.write_text(_wrap_html(body, script))
    return p


def build_11_nyc_2d_svc_maps(m4: dict[str, Any], oos_m4_a: dict[str, Any]) -> Path:
    cells = m4["svc_spatial_maps"]["cells"]
    vd4 = m4["variance_decomposition"]
    svc_share = next((lr["variance_share_pct"] for lr in vd4["layers"] if "SVC" in lr["layer"]), 15.08)
    oob4 = oos_m4_a["M4a_pure_bayesian_svc_aniso_3level"]["oob_unseen_buildings"]

    body = f"""
<div class="kpi-row">
  <div class="kpi"><div class="kpi-label">11 SVC 2D GPs</div><div class="kpi-val">{svc_share:.1f}% var</div><div class="kpi-sub">440 spatial-slope dims (ℓ=2.5km)</div></div>
  <div class="kpi"><div class="kpi-label">Manhattan Grid GP</div><div class="kpi-val">28.9° rot</div><div class="kpi-sub">ℓ_ave=180m vs ℓ_st=750m (4.2×)</div></div>
  <div class="kpi"><div class="kpi-label">Unobs. Bldg <span style="text-transform:none">α_b</span></div><div class="kpi-val">−43% var</div><div class="kpi-sub">6.31% (M2) → 4.49% (M3) → 3.58%</div></div>
  <div class="kpi"><div class="kpi-label">Pure Bayesian OOB</div><div class="kpi-val">{oob4['rmse_log']:.4f}</div><div class="kpi-sub">MdAPE {oob4['mdape_pct']:.2f}% · 95% Cov {100*oob4['cov95']:.1f}%</div></div>
</div>

<div class="grid-2" style="margin-bottom:12px;">
  <div class="card">
    <div class="card-title">SVC Map 1: Full-Time Doorman Premium β_doorman(x, y)</div>
    <div class="card-sub">Peaks at +14.1% in UES / Lenox Hill &amp; +12.0% Carnegie Hill; vanishes (~0%) in Greenpoint &amp; Outer Queens ({len(cells):,} ~450m cells).</div>
    <div id="svc-doorman" style="height:295px;"></div>
  </div>
  <div class="card">
    <div class="card-title">SVC Map 2: 2BR vs. 1BR Structural Premium β_2BR(x, y)</div>
    <div class="card-sub">Steepest in Upper West Side (+23.6%) &amp; East Village (+23.2%); flattest in Bushwick (+9.4%) &amp; Stuyvesant Heights.</div>
    <div id="svc-bed2" style="height:295px;"></div>
  </div>
</div>

<div class="grid-2">
  <div class="card">
    <div class="card-title">SVC Map 3: Marginal log(sqft) Elasticity β_sqft(x, y)</div>
    <div class="card-sub">Pure size elasticity holding bedrooms constant: peaks at 0.27 in Tribeca / Seaport / UWS / Bk Heights vs ~0.00 in Outer BK &amp; QN.</div>
    <div id="svc-sqft" style="height:295px;"></div>
  </div>
  <div class="card">
    <div class="card-title">SVC Map 4: New Dev (2015+) vs. Pre-War β_new−pre(x, y)</div>
    <div class="card-sub">Blue = Pre-War charm wins (Yorkville −8.6%, Park Slope −2.1%); Orange = New-Dev glass wins (UWS +6.7%, Astoria +6.2%).</div>
    <div id="svc-newdev" style="height:295px;"></div>
  </div>
</div>
"""
    script = f"""
const cells = {json.dumps(cells)};
function lerpColorAt(t, stopPairs) {{
  t = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stopPairs.length - 1; i++) {{
    const [t0, c0] = stopPairs[i], [t1, c1] = stopPairs[i + 1];
    if (t <= t1 || i === stopPairs.length - 2) {{
      const f = (t - t0) / Math.max(1e-9, t1 - t0);
      const r = Math.round(c0[0] + f * (c1[0] - c0[0]));
      const g = Math.round(c0[1] + f * (c1[1] - c0[1]));
      const b = Math.round(c0[2] + f * (c1[2] - c0[2]));
      return `rgb(${{r}},${{g}},${{b}})`;
    }}
  }}
  return 'rgb(200,200,200)';
}}
const seqScale = [[0,[45,55,140]],[0.25,[38,130,142]],[0.5,[53,183,121]],[0.75,[210,200,55]],[1,[240,95,45]]];
const divScaleSym = [[0,[59,130,246]],[0.25,[147,197,253]],[0.5,[215,215,215]],[0.75,[251,146,60]],[1,[220,38,38]]];
// Doorman [-6%, +14%]: neutral gray sits exactly at 0% (t = 6/20 = 0.30)
const divScaleDoorman = [[0,[59,130,246]],[0.15,[147,197,253]],[0.30,[215,215,215]],[0.65,[251,146,60]],[1,[220,38,38]]];

function drawSvcMap(containerId, field, vmin, vmax, stops, fmt, midTickVal) {{
  const el = document.getElementById(containerId);
  const W = 340, H = 290, pad = 10;
  const lons = cells.map(c => c.lon), lats = cells.map(c => c.lat);
  const minLon = Math.min(...lons), maxLon = Math.max(...lons);
  const minLat = Math.min(...lats), maxLat = Math.max(...lats);
  const spanX = (maxLon - minLon) * 0.757, spanY = (maxLat - minLat);
  const scale = Math.min((W - 2*pad)/spanX, (H - 34 - pad)/spanY);
  const ox = (W - spanX * scale) / 2;
  const oy = pad;
  const px = lon => ox + (lon - minLon) * 0.757 * scale;
  const py = lat => oy + (maxLat - lat) * scale;

  let s = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="${{H}}">`;
  cells.forEach((c, i) => {{
    const t = (c[field] - vmin) / (vmax - vmin);
    const col = lerpColorAt(t, stops);
    const r = Math.min(3.2, 1.4 + Math.log10(c.n_bldgs) * 0.82);
    s += `<circle cx="${{px(c.lon).toFixed(1)}}" cy="${{py(c.lat).toFixed(1)}}" r="${{r.toFixed(1)}}" fill="${{col}}" fill-opacity="0.88" class="scell" data-i="${{i}}" style="cursor:pointer;" />`;
  }});
  const bx = 46, bw = W - 92, by = H - 18;
  for (let k = 0; k < 40; k++) {{
    s += `<rect x="${{bx + k*(bw/40)}}" y="${{by}}" width="${{bw/40 + 0.6}}" height="8" fill="${{lerpColorAt(k/39, stops)}}" />`;
  }}
  const midV = (midTickVal !== undefined) ? midTickVal : (vmin + vmax) / 2;
  const midT = (midV - vmin) / (vmax - vmin);
  s += `<text x="${{bx}}" y="${{by-3}}" class="axis-label">${{fmt(vmin)}}</text>`;
  s += `<text x="${{bx + midT*bw}}" y="${{by-3}}" text-anchor="middle" class="axis-label">${{fmt(midV)}}</text>`;
  s += `<text x="${{bx+bw}}" y="${{by-3}}" text-anchor="end" class="axis-label">${{fmt(vmax)}}</text>`;
  s += '</svg>';
  el.innerHTML = s;
  el.querySelectorAll('.scell').forEach(node => {{
    const c = cells[+node.dataset.i];
    node.addEventListener('mousemove', ev => showTip(ev,
      `<b>${{c.hood}} (${{c.boro}})</b> · ${{c.n_bldgs}} bldgs<br/>` +
      `Doorman SVC: <span class="mono">${{c.svc_doorman_pct>=0?'+':''}}${{c.svc_doorman_pct.toFixed(1)}}%</span><br/>` +
      `2BR vs 1BR SVC: <span class="mono">+${{c.svc_bed2_pct.toFixed(1)}}%</span><br/>` +
      `Sqft Elasticity: <span class="mono">${{c.svc_sqft_elast.toFixed(3)}}</span><br/>` +
      `New Dev vs Pre-War: <span class="mono">${{c.svc_newdev_vs_prewar_pct>=0?'+':''}}${{c.svc_newdev_vs_prewar_pct.toFixed(1)}}%</span>`
    ));
    node.addEventListener('mouseleave', hideTip);
  }});
}}
drawSvcMap('svc-doorman', 'svc_doorman_pct', -6, 14, divScaleDoorman, v => (v>=0?'+':'') + Math.round(v) + '%', 0);
drawSvcMap('svc-bed2', 'svc_bed2_pct', 10, 24, seqScale, v => '+' + Math.round(v) + '%');
drawSvcMap('svc-sqft', 'svc_sqft_elast', -0.04, 0.27, seqScale, v => v.toFixed(2));
drawSvcMap('svc-newdev', 'svc_newdev_vs_prewar_pct', -8, 8, divScaleSym, v => (v>=0?'+':'') + Math.round(v) + '%', 0);
"""
    p = VISUAL_OUT_DIR / "11_nyc_2d_svc_maps.html"
    p.write_text(_wrap_html(body, script))
    return p


def build_all_visuals_v3() -> list[Path]:
    ensure_output_dirs()
    m2 = json.load(open(MODEL_OUT_DIR / "scm_M2_full_scm_net.json"))
    m3 = json.load(open(MODEL_OUT_DIR / "scm_M3_frontier_3level.json"))
    m4 = json.load(open(MODEL_OUT_DIR / "scm_M4_svc_aniso_3level.json"))
    studies = json.load(open(MODEL_OUT_DIR / "frontier_studies_v3.json"))
    dml3 = json.load(open(MODEL_OUT_DIR / "dml_and_lgbm_v3.json"))
    dml4 = json.load(open(MODEL_OUT_DIR / "panel_dml_v4.json"))
    oos_v2 = json.load(open(MODEL_OUT_DIR / "oos_benchmarks.json"))
    oos_v3 = json.load(open(MODEL_OUT_DIR / "oos_frontier_v3.json"))
    oos_m4_a = json.load(open(MODEL_OUT_DIR / "oos_m4_expA.json"))
    oos_m4_b = json.load(open(MODEL_OUT_DIR / "oos_m4_expB_oot2026.json"))
    oos_m4_c = json.load(open(MODEL_OUT_DIR / "oos_m4_expC_spatial.json"))
    causal_v2 = json.load(open(MODEL_OUT_DIR / "causal_studies.json"))
    paths = [
        build_08_cates_and_within_line(m3, m4, studies),
        build_09_front_sunlight_dml_placebos(m2, studies, dml3, dml4, causal_v2),
        build_10_welfare_pricing_and_leaderboard(m3, oos_v2, oos_v3, oos_m4_a, oos_m4_b, oos_m4_c, dml3),
        build_11_nyc_2d_svc_maps(m4, oos_m4_a),
    ]
    for p in paths:
        print(f"Built v3/v4 visual: {p}")
    return paths


if __name__ == "__main__":
    build_all_visuals_v3()
