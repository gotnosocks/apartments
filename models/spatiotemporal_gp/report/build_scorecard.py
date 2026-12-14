"""Build crisp, theme-aware inline HTML scorecard for the 8-model ST0..ST4 vs GP1..GP3 ablation."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT_JSON_DIR = ROOT / "docs/notes/spatiotemporal-location-premium-2026-12-13"
SCRATCH_DIR = OUT_JSON_DIR

VARIANTS = [
    ("ST0_legacy_3era", "ST0", "Legacy 3-era ramp (Euclidean)", False),
    ("ST1_barrier_aniso_static", "ST1", "Barrier + 28.9° static only", False),
    ("ST2_separable_kronecker_rw1", "ST2", "Separable Matérn ⊗ RW1 + hoods", False),
    ("ST3_nonsep_multiscale_seas", "ST3", "Multi-scale ST-GP + hoods/boro×t", False),
    ("ST4_nonsep_hood_stkrig", "ST4", "ST3 + Hood×t RW1 + micro-ST krig", False),
    ("GP1_pure_rw1", "GP1", "Pure GP · Break-RW1 (0 hood/boro×t)", True),
    ("GP2_pure_matern12_ou", "GP2", "Pure GP · Stationary OU (Mat-1/2)", True),
    ("GP3_pure_matern32", "GP3", "Pure GP · Stationary C¹ Mat-3/2", True),
]


def load_all() -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for v, _, _, _ in VARIANTS:
        out[v] = {}
        for exp in ("expA", "expB_oot2026", "expC_spatial"):
            out[v][exp] = json.loads((OUT_JSON_DIR / f"oos_{v}_{exp}.json").read_text())
    return out


def build_scorecard_html(res: dict[str, dict[str, dict]]) -> str:
    # Build Q1..Q4 OOT-2026 SVG charts (Left: RMSE, Right: ELPD)
    q_series = [
        ("GP1_pure_rw1", "GP1 Pure RW1 (Winner)", "var(--chart-1)", "2.4", "none"),
        ("GP3_pure_matern32", "GP3 Matérn-3/2 (C¹)", "var(--chart-2)", "2.0", "none"),
        (
            "GP2_pure_matern12_ou",
            "GP2 Matérn-1/2 (OU)",
            "var(--chart-3)",
            "1.9",
            "none",
        ),
        (
            "ST3_nonsep_multiscale_seas",
            "ST3 Hybrid (uncentered)",
            "var(--chart-5)",
            "1.6",
            "4,3",
        ),
        (
            "ST0_legacy_3era",
            "ST0 Legacy 3-era",
            "var(--muted-foreground)",
            "1.5",
            "2,2",
        ),
    ]

    def render_q_chart(
        metric_key: str,
        title: str,
        kicker: str,
        ymin: float,
        ymax: float,
        ticks: list[float],
        fmt: str,
        better_dir: str,
    ) -> str:
        ml, mr, mt, mb = 44.0, 24.0, 14.0, 24.0
        pw, ph = 256.0, 152.0
        w_tot, h_tot = ml + pw + mr, mt + ph + mb

        def sx(qi: int) -> float:
            return ml + (qi / 3.0) * pw

        def sy(v: float) -> float:
            return mt + (1.0 - (v - ymin) / (ymax - ymin)) * ph

        grid = []
        for tv in ticks:
            yy = sy(tv)
            grid.append(
                f'<line x1="{ml:.1f}" y1="{yy:.1f}" x2="{ml + pw:.1f}" y2="{yy:.1f}" stroke="var(--border)" stroke-width="0.7" stroke-dasharray="3,3"/>'
                f'<text x="{ml - 5:.1f}" y="{yy + 3:.1f}" text-anchor="end" font-size="8.5" class="mono" fill="var(--muted-foreground)">{fmt.format(tv)}</text>'
            )

        xticks = []
        for qi, qlbl in enumerate(["2026 Q1", "2026 Q2", "2026 Q3", "2026 Q4"]):
            tx = sx(qi)
            xticks.append(
                f'<line x1="{tx:.1f}" y1="{mt:.1f}" x2="{tx:.1f}" y2="{mt + ph:.1f}" stroke="var(--border)" stroke-width="0.6" opacity="0.45"/>'
                f'<text x="{tx:.1f}" y="{mt + ph + 14:.1f}" text-anchor="middle" font-size="8.5" class="mono" fill="var(--muted-foreground)">{qlbl}</text>'
            )

        lines = []
        for v_key, _, col, sw, dash in q_series:
            sl = res[v_key]["expB_oot2026"]["surgical_slices"]["2026_seen_unit"]
            vals = [sl[f"2026_Q{q}"][metric_key] for q in (1, 2, 3, 4)]
            pts = " ".join(f"{sx(i):.1f},{sy(vals[i]):.1f}" for i in range(4))
            dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
            lines.append(
                f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr} stroke-linejoin="round" stroke-linecap="round"/>'
            )
            r_dot = 3.2 if v_key == "GP1_pure_rw1" else 2.4
            for i in range(4):
                lines.append(
                    f'<circle cx="{sx(i):.1f}" cy="{sy(vals[i]):.1f}" r="{r_dot}" fill="{col}" stroke="var(--card)" stroke-width="0.9"/>'
                )

        return f"""
        <div class="subcard">
          <div class="sc-top">
            <div>
              <div class="sc-kicker">{kicker}</div>
              <div class="sc-title">{title}</div>
            </div>
            <span class="dir-tag">{better_dir}</span>
          </div>
          <svg class="q-svg" viewBox="0 0 {w_tot:.0f} {h_tot:.0f}" height="{h_tot:.0f}" role="img" aria-label="{title}">
            {"".join(grid)}
            {"".join(xticks)}
            {"".join(lines)}
            <rect x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="none" stroke="var(--border)" stroke-width="0.9"/>
          </svg>
        </div>
        """

    c_rmse = render_q_chart(
        "rmse_log",
        "2026 Seen-Unit Log RMSE by Horizon",
        "Point Accuracy (Q1 Velocity vs Q3–Q4 Persistence)",
        0.088,
        0.120,
        [0.090, 0.095, 0.100, 0.105, 0.110, 0.115],
        "{:.3f}",
        "↓ lower better",
    )
    c_elpd = render_q_chart(
        "elpd_mean",
        "2026 Seen-Unit Predictive ELPD by Horizon",
        "Probabilistic Calibration (Double-Centering Win)",
        0.77,
        1.05,
        [0.80, 0.85, 0.90, 0.95, 1.00],
        "{:+.2f}",
        "↑ higher better",
    )

    legend_html = "".join(
        f'<span class="leg-item"><span class="leg-line" style="border-top: 2.5px {"dashed" if dash != "none" else "solid"} {col};"></span>{lbl}</span>'
        for _, lbl, col, _, dash in q_series
    )

    # Full 8-model benchmark table rows
    # Precompute best values per column for subtle highlighting
    wuf_best = min(
        res[v]["expA"]["metrics_with_kriging"]["within_unit_future"]["rmse_log"]
        for v, *_ in VARIANTS
    )
    oob_best = min(
        res[v]["expA"]["metrics_with_kriging"]["oob_unseen_buildings"]["rmse_log"]
        for v, *_ in VARIANTS
    )
    su26_rm_best = min(
        res[v]["expB_oot2026"]["metrics_with_kriging"]["2026_seen_unit"]["rmse_log"]
        for v, *_ in VARIANTS
    )
    su26_el_best = max(
        res[v]["expB_oot2026"]["metrics_with_kriging"]["2026_seen_unit"]["elpd_mean"]
        for v, *_ in VARIANTS
    )
    sp_all_best = min(
        res[v]["expC_spatial"]["metrics_with_kriging"]["oob_spatial_block"]["rmse_log"]
        for v, *_ in VARIANTS
    )
    sp_mn_best = min(
        res[v]["expC_spatial"]["surgical_slices"]["oob_spatial_block"][
            "manhattan_island"
        ]["rmse_log"]
        for v, *_ in VARIANTS
    )

    rows_html = []
    for v_key, code, desc, is_pure in VARIANTS:
        mA = res[v_key]["expA"]["metrics_with_kriging"]
        mB = res[v_key]["expB_oot2026"]["metrics_with_kriging"]
        mC = res[v_key]["expC_spatial"]["metrics_with_kriging"]["oob_spatial_block"]
        sC = res[v_key]["expC_spatial"]["surgical_slices"]["oob_spatial_block"]
        P = res[v_key]["expA"]["n_params"]

        wuf_r = mA["within_unit_future"]["rmse_log"]
        wuf_e = mA["within_unit_future"]["elpd_mean"]
        oob_r = mA["oob_unseen_buildings"]["rmse_log"]
        su_r = mB["2026_seen_unit"]["rmse_log"]
        su_e = mB["2026_seen_unit"]["elpd_mean"]
        su_c = 100.0 * mB["2026_seen_unit"]["cov95"]
        sp_r = mC["rmse_log"]
        mn_r = sC["manhattan_island"]["rmse_log"]
        bk_r = sC["bk_qn_landmass"]["rmse_log"]

        cls_row = (
            "win-row" if v_key == "GP1_pure_rw1" else ("pure-row" if is_pure else "")
        )

        def fmt_cell(
            val: float, best: float, tol: float, fmt_s: str, higher: bool = False
        ) -> str:
            is_best = (val >= best - tol) if higher else (val <= best + tol)
            return (
                f'<span class="best-val">{fmt_s.format(val)}</span>'
                if is_best
                else fmt_s.format(val)
            )

        badge = '<span class="pure-pill">Pure GP</span>' if is_pure else ""
        rows_html.append(f"""
        <tr class="{cls_row}">
          <td class="v-col">
            <span class="v-code mono">{code}</span> {badge}
            <span class="v-desc">{desc}</span>
          </td>
          <td class="r mono muted">{P}</td>
          <td class="r mono">{fmt_cell(wuf_r, wuf_best, 0.00005, "{:.4f}")}</td>
          <td class="r mono muted">{wuf_e:+.3f}</td>
          <td class="r mono">{fmt_cell(oob_r, oob_best, 0.00005, "{:.4f}")}</td>
          <td class="r mono">{fmt_cell(su_r, su26_rm_best, 0.00005, "{:.4f}")}</td>
          <td class="r mono">{fmt_cell(su_e, su26_el_best, 0.0002, "{:+.4f}", higher=True)}</td>
          <td class="r mono muted">{su_c:.1f}%</td>
          <td class="r mono">{fmt_cell(sp_r, sp_all_best, 0.00005, "{:.4f}")}</td>
          <td class="r mono muted">{fmt_cell(mn_r, sp_mn_best, 0.0003, "{:.4f}")} / {bk_r:.4f}</td>
        </tr>
        """)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Spatiotemporal GP Ablation Scorecard (ST0–ST4 vs Pure GP1–GP3)</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0;
    background: transparent;
    color: var(--foreground);
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif);
    font-size: 12.5px;
    line-height: 1.4;
  }}
  .wrap {{ width: 100%; display: flex; flex-direction: column; gap: 12px; }}
  .mono {{ font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace); }}
  .muted {{ color: var(--muted-foreground); }}

  .band {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius, 10px);
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .band-head {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px; }}
  .band-title {{ font-size: 13.5px; font-weight: 650; color: var(--foreground); }}
  .band-sub {{ font-size: 10.8px; color: var(--muted-foreground); }}

  .two-col {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }}
  @media (max-width: 580px) {{ .two-col {{ grid-template-columns: 1fr; }} }}

  .subcard {{
    background: var(--background);
    border: 1px solid var(--border);
    border-radius: calc(var(--radius, 10px) - 2px);
    padding: 10px 10px 6px 10px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .sc-top {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 6px; }}
  .sc-kicker {{ font-size: 9.2px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--chart-1); }}
  .sc-title {{ font-size: 11.5px; font-weight: 650; color: var(--foreground); }}
  .dir-tag {{
    font-size: 9px; font-weight: 650; padding: 1px 6px; border-radius: 99px;
    background: var(--secondary); color: var(--muted-foreground); white-space: nowrap;
  }}
  svg.q-svg {{ width: 100%; height: auto; display: block; }}

  .leg-bar {{
    display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 10.3px;
    color: var(--foreground); padding-top: 2px;
  }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 6px; font-weight: 550; }}
  .leg-line {{ width: 16px; height: 0; display: inline-block; }}

  .tbl-wrap {{ width: 100%; overflow-x: auto; }}
  table.sc {{ width: 100%; border-collapse: collapse; font-size: 10.7px; }}
  table.sc th {{
    text-align: left; font-size: 9.6px; font-weight: 650; color: var(--muted-foreground);
    padding: 5px 5px 7px 5px; border-bottom: 1px solid var(--border); white-space: nowrap;
  }}
  table.sc th.r, table.sc td.r {{ text-align: right; }}
  table.sc td {{
    padding: 6px 5px; border-bottom: 1px solid color-mix(in srgb, var(--border) 55%, transparent);
    vertical-align: middle; white-space: nowrap;
  }}
  table.sc tr:last-child td {{ border-bottom: none; }}
  table.sc tr.pure-row {{ background: color-mix(in srgb, var(--chart-2) 5%, transparent); }}
  table.sc tr.win-row {{ background: color-mix(in srgb, var(--chart-1) 10%, transparent); }}
  .v-col {{ min-width: 158px; white-space: normal !important; }}
  .v-code {{ font-weight: 750; font-size: 11px; color: var(--foreground); }}
  .v-desc {{ display: block; font-size: 9.6px; color: var(--muted-foreground); line-height: 1.25; }}
  .pure-pill {{
    display: inline-block; font-size: 8.5px; font-weight: 700; padding: 1px 5px; border-radius: 99px;
    background: color-mix(in srgb, var(--chart-1) 20%, transparent); color: var(--chart-1);
    vertical-align: middle; margin-left: 2px;
  }}
  .best-val {{ font-weight: 750; color: var(--chart-1); }}

  .takeaway {{
    background: var(--background);
    border-left: 3px solid var(--chart-1);
    border-radius: 4px;
    padding: 8px 11px;
    font-size: 11px;
    color: var(--muted-foreground);
  }}
  .takeaway strong {{ color: var(--foreground); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="band">
    <div class="band-head">
      <div class="band-title">1 · OOT-2026 Temporal GP Kernel Showdown (Q1 Velocity vs. Q3–Q4 Non-Stationarity)</div>
      <div class="band-sub">n = 114,930 seen units held out across full-year 2026 · Identical P = 1,985 across GP1–GP3</div>
    </div>
    <div class="two-col">
      {c_rmse}
      {c_elpd}
    </div>
    <div class="leg-bar">{legend_html}</div>
    <div class="takeaway">
      <strong>Key physical finding:</strong> Stationary Matérn-3/2 (<strong>GP3</strong>) wins Q1 (0–3 mo ahead, <code>0.0908 / +1.025</code>) via smooth velocity carry, but both stationary kernels (<strong>GP2/GP3</strong>) mean-revert Williamsburg &amp; Prime Manhattan toward 2014–25 averages by Q3–Q4. Non-stationary break-aware RW1 (<strong>GP1</strong>) preserves permanent regime shifts and is the <strong>only model to beat ST0 on both RMSE (0.0964) and ELPD (+0.9726)</strong> across full-year 2026.
    </div>
  </div>

  <div class="band">
    <div class="band-head">
      <div class="band-title">2 · Complete 8-Model Controlled Scorecard (Same Lean Core &amp; 3-Level Entity Hierarchy)</div>
      <div class="band-sub">expA (OOB/WUF) · expB (Full-Year 2026 Holdout) · expC (28 Held-Out 1.5 km Spatial Blocks)</div>
    </div>
    <div class="tbl-wrap">
      <table class="sc">
        <thead>
          <tr>
            <th>Model</th>
            <th class="r">P</th>
            <th class="r">WUF RM</th>
            <th class="r">WUF EL</th>
            <th class="r">OOB RM</th>
            <th class="r">26SU RM</th>
            <th class="r">26SU ELPD</th>
            <th class="r">C95</th>
            <th class="r">SpBlk RM</th>
            <th class="r">MN / BKQN</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
  </div>
</div>
</body>
</html>
"""


def main() -> None:
    res = load_all()
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    out_p = SCRATCH_DIR / "st_gp_ablation_scorecard.html"
    out_p.write_text(build_scorecard_html(res))
    print(f"Wrote {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
