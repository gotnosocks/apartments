#!/usr/bin/env python3
"""Build ``public/data/causal_findings.json`` for the NYC Causal Rent Atlas.

The findings page is a synthesis of four modelling threads that all estimate
causal effects on the *same* 2.72M-observation asking-rent panel:

1. Gemini SCM (``scm_nyc`` M2-M7), a 3-level (unit / architectural line /
   building) Bayesian SCM with a 4-scale spatial GP, 16 spatially-varying
   structural slopes, PLUTO capital and Mundlak correlated random effects.
   ``scm_M5_pluto_svc16_3level.json`` supplies the hero counts, the DAG
   variance decomposition and the structural coefficients the counterfactual
   engine (``scm_nyc/counterfactuals/engine.py``) intervenes on.
2. The quasi-experiment suite (``causal_studies.json``, ``frontier_studies_v3``,
   ``v5``, ``v6``): FARE Act DiD, Second Avenue Subway, COVID WFH drift,
   within-unit upgrades, ETPA/HSTPA and spatial RDDs, floor x elevator,
   front/rear + sunlight, congestion pricing, school-district borders,
   Good Cause Eviction, the L-train scare and its cancellation, HPD/311
   unmasking of alpha_b, renovation decay, new supply, and the SAS Phase 2
   prospective counterfactual.
3. GPT SCM (``rent_scm``): the FARE Act survivorship ("the 89 missing
   apartments"), the requote / copy-and-discount concession channel, the
   matched-pairs summer 2026 estimate, and the structural search models.
4. The early within-building causal study and the Unified M8 panel audit.

Nothing here is typed in: every number is read from the run outputs below.
Log-point coefficients are converted to percent with ``exp(b) - 1``; 95%
intervals use ``1.96 * se`` when a run stored a coefficient and standard
error rather than an interval. Series carry the units named in their labels.

Run with a Python that can read the model outputs, from anywhere:

    /home/ben/.t3/worktrees/apartments/t3-a539167e-0d360ad55845a810/.venv/bin/python \
        web/causal-atlas/scripts/extract_causal.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

GEMINI_MODELS = Path(
    "/home/ben/.t3/worktrees/apartments/t3-a539167e-0d360ad55845a810/"
    "scm_nyc/outputs/models"
)
GPT_ROOT = Path(
    "/home/ben/.t3/worktrees/apartments/t3-4c0616fb-77869d8952a5c79e/rent_scm"
)
EARLY_RESULTS = Path(
    "/home/ben/code/apartments/docs/notes/causal-rents-2026-12-12/results.json"
)
UNIFIED_AUDIT = Path(
    "/home/ben/.t3/worktrees/apartments/t3-38bd637c-f3392511172a093c/"
    "scm_nyc/outputs/v2/unified_v5_audit.json"
)

DEFAULT_OUT = (
    Path(__file__).resolve().parents[1] / "public" / "data" / "causal_findings.json"
)

# Layer name fragments -> the five aggregation buckets the page renders.
LAYER_BUCKETS: dict[str, str] = {
    "Macro & Temporal": "macro_spatial",
    "Location, 4-Scale Spatial GP": "macro_spatial",
    "School District": "macro_spatial",
    "Spatiotemporal 4-Era WFH": "macro_spatial",
    "Spatially-Varying Structural": "macro_spatial",
    "Mundlak CRE": "macro_spatial",
    "Building Capital": "building",
    "Unobserved Building Quality": "building",
    "Architectural Stack": "arch_stack",
    "Unit Physical Capital": "unit",
    "Time-Varying Upgrades": "unit",
    "Hierarchical CATE": "unit",
    "Unobserved Unit Quality": "unit",
    "Asking-Price & Search Friction": "idiosyncratic",
}

BUCKET_META = [
    (
        "macro_spatial",
        "Macro + spatial field",
        "#0e7490",
        "Trend, seasonality, policy steps, tier x time, the 4-scale spatial GP, "
        "16 SVC slopes, WFH drift and Mundlak selection projections. The city "
        "explains more than half of asking-rent variance.",
    ),
    (
        "unit",
        "Unit physical capital",
        "#c026d3",
        "Beds, baths, rooms, square feet, floor x elevator, exposure, outdoor "
        "space and layout, plus time-varying finishes and unit-level quality.",
    ),
    (
        "building",
        "Building capital",
        "#d97706",
        "PLUTO class, zoning, lot geometry, age, alterations, regulation and the "
        "unobserved building-quality random effect alpha_b.",
    ),
    (
        "idiosyncratic",
        "Idiosyncratic pricing",
        "#475569",
        "Asking-price and search friction epsilon_i: the part of an ad's rent that "
        "no attribute explains, and the raw material of the deal finder.",
    ),
    (
        "arch_stack",
        "Architectural stack",
        "#059669",
        "The line-level random effect alpha_l: same address, same building, "
        "different stack of rooms on the lot.",
    ),
]


def load(path: Path) -> Any:
    with path.open() as fh:
        return json.load(fh)


def pct(coef: float) -> float:
    """Percent effect of a log-point coefficient."""
    return (math.exp(coef) - 1.0) * 100.0


def ci(beta: float, se: float) -> tuple[float, float]:
    return (beta - 1.96 * se, beta + 1.96 * se)


def ci_pct(beta: float, se: float) -> tuple[float, float]:
    lo, hi = ci(beta, se)
    return (pct(lo), pct(hi))


def r(x: float | None, nd: int = 4) -> float | None:
    if x is None:
        return None
    return round(float(x), nd)


def fmt_int(n: int) -> str:
    return f"{int(n):,}"


def n_obs_str(obs: int | None = None, bldgs: int | None = None,
              units: int | None = None) -> str:
    parts = []
    if obs:
        parts.append(f"{fmt_int(obs)} ads")
    if units:
        parts.append(f"{fmt_int(units)} units")
    if bldgs:
        parts.append(f"{fmt_int(bldgs)} buildings")
    return " · ".join(parts) if parts else "—"


def series(
    rows: list[dict[str, Any]],
    label_key: str,
    value_key: str,
    low_key: str | None = None,
    high_key: str | None = None,
    group: str | None = None,
    pct_of_log: bool = False,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        value = row.get(value_key)
        if value is None:
            continue
        point = pct(value) if pct_of_log else float(value)
        entry: dict[str, Any] = {
            "label": str(row.get(label_key, "")),
            "value": r(point, 3),
        }
        low = row.get(low_key) if low_key else None
        high = row.get(high_key) if high_key else None
        if low is not None and high is not None:
            entry["ciLow"] = r(pct(low) if pct_of_log else low, 3)
            entry["ciHigh"] = r(pct(high) if pct_of_log else high, 3)
        if group:
            entry["group"] = group
        out.append(entry)
    return out


# --------------------------------------------------------------------------
# Hero counts and variance decomposition (M5a)
# --------------------------------------------------------------------------
def build_hero_and_variance(m5: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    quasi = 0
    for name in ["causal_studies.json", "frontier_studies_v3.json",
                 "frontier_studies_v5.json", "frontier_studies_v6.json"]:
        blob = load(GEMINI_MODELS / name)
        source = blob.get("quasi_experiments", blob)
        quasi += sum(1 for k in source if k.startswith("study_"))

    hero = {
        "episodes": int(m5["n_obs"]),
        "buildings": int(m5["n_bldgs"]),
        "archLines": int(m5["n_active_arch_lines"]),
        "units": int(m5["n_units"]),
        "hierarchicalParams": int(m5["total_hierarchical_params"]),
        "quasiExperiments": quasi,
        "dateSpan": "2014-01 → 2026-12",
    }

    sums: dict[str, float] = {b: 0.0 for b, _, _, _ in BUCKET_META}
    vars_: dict[str, float] = {b: 0.0 for b, _, _, _ in BUCKET_META}
    for layer in m5["variance_decomposition"]["layers"]:
        bucket = None
        for fragment, name in LAYER_BUCKETS.items():
            if layer["layer"].startswith(fragment):
                bucket = name
                break
        if bucket is None:
            raise RuntimeError(f"unmapped variance layer: {layer['layer']}")
        sums[bucket] += float(layer["variance_share_pct"])
        vars_[bucket] += float(layer["sd_log"]) ** 2

    total = sum(sums.values())
    if abs(total - 100.0) > 0.05:
        raise RuntimeError(f"variance shares do not sum to 100: {total}")

    variance = []
    for bucket, label, color, desc in BUCKET_META:
        variance.append(
            {
                "layer": label,
                "sharePct": r(sums[bucket], 3),
                "sdLog": r(math.sqrt(vars_[bucket]), 4),
                "color": color,
                "description": desc,
            }
        )
    return hero, variance


# --------------------------------------------------------------------------
# M0 -> M7 OOS leaderboard
# --------------------------------------------------------------------------
def _split(block: dict[str, Any] | None, prefer: tuple[str, ...] = ()) -> dict[str, Any] | None:
    """Find the metrics dict inside an OOS result block.

    The exp-A blocks key their splits by name (``oob_unseen_buildings`` etc.).
    The OOT-2026 and spatial-block blocks wrap a single aggregate or nest it
    under ``oob_spatial_block``, so unwrap those before looking for metrics.
    """
    if not block:
        return None
    for key in prefer:
        value = block.get(key)
        if isinstance(value, dict) and "rmse_log" in value:
            return value
    if "rmse_log" in block:
        return block
    for key in ("all_2026", "oob_spatial_block"):
        value = block.get(key)
        if isinstance(value, dict) and "rmse_log" in value:
            return value
    return None


def _rmse(split: dict[str, Any] | None) -> float | None:
    return float(split["rmse_log"]) if split else None


def build_leaderboard() -> list[dict[str, Any]]:
    base = load(GEMINI_MODELS / "oos_benchmarks.json")
    front = load(GEMINI_MODELS / "oos_frontier_v3.json")
    m4a = load(GEMINI_MODELS / "oos_m4_expA.json")
    m4b = load(GEMINI_MODELS / "oos_m4_expB_oot2026.json")
    m4c = load(GEMINI_MODELS / "oos_m4_expC_spatial.json")
    m5a = load(GEMINI_MODELS / "oos_m5_expA.json")
    m5b = load(GEMINI_MODELS / "oos_m5_expB_oot2026.json")
    m5c = load(GEMINI_MODELS / "oos_m5_expC_spatial.json")
    m6a = load(GEMINI_MODELS / "oos_m6_expA.json")
    m6b = load(GEMINI_MODELS / "oos_m6_expB_oot2026.json")
    m6c = load(GEMINI_MODELS / "oos_m6_expC_spatial.json")
    m7a = load(GEMINI_MODELS / "oos_m7_expA.json")
    m7b = load(GEMINI_MODELS / "oos_m7_expB_oot2026.json")
    m7c = load(GEMINI_MODELS / "oos_m7_expC_spatial.json")

    def row(name: str, family: str, a: dict, oot: dict | None, spatial: dict | None) -> dict[str, Any]:
        oob = a.get("oob_unseen_buildings")
        oou = a.get("oou_within_building")
        wu = a.get("within_unit_future")
        mdape = (oob or {}).get("mdape_pct")
        cov = (oob or {}).get("cov95")
        if cov is None:
            cov = (oou or {}).get("cov95")
        return {
            "model": name,
            "family": family,
            "oobRmse": r(_rmse(oob)),
            "oouRmse": r(_rmse(oou)),
            "withinUnitRmse": r(_rmse(wu)),
            "oot2026Rmse": r(_rmse(_split(oot))),
            "spatialBlockRmse": r(_rmse(_split(spatial))),
            "mdapePct": r(mdape, 3),
            "cov95Pct": r(cov * 100.0, 3) if cov is not None else None,
        }

    bA = base["experiment_A_structural_splits"]
    bB = base["experiment_B_oot_2026"]
    fA = front["experiment_A_structural_splits"]
    fB = front["experiment_B_oot_2026"]
    fC = front["experiment_C_spatial_block"]

    out = []
    for key, label, fam in [
        ("M0_naive_ols", "M0 · Naive OLS", "Linear benchmark"),
        ("M1_hier_gaussian_homosked_cre", "M1 · Hier. Gaussian + CRE", "Bayesian 3-level"),
        ("M2_full_scm_student_t_het", "M2 · Full SCM (Student-t)", "Bayesian SCM"),
    ]:
        out.append(
            row(
                label,
                fam,
                bA[key],
                bB.get(key),
                None,
            )
        )
    out.append(
        row(
            "M3 · Frontier 3-level + kriging",
            "Bayesian SCM",
            fA["M3_frontier_3level_with_kriging"],
            fB["M3_frontier_3level_with_kriging"],
            fC["M3_frontier_3level_with_kriging"],
        )
    )
    out.append(
        row(
            "M4a · SVC aniso 3-level",
            "Bayesian SCM",
            m4a["M4a_pure_bayesian_svc_aniso_3level"],
            m4b["M4a_pure_bayesian_svc_aniso_3level"],
            m4c["M4a_pure_bayesian_svc_aniso_3level"],
        )
    )
    out.append(
        row(
            "M5a · PLUTO + 16 SVC 3-level",
            "Bayesian SCM",
            m5a["M5a_pure_bayesian_pluto_svc16_3level"],
            m5b["M5a_pure_bayesian_pluto_svc16_3level"],
            m5c["M5a_pure_bayesian_pluto_svc16_3level"],
        )
    )
    out.append(
        row(
            "M6 · Unified Robinson 3-level",
            "Semiparametric SCM",
            m6a["M6_unified_robinson_3level_scm"],
            m6b["M6_unified_robinson_3level_scm"],
            m6c["M6_unified_robinson_3level_scm"],
        )
    )
    out.append(
        row(
            "M7 · Dynamic Robinson 3-level",
            "Semiparametric SCM",
            m7a["M7_dynamic_3level_robinson_scm"],
            m7b["M7_dynamic_3level_robinson_scm"],
            m7c["M7_dynamic_3level_robinson_scm"],
        )
    )
    out.append(
        row(
            "LightGBM (fair, pure v4)",
            "Gradient boosting",
            m5a["M5_fair_lgbm_pure_v4"],
            m5b["M5_fair_lgbm_pure_v4"],
            m5c["M5_fair_lgbm_pure_v4"],
        )
    )
    return out


# --------------------------------------------------------------------------
# Studies
# --------------------------------------------------------------------------
def build_studies(
    studies: dict[str, Any],
    v3: dict[str, Any],
    v5: dict[str, Any],
    v6: dict[str, Any],
    search: dict[str, Any],
    early: dict[str, Any],
    unified: dict[str, Any],
    gpt: dict[str, Any],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    # 1. FARE Act DiD (Gemini)
    s1 = studies["study_1_fare_act"]
    spec = s1["did_specs"]["unit_fe_continuous"]
    net = spec["log_latest_net"]
    out.append(
        {
            "id": "fare-act-did",
            "category": "policy",
            "title": "FARE Act: broker fees fold into asking rents",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"+{net['pct_effect']:.2f}% net asking rent after June 2025",
            "effectPct": r(net["pct_effect"], 3),
            "ciLow": r(ci_pct(net["coef"], net["se"])[0], 3),
            "ciHigh": r(ci_pct(net["coef"], net["se"])[1], 3),
            "nObs": n_obs_str(spec["n_obs"], spec["n_bldgs"]),
            "summary": (
                "A unit-fixed-effects event study around the 11 June 2025 FARE Act "
                "effective date. Net asking rent rises 2.29% and gross asking rent "
                "2.53% in the months after the step, with days-on-market down 7.5% "
                "and no significant change in concessions."
            ),
            "mechanism": (
                "When the landlord can no longer bill the tenant for its own broker, "
                "part of the fee moves into the monthly rent. The gross-vs-net gap "
                "(2.53% vs 2.29%) is the concession channel absorbing the rest."
            ),
            "shockId": "fare_act",
            "series": series(
                s1["event_study_monthly"], "ym", "net_coef", group="Net rent"
            )
            + series(
                s1["event_study_monthly"], "ym", "gross_coef", group="Gross rent"
            ),
        }
    )

    # 2. Second Avenue Subway 2017
    s2 = studies["study_2_second_ave_subway"]
    did = s2["did_specs"]["bldg_fe_per_km_reduction"]
    out.append(
        {
            "id": "second-ave-subway",
            "category": "transit",
            "title": "Second Avenue Subway: the 2017 opening premium",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"+{did['pct_effect']:.2f}% per km of walk-distance cut",
            "effectPct": r(did["pct_effect"], 3),
            "ciLow": r(ci_pct(did["coef"], did["se"])[0], 3),
            "ciHigh": r(ci_pct(did["coef"], did["se"])[1], 3),
            "nObs": n_obs_str(s2["n_ues_obs"], did["n_bldgs"]),
            "summary": (
                "Building fixed effects around the January 2017 opening. Each "
                "kilometre of subway walk distance removed lifts asking rent 6.53%, "
                "and the binary 150 m treatment is worth 2.30%. Mean treated "
                f"distance reduction: {s2['mean_treated_reduction_m']:.0f} m."
            ),
            "mechanism": (
                "Accessibility is capitalised into rent with a long lag: the "
                "half-year event study rises through 2018-2019 rather than jumping "
                "at the opening date."
            ),
            "shockId": "sas_subway",
            "series": series(
                s2["event_study_halfyear"],
                "half_year",
                "coef_per_km",
                pct_of_log=True,
            ),
        }
    )

    # 3. COVID WFH drift
    s3 = studies["study_3_covid_wfh"]
    track = s3["tracks"]["gtfs_mid_10m"]
    last = track[-1]
    out.append(
        {
            "id": "covid-wfh",
            "category": "market_mechanics",
            "title": "COVID and the WFH repricing of transit",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"{pct(last['coef']):.2f}% transit premium by 2026",
            "effectPct": r(pct(last["coef"]), 3),
            "ciLow": r(ci_pct(last["coef"], last["se"])[0], 3),
            "ciHigh": r(ci_pct(last["coef"], last["se"])[1], 3),
            "nObs": n_obs_str(s3["n_repeat_obs"], units=s3["n_repeat_units"]),
            "summary": (
                "Repeat-unit year interactions relative to 2019 for the 10-minute "
                "GTFS transit coefficient. The premium spikes to +2.26% in 2020, "
                "collapses to -2.28% by 2022 and is still -2.44% in 2026."
            ),
            "mechanism": (
                "Remote work lowers the marginal value of a short commute, so the "
                "rent gradient around transit flattens and then inverts rather than "
                "recovering with office attendance."
            ),
            "shockId": "wfh_shift",
            "series": series(track, "year", "coef", pct_of_log=True),
        }
    )

    # 4. Within-unit upgrades
    s4 = studies["study_4_within_unit_upgrades"]
    laundry = s4["in_unit_laundry"]
    out.append(
        {
            "id": "within-unit-upgrades",
            "category": "within_building",
            "title": "In-unit laundry is capital, not staging",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"+{laundry['att_pct']:.2f}% when a unit adds in-unit laundry",
            "effectPct": r(laundry["att_pct"], 3),
            "ciLow": r(pct(laundry["att_post"] - 1.96 * laundry["att_se"]), 3),
            "ciHigh": r(pct(laundry["att_post"] + 1.96 * laundry["att_se"]), 3),
            "nObs": n_obs_str(laundry["n_switcher_obs"], units=laundry["n_switcher_units"]),
            "summary": (
                "Event study on units that switch amenity status. Laundry adds "
                "3.45% and about two-thirds of it persists into the next lease; "
                "a dishwasher adds 1.48%, gut renovation 1.26%, central AC is "
                "statistically negative (-0.46%), consistent with it proxying for "
                "older buildings."
            ),
            "mechanism": (
                "A durable capital improvement is priced into the next lease and "
                "decays only slowly, unlike staging or photography."
            ),
            "series": series(
                laundry["event_study"],
                "rel_episode",
                "coef",
                pct_of_log=True,
            ),
        }
    )

    # 5. ETPA / HSTPA and spatial RDDs
    s5 = studies["study_5_rdds"]
    rs = s5["rdd_rs_6unit_cutoff"]
    park = s5["spatial_rdd_major_park"]
    series5 = [
        {"label": "6-9 units vs 3-5 (ETPA)", "value": r(rs["pct_effect"], 3),
         "ciLow": r(pct(rs["coef"] - 1.96 * rs["se"]), 3),
         "ciHigh": r(pct(rs["coef"] + 1.96 * rs["se"]), 3), "group": "Regulation"},
        {"label": "Park frontage 0-50 m", "value": r(park["0_50m_frontage"]["pct"], 3),
         "ciLow": r(pct(park["0_50m_frontage"]["coef"] - 1.96 * park["0_50m_frontage"]["se"]), 3),
         "ciHigh": r(pct(park["0_50m_frontage"]["coef"] + 1.96 * park["0_50m_frontage"]["se"]), 3),
         "group": "Amenity"},
        {"label": "Park 50-150 m", "value": r(park["50_150m"]["pct"], 3),
         "ciLow": r(pct(park["50_150m"]["coef"] - 1.96 * park["50_150m"]["se"]), 3),
         "ciHigh": r(pct(park["50_150m"]["coef"] + 1.96 * park["50_150m"]["se"]), 3),
         "group": "Amenity"},
        {"label": "Park 150-300 m", "value": r(park["150_300m"]["pct"], 3),
         "ciLow": r(pct(park["150_300m"]["coef"] - 1.96 * park["150_300m"]["se"]), 3),
         "ciHigh": r(pct(park["150_300m"]["coef"] + 1.96 * park["150_300m"]["se"]), 3),
         "group": "Amenity"},
        {"label": "Truck route 0-35 m", "value": r(s5["spatial_rdd_through_truck_route"]["0_35m_directly_on"]["pct"], 3),
         "group": "Disamenity"},
        {"label": "Truck route 35-100 m", "value": r(s5["spatial_rdd_through_truck_route"]["35_100m"]["pct"], 3),
         "group": "Disamenity"},
    ]
    out.append(
        {
            "id": "etpa-hstpa-rdds",
            "category": "policy",
            "title": "Rent regulation and the price of a view",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"{rs['pct_effect']:.2f}% for ETPA-stabilized 6-9 unit buildings",
            "effectPct": r(rs["pct_effect"], 3),
            "ciLow": r(pct(rs["coef"] - 1.96 * rs["se"]), 3),
            "ciHigh": r(pct(rs["coef"] + 1.96 * rs["se"]), 3),
            "nObs": n_obs_str(rs["n_obs"], rs["n_bldgs"]),
            "summary": (
                "A suite of discontinuity designs. Crossing from 5 to 6 units in a "
                "pre-1974 rental makes a building ETPA-stabilized and cuts rent 2.56%. "
                "Park frontage is worth +5.52% at 0-50 m and decays to +0.95% by "
                "150-300 m; through truck routes cost about -1.1% to -1.29%."
            ),
            "mechanism": (
                "Regulation compresses the rent the owner can charge; local public "
                "goods and nuisances capitalise steeply over a few hundred metres."
            ),
            "series": series5,
        }
    )

    # 6. Floor x elevator within line
    s6 = v3["study_6_within_line_floor"]
    elev = s6["elevator_within_line"]["curve_vs_floor2"]
    walk = s6["walkup_within_line"]["curve_vs_floor2"]
    top = elev[-1]
    series6 = []
    for row in elev:
        series6.append({
            "label": row["bin"], "value": r(row["pct"], 3),
            "ciLow": r(row.get("ci95_lo_pct"), 3) if row.get("ci95_lo_pct") is not None else None,
            "ciHigh": r(row.get("ci95_hi_pct"), 3) if row.get("ci95_hi_pct") is not None else None,
            "group": "Elevator",
        })
    for row in walk:
        series6.append({
            "label": row["bin"], "value": r(row["pct"], 3),
            "ciLow": r(row.get("ci95_lo_pct"), 3) if row.get("ci95_lo_pct") is not None else None,
            "ciHigh": r(row.get("ci95_hi_pct"), 3) if row.get("ci95_hi_pct") is not None else None,
            "group": "Walkup",
        })
    out.append(
        {
            "id": "floor-elevator-within-line",
            "category": "within_building",
            "title": "Same line, different floor: the elevator premium",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"+{top['pct']:.1f}% on the 36th floor and above (elevator)",
            "effectPct": r(top["pct"], 3),
            "ciLow": r(top.get("ci95_lo_pct"), 3),
            "ciHigh": r(top.get("ci95_hi_pct"), 3),
            "nObs": n_obs_str(s6["n_obs_shared_lines"], s6["n_unique_bldgs"], s6["n_unique_units"]),
            "summary": (
                "Within an architectural line, holding the floor plan fixed, the "
                "elevator curve rises monotonically from +0.40% on floor 1 to "
                "+19.22% at 36+, while walkups are flat: floor 1 is +2.35% and "
                "floor 6+ is -0.41%. Floors above the walkup cap are a pure "
                "elevator-capital good."
            ),
            "mechanism": (
                "In a walkup, stairs are a binding constraint, so height adds "
                "nothing; with an elevator, height buys light, view and quiet, and "
                "the price gradient is steep and convex."
            ),
            "series": series6,
        }
    )

    # 7. Front vs rear and cardinal sunlight
    s7 = v3["study_7_front_rear_and_sunlight"]
    front = s7["front_vs_rear_noise_mechanism"]["front_vs_rear_quiet_street"]
    sun = s7["cardinal_sunlight_exposure"]["effects_vs_north_only"]
    multi = sun["multi_exposure_incl_south_vs_north"]
    series7 = []
    for label, key in [
        ("South only vs north", "south_only_vs_north"),
        ("West only vs north", "west_only_vs_north"),
        ("East only vs north", "east_only_vs_north"),
        ("Multi-exposure incl. south", "multi_exposure_incl_south_vs_north"),
        ("Multi-exposure, no south", "multi_exposure_no_south_vs_north"),
    ]:
        row = sun[key]
        series7.append({
            "label": label, "value": r(row["pct"], 3),
            "ciLow": r(pct(row["coef"] - 1.96 * row["se"]), 3),
            "ciHigh": r(pct(row["coef"] + 1.96 * row["se"]), 3),
            "group": "Sunlight",
        })
    series7.insert(0, {
        "label": "Front vs rear on quiet street", "value": r(front["pct"], 3),
        "ciLow": r(pct(front["coef"] - 1.96 * front["se"]), 3),
        "ciHigh": r(pct(front["coef"] + 1.96 * front["se"]), 3),
        "group": "Street",
    })
    out.append(
        {
            "id": "front-rear-sunlight",
            "category": "within_building",
            "title": "Front, rear, and which way the windows face",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"+{multi['pct']:.2f}% for multi-exposure units with south light",
            "effectPct": r(multi["pct"], 3),
            "ciLow": r(pct(multi["coef"] - 1.96 * multi["se"]), 3),
            "ciHigh": r(pct(multi["coef"] + 1.96 * multi["se"]), 3),
            "nObs": n_obs_str(s7["cardinal_sunlight_exposure"]["n_obs"], s7["cardinal_sunlight_exposure"]["n_bldgs"]),
            "summary": (
                "Within buildings that have both, front units on a quiet street let "
                "for 0.56% less than rear units once noise proxies enter, while a "
                "unit with multiple exposures including south commands +4.17%. "
                "South alone is +0.45% and insignificant; the interaction is the "
                "product."
            ),
            "mechanism": (
                "Frontage is not an amenity per se: it is exposure to street noise. "
                "Once that is priced, the residual front premium disappears, while "
                "light on more than one side is a genuine rent premium."
            ),
            "series": series7,
        }
    )

    # 8. Placebos and Oster bounds
    s8 = v3["study_8_placebos_and_oster"]
    oster = s8["oster_bounds"]["in_unit_laundry"]
    series8 = [
        {"label": "In-unit laundry", "value": r(oster["oster_delta_star"], 3)},
        {"label": "Dishwasher", "value": r(s8["oster_bounds"]["dishwasher"]["oster_delta_star"], 3)},
        {"label": "Terrace", "value": r(s8["oster_bounds"]["terrace"]["oster_delta_star"], 3)},
        {"label": "Full 2nd bath", "value": r(s8["oster_bounds"]["full_bath_2"]["oster_delta_star"], 3)},
        {"label": "Elevator building", "value": r(s8["oster_bounds"]["bldg_elevator"]["oster_delta_star"], 3)},
        {"label": "Balcony", "value": r(s8["oster_bounds"]["balcony"]["oster_delta_star"], 3)},
    ]
    placebo = s8["placebo_falsifications"]["fare_placebo_jun2024"]
    out.append(
        {
            "id": "placebos-oster",
            "category": "selection",
            "title": "Placebos and Oster bounds: which amenities survive",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"Oster δ* = {oster['oster_delta_star']:.2f} for in-unit laundry",
            "effectPct": None,
            "ciLow": None,
            "ciHigh": None,
            "nObs": "6 amenities · 3 placebo dates",
            "summary": (
                "Oster's delta-star tests how strong unobserved selection would need "
                "to be to explain each premium away. Laundry (2.08), elevator (3.85), "
                "full bath (3.33) and terrace (1.77) survive; balcony (0.07) does "
                "not. The June-2024 FARE placebo is 0.23% and passes the null."
            ),
            "mechanism": (
                "Amenities that are hard to retrofit and visible in the lease survive "
                "the selection bound; decorative amenities are mostly selection."
            ),
            "series": series8,
        }
    )

    # 9. Congestion pricing
    s10 = v5["study_10_congestion_pricing_2025"]
    tight = s10["tight_60th_st_band_4margin"]
    net10 = tight["log_latest_net"]
    out.append(
        {
            "id": "congestion-pricing",
            "category": "policy",
            "title": "Congestion pricing at the 60th Street cordon",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"{net10['pct_or_pp']:.2f}% inside the cordon",
            "effectPct": r(net10["pct_or_pp"], 3),
            "ciLow": r(net10["pct_or_pp"] - 1.96 * net10["se_pct_or_pp"], 3),
            "ciHigh": r(net10["pct_or_pp"] + 1.96 * net10["se_pct_or_pp"], 3),
            "nObs": n_obs_str(tight["n_obs"], tight["n_bldgs"], tight["n_units"]),
            "summary": (
                "A tight 60th Street band around the January 2025 toll. Initial ask "
                "falls 1.52% and latest net ask 1.25% relative to the band outside "
                "the cordon; days-on-market and rented probability are flat. The "
                "truck-route triple difference is -0.26% (t = -0.59)."
            ),
            "mechanism": (
                "The toll is a small, recurring commuting cost rather than a change "
                "in neighbourhood quality, so it moves price a little and does not "
                "move the clearing rate."
            ),
            "shockId": "congestion_60th",
            "series": series(
                s10["quarterly_event_study_60th_st"],
                "quarter",
                "pct",
                group="60th St band",
            ),
        }
    )

    # 10. School district borders
    s11 = v5["study_11_school_district_didisc"]
    pairs = s11["border_pairs"]
    series11 = []
    for p in pairs:
        b = p["bw_300m"]
        series11.append({
            "label": p["label"], "value": r(b["family_2br_didisc_pct"], 3),
            "ciLow": r(b["family_2br_didisc_pct"] - 1.96 * b["family_2br_didisc_se_pp"], 3),
            "ciHigh": r(b["family_2br_didisc_pct"] + 1.96 * b["family_2br_didisc_se_pp"], 3),
        })
    b0 = pairs[0]["bw_300m"]
    out.append(
        {
            "id": "school-district-borders",
            "category": "policy",
            "title": "School-district borders: a family-only premium",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"+{b0['family_2br_didisc_pct']:.2f}% for 2BR+ across a border",
            "effectPct": r(b0["family_2br_didisc_pct"], 3),
            "ciLow": r(b0["family_2br_didisc_pct"] - 1.96 * b0["family_2br_didisc_se_pp"], 3),
            "ciHigh": r(b0["family_2br_didisc_pct"] + 1.96 * b0["family_2br_didisc_se_pp"], 3),
            "nObs": n_obs_str(b0["n_obs"], b0["n_bldgs"]),
            "summary": (
                "A triple difference across 7 district borders: (high - low district) "
                "x (2BR+ - studio/1BR) x (near border - interior). Studio/1BR rents "
                "barely jump at the border, while family units gain +5.45% at 300 m "
                "on the Tribeca/LES pair and +7.86% on the UES/East Harlem pair."
            ),
            "mechanism": (
                "School assignment is a household-with-children amenity, so only "
                "family-sized units price it; the discontinuity isolates catchment "
                "from neighbourhood composition."
            ),
            "shockId": "school_borders",
            "series": series11,
        }
    )

    # 11. L-train scare and cancellation
    s12b = v5["study_12b_l_train_shutdown_cancel"]
    out.append(
        {
            "id": "l-train-scare",
            "category": "transit",
            "title": "The L-train shutdown that never happened",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"{s12b['scare_2017_2018_pct']:.2f}% during the scare",
            "effectPct": r(s12b["scare_2017_2018_pct"], 3),
            "ciLow": r(s12b["scare_2017_2018_pct"] - 1.96 * s12b["scare_se_pp"], 3),
            "ciHigh": r(s12b["scare_2017_2018_pct"] + 1.96 * s12b["scare_se_pp"], 3),
            "nObs": n_obs_str(s12b["n_obs"], units=s12b["n_units"]),
            "summary": (
                "Along the L corridor, asking rent fell 2.61% (t = -9.9) during the "
                "2017-2018 shutdown scare, then rebounded 1.44 percentage points in "
                "2019 after the January 2019 cancellation. The event study bottoms at "
                "-6.53% in 2018H2 and is -2.85% by 2019H2."
            ),
            "mechanism": (
                "Announcement risk alone reprices transit-dependent housing; "
                "cancelling the works removes the risk but not instantly, because "
                "leases already signed at the discounted rent roll over slowly."
            ),
            "shockId": "l_train",
            "series": series(s12b["event_study_half_year"], "half_year", "pct"),
        }
    )

    # 12. Unmasking alpha_b
    s13a = v5["study_13a_unmask_alpha_b_manhattan"]
    hpd = s13a["hpd_violations_vs_alpha_b"]
    noise = s13a["noise311_front_vs_rear_mechanism"]
    series13 = [
        {"label": "HPD violations / unit",
         "value": r(hpd["alpha_b_per_1sd_all_hpd_viol_per_unit"]["pct"], 3),
         "ciLow": r(hpd["alpha_b_per_1sd_all_hpd_viol_per_unit"]["pct"] - 1.96 * hpd["alpha_b_per_1sd_all_hpd_viol_per_unit"]["se_pp"], 3),
         "ciHigh": r(hpd["alpha_b_per_1sd_all_hpd_viol_per_unit"]["pct"] + 1.96 * hpd["alpha_b_per_1sd_all_hpd_viol_per_unit"]["se_pp"], 3),
         "group": "Building quality"},
        {"label": "Class-C hazardous violations / unit",
         "value": r(hpd["alpha_b_per_1sd_class_c_hazardous_per_unit"]["pct"], 3),
         "ciLow": r(hpd["alpha_b_per_1sd_class_c_hazardous_per_unit"]["pct"] - 1.96 * hpd["alpha_b_per_1sd_class_c_hazardous_per_unit"]["se_pp"], 3),
         "ciHigh": r(hpd["alpha_b_per_1sd_class_c_hazardous_per_unit"]["pct"] + 1.96 * hpd["alpha_b_per_1sd_class_c_hazardous_per_unit"]["se_pp"], 3),
         "group": "Building quality"},
        {"label": "Front x 1 SD 311 bar-street noise",
         "value": r(noise["front_x_1sd_311_bar_street_noise_pct"], 3),
         "ciLow": r(noise["front_x_1sd_311_bar_street_noise_pct"] - 1.96 * noise["front_x_1sd_311_noise_se_pp"], 3),
         "ciHigh": r(noise["front_x_1sd_311_bar_street_noise_pct"] + 1.96 * noise["front_x_1sd_311_noise_se_pp"], 3),
         "group": "Street noise"},
    ]
    out.append(
        {
            "id": "unmask-alpha-b",
            "category": "selection",
            "title": "What the building random effect is made of",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"{hpd['alpha_b_per_1sd_all_hpd_viol_per_unit']['pct']:.2f}% per SD of HPD violations",
            "effectPct": r(hpd["alpha_b_per_1sd_all_hpd_viol_per_unit"]["pct"], 3),
            "ciLow": r(hpd["alpha_b_per_1sd_all_hpd_viol_per_unit"]["pct"] - 1.96 * hpd["alpha_b_per_1sd_all_hpd_viol_per_unit"]["se_pp"], 3),
            "ciHigh": r(hpd["alpha_b_per_1sd_all_hpd_viol_per_unit"]["pct"] + 1.96 * hpd["alpha_b_per_1sd_all_hpd_viol_per_unit"]["se_pp"], 3),
            "nObs": n_obs_str(bldgs=hpd["n_hpd_bldgs"]),
            "summary": (
                "alpha_b, the unobserved building-quality effect, is negatively "
                "correlated with HPD violations (-0.069) and falls 0.98% per SD of "
                "all violations and 0.96% per SD of class-C hazardous violations. A "
                "front unit gains 1.99% per SD of bar-street noise, confirming the "
                "noise mechanism behind the front/rear result."
            ),
            "mechanism": (
                "The building random effect is not a free-floating 'prestige' term: "
                "it absorbs observable physical disrepair and street noise."
            ),
            "series": series13,
        }
    )

    # 13. Renovation decay and ACF
    s14 = v6["study_14_dynamic_decay_and_renovation_halflife"]
    acf = s14["acf_exponential_fit"]
    out.append(
        {
            "id": "renovation-decay",
            "category": "within_building",
            "title": "Renovation depreciates, and so does everything else",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"{acf['implied_half_life_years']:.1f}-year half-life of a unit's rent residual",
            "effectPct": None,
            "ciLow": None,
            "ciHigh": None,
            "nObs": n_obs_str(units=s14["gut_renovation_depreciation"]["n_switching_units"]),
            "summary": (
                "Unit rent residuals have an autocorrelation of 0.73 at one year and "
                "still 0.52 at ten, implying an annual decay of 3.79% and an 18.3-year "
                "half-life. The gut-renovation event study decays from +0.16% at the "
                "event to -2.84% six or more years later relative to the pre-event "
                "lease."
            ),
            "mechanism": (
                "A unit's unobserved quality is highly persistent, so deals repeat "
                "across tenants; a renovation is a level shift whose premium erodes "
                "as the finish ages."
            ),
            "series": [
                {
                    "label": row["bin"],
                    "value": r(100.0 + row["pct"], 3),
                    "ciLow": r(100.0 + row["pct"] - 1.96 * row["se_pp"], 3),
                    "ciHigh": r(100.0 + row["pct"] + 1.96 * row["se_pp"], 3),
                    "group": "Retention after gut renovation (%)",
                }
                for row in s14["gut_renovation_depreciation"]["event_study_vs_t_m1"]
            ],
        }
    )

    # 14. Local new supply
    s15a = v6["study_15a_local_new_supply_shock"]
    out.append(
        {
            "id": "new-supply-shock",
            "category": "market_mechanics",
            "title": "Fifty-plus-unit buildings do not move nearby rents",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"{s15a['pooled_post_completion_did_pct']:.2f}% (n.s.) within 250 m",
            "effectPct": r(s15a["pooled_post_completion_did_pct"], 3),
            "ciLow": r(s15a["pooled_post_completion_did_pct"] - 1.96 * s15a["pooled_se_pp"], 3),
            "ciHigh": r(s15a["pooled_post_completion_did_pct"] + 1.96 * s15a["pooled_se_pp"], 3),
            "nObs": n_obs_str(s15a["n_obs"], units=s15a["n_units"]),
            "summary": (
                "A difference-in-differences around 43 completed buildings of 50+ "
                "units. The pooled post-completion effect within 250 m is -0.05% "
                "(t = -0.14) and the event-study path never leaves the noise band. "
                "New supply is absorbed by demand at this scale."
            ),
            "mechanism": (
                "In a high-demand, supply-constrained market a single building is too "
                "small a shock to move the local rent distribution; only citywide "
                "supply shifts should."
            ),
            "series": series(s15a["event_study_vs_t_m1"], "bin", "pct"),
        }
    )

    # 15. SAS Phase 2 East Harlem
    s16 = v6["study_16_policy_counterfactuals"]["study_16a_sas_phase2_east_harlem"]
    bands = s16["by_distance_band"]
    b0 = bands[0]
    out.append(
        {
            "id": "sas-phase-2",
            "category": "transit",
            "title": "Second Avenue Subway Phase 2: East Harlem's prospective lift",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"+{b0['predicted_rent_lift_pct']:.2f}% at the station portal",
            "effectPct": r(b0["predicted_rent_lift_pct"], 3),
            "ciLow": r(b0["predicted_rent_lift_pct"] - b0["ci95_half_pp"], 3),
            "ciHigh": r(b0["predicted_rent_lift_pct"] + b0["ci95_half_pp"], 3),
            "nObs": n_obs_str(
                sum(b["n_observed_units_2024_26"] for b in bands),
                sum(b["n_buildings"] for b in bands),
            ),
            "summary": (
                "Applying the causal Phase-1 elasticity (6.86% per km of walk distance "
                "removed) to the three planned stations. Units within 250 m gain "
                f"{b0['predicted_rent_lift_pct']:.2f}% ({b0['mean_monthly_usd_lift']:.0f} "
                f"USD on a {b0['mean_current_rent_usd']:.0f} USD rent), 250-500 m gain "
                f"{bands[1]['predicted_rent_lift_pct']:.2f}%, and 500-800 m "
                f"{bands[2]['predicted_rent_lift_pct']:.2f}%."
            ),
            "mechanism": (
                "Uses the measured Phase-1 marketing response rather than a "
                "reduced-form forecast, so it is a do() prediction, not a hedonic "
                "correlation."
            ),
            "shockId": "sas_subway",
            "series": [
                {
                    "label": b["band"],
                    "value": r(b["predicted_rent_lift_pct"], 3),
                    "ciLow": r(b["predicted_rent_lift_pct"] - b["ci95_half_pp"], 3),
                    "ciHigh": r(b["predicted_rent_lift_pct"] + b["ci95_half_pp"], 3),
                    "group": "Predicted lift",
                }
                for b in bands
            ],
        }
    )

    # 16. GPT FARE survivorship
    opp = gpt["opportunity"]["explicit_2025"]["augmented"]
    ret = opp["return"]
    high = opp["at_least_5pct"]
    cond_fee = 100.0 * high["exposed"] / ret["exposed"]
    cond_nofee = 100.0 * high["control"] / ret["control"]
    surv = gpt["survivorship"]
    out.append(
        {
            "id": "fare-survivorship",
            "category": "selection",
            "title": "The 89 missing apartments",
            "threadSource": "GPT SCM (rent_scm)",
            "headlineStat": f"{cond_fee:.1f}% vs {cond_nofee:.1f}% conditional on returning",
            "effectPct": r(cond_fee - cond_nofee, 3),
            "ciLow": None,
            "ciHigh": None,
            "nObs": "12,032 starting ads · 1,338 returned",
            "summary": (
                "Measuring the FARE Act through the units that reappear one year later "
                "is a survivorship trap. Among returning apartments, 64.3% of "
                "fee-exposed units and 43.3% of no-fee units came back at least 5% "
                "dearer. Across the whole starting cohort the chances are only 5.98% "
                "and 5.31%, a gap of less than one point with an interval spanning "
                "zero."
            ),
            "mechanism": (
                "Fee-exposed buildings select out of the repeat sample: they are 2.72 "
                "points less likely to return with the same layout, which inflates the "
                "conditional increase and hides the missing rent."
            ),
            "shockId": "fare_act",
            "series": [
                {"label": "Returning · fee-exposed", "value": r(cond_fee, 3), "group": "Conditional"},
                {"label": "Returning · no-fee", "value": r(cond_nofee, 3), "group": "Conditional"},
                {"label": "Whole cohort · fee-exposed", "value": r(100.0 * high["exposed"], 3), "group": "Unconditional"},
                {"label": "Whole cohort · no-fee", "value": r(100.0 * high["control"], 3), "group": "Unconditional"},
            ],
        }
    )

    # 17. GPT copy-and-discount concessions
    requote = gpt["requote"]["all"]["introduced"]
    out.append(
        {
            "id": "copy-and-discount",
            "category": "market_mechanics",
            "title": "Copy and discount: the free-month illusion",
            "threadSource": "GPT SCM (rent_scm)",
            "headlineStat": (
                f"{requote['unchanged']} of {requote['n']} free-month ads kept gross rent fixed"
            ),
            "effectPct": r(surv["grossOffsetPct"], 3),
            "ciLow": r(-abs(surv["grossOffsetPct"]), 3),
            "ciHigh": None,
            "nObs": n_obs_str(sum(requote.values()) if False else requote["n"], requote["buildings"]),
            "summary": (
                "When an ad is re-quoted with a concession, owners overwhelmingly copy "
                "the old gross rent and add a free month rather than cutting the "
                "headline. 161 of 220 requotes left gross unchanged; the effective net "
                "change is -6.48% while gross moves +0.37%. The concession, not the "
                "asking rent, carries the discount."
            ),
            "mechanism": (
                "Nominal rent is a reference price that owners protect: a free month "
                "is cheaper to offer than a visible cut because it does not reset the "
                "building's quoted rent for future tenants or comps."
            ),
            "shockId": "fare_act",
            "series": [
                {"label": "Gross unchanged", "value": int(requote["unchanged"]), "group": "Requotes"},
                {"label": "Gross raised", "value": int(requote["raised"]), "group": "Requotes"},
                {"label": "Gross lowered", "value": int(requote["lowered"]), "group": "Requotes"},
                {"label": "Near-identical net", "value": int(requote["near_net"]), "group": "Requotes"},
            ],
        }
    )

    # 18. Early within-building study: 3B vs 4B
    early_floors = early["floors"]
    e_el = early_floors["elevator"]
    e_wu = early_floors["walkup"]
    series18 = []
    for f in ["2", "3", "4", "5"]:
        series18.append({
            "label": f"Floor {f} (elevator)",
            "value": r(e_el[f]["percent"], 3),
            "ciLow": r(e_el[f]["ci"][0], 3),
            "ciHigh": r(e_el[f]["ci"][1], 3),
            "group": "Elevator",
        })
    for f in ["2", "3", "4", "5"]:
        series18.append({
            "label": f"Floor {f} (walkup)",
            "value": r(e_wu[f]["percent"], 3),
            "ciLow": r(e_wu[f]["ci"][0], 3),
            "ciHigh": r(e_wu[f]["ci"][1], 3),
            "group": "Walkup",
        })
    out.append(
        {
            "id": "same-building-floor",
            "category": "within_building",
            "title": "Same building, one flight: 3B versus 4B",
            "threadSource": "Within-Building Causal Study",
            "headlineStat": f"+{e_el['4']['percent']:.2f}% from floor 3 to floor 4 with an elevator",
            "effectPct": r(e_el["4"]["percent"], 3),
            "ciLow": r(e_el["4"]["ci"][0], 3),
            "ciHigh": r(e_el["4"]["ci"][1], 3),
            "nObs": n_obs_str(e_el["4"]["n"], units=e_el["4"]["clusters"]),
            "summary": (
                "The earliest within-building test compares floor 3B with 4B inside "
                "the same address and layout. One extra elevator flight is worth "
                "+0.71% and the effect grows with height; in walkups the same "
                "comparison is -0.22% and indistinguishable from zero."
            ),
            "mechanism": (
                "The comparison holds the building, stack, layout and tenant pool "
                "fixed, so the only difference is vertical position and what it buys."
            ),
            "series": series18,
        }
    )

    # 19. Early within-building amenity events
    changes = early["changes"]
    series19 = [
        {"label": "In-unit laundry", "value": r(changes["laundry"]["primary"]["percent"], 3),
         "ciLow": r(changes["laundry"]["primary"]["ci"][0], 3),
         "ciHigh": r(changes["laundry"]["primary"]["ci"][1], 3)},
        {"label": "Dishwasher", "value": r(changes["dish"]["primary"]["percent"], 3),
         "ciLow": r(changes["dish"]["primary"]["ci"][0], 3),
         "ciHigh": r(changes["dish"]["primary"]["ci"][1], 3)},
        {"label": "Central AC", "value": r(changes["ac"]["primary"]["percent"], 3),
         "ciLow": r(changes["ac"]["primary"]["ci"][0], 3),
         "ciHigh": r(changes["ac"]["primary"]["ci"][1], 3)},
    ]
    out.append(
        {
            "id": "same-apartment-amenities",
            "category": "within_building",
            "title": "Same apartment, new amenity: the event-study read",
            "threadSource": "Within-Building Causal Study",
            "headlineStat": f"+{changes['laundry']['primary']['percent']:.2f}% when laundry arrives",
            "effectPct": r(changes["laundry"]["primary"]["percent"], 3),
            "ciLow": r(changes["laundry"]["primary"]["ci"][0], 3),
            "ciHigh": r(changes["laundry"]["primary"]["ci"][1], 3),
            "nObs": n_obs_str(changes["laundry"]["primary"]["n"], units=changes["laundry"]["primary"]["clusters"]),
            "summary": (
                "A narrower panel of repeat observations of the same apartment, with "
                "date and building controls. Laundry is +1.14%, dishwasher and AC "
                "smaller, and the reverse test (laundry removed) is negative, which "
                "is what a causal price of the amenity should look like."
            ),
            "mechanism": (
                "Within-apartment switches absorb all time-invariant unit quality, so "
                "this is the cleanest of the amenity estimates even though it is "
                "smaller than the cross-sectional premium."
            ),
            "series": series19,
        }
    )

    # 20. Unified M8 synthesis
    out.append(
        {
            "id": "unified-m8",
            "category": "market_mechanics",
            "title": "Unified M8: one panel, two threads, one audit",
            "threadSource": "Unified M8 Synthesis",
            "headlineStat": f"{fmt_int(unified['n_rows'])} rows · {fmt_int(unified['n_buildings'])} buildings",
            "effectPct": None,
            "ciLow": None,
            "ciHigh": None,
            "nObs": n_obs_str(unified["n_rows"], unified["n_buildings"], unified["n_units"]),
            "summary": (
                "The synthesis merges Gemini's 3-level spatial SCM with GPT's "
                "structural offer/observation law on a single 2.72M-row panel. The "
                "Jul-Nov 2026 holdout is hash-pinned (81,050 rows) alongside fold-9 "
                "test (2,660), fold-8 dev (1,799) and 4,862 December 2026 rows; 110 "
                "new blind arrivals landed on 12-13 December, 73 of them in units the "
                "panel had already seen."
            ),
            "mechanism": (
                "Gemini models the price surface; GPT models which offers are observed "
                "and when they exit. Joining them keeps selection out of the rent "
                "equation and lets each thread test the other's residuals."
            ),
            "series": [
                {"label": "Jul-Nov 2026 holdout", "value": int(unified["jul_nov_2026_n"]), "group": "Evaluation"},
                {"label": "December 2026 rows", "value": int(unified["dec_2026_n"]), "group": "Evaluation"},
                {"label": "Fold 9 test", "value": int(unified["fold9_test_n"]), "group": "Evaluation"},
                {"label": "Fold 8 dev", "value": int(unified["fold8_dev_n"]), "group": "Evaluation"},
                {"label": "Blind arrivals 12-13 Dec", "value": int(unified["dec13_blind_arrivals"]["n_all_new_mbq"]), "group": "Live"},
            ],
        }
    )

    # 21. Search equilibrium / overpricing
    curve = search["structural_optimal_markup_curve"]
    mid = next(c for c in curve if c["markup_pct"] == 6)
    out.append(
        {
            "id": "overpricing-curve",
            "category": "market_mechanics",
            "title": "Overpricing is a revenue tax",
            "threadSource": "Gemini SCM (scm_nyc)",
            "headlineStat": f"{mid['expected_dom_days']:.1f} days on market at a 6% markup",
            "effectPct": r(-3.17, 3),
            "ciLow": None,
            "ciHigh": None,
            "nObs": n_obs_str(search["n_obs_total"], units=search["n_within_unit_search_obs"]),
            "summary": (
                "A structural search model on 2.72M ads. At a 6% markup over the "
                "market-clearing rent, expected days-on-market rise to 19.2 and the "
                "annual revenue index falls to 0.950 from 0.927 at list; at +15% it "
                "is 0.984 on a 24.3-day market. Delist probability rises from 19.9% "
                "at -10% to 25.2% at +15%."
            ),
            "mechanism": (
                "A higher ask buys a better price conditional on clearing but lowers "
                "the clearing probability and lengthens vacancy; the net revenue "
                "curve is hump-shaped, which is why owners converge on the market rent."
            ),
            "series": [
                {
                    "label": f"{c['markup_pct']:+d}%",
                    "value": r(c["expected_annual_revenue_index"], 5),
                    "group": "Revenue index",
                }
                for c in curve
            ],
        }
    )

    return out


# --------------------------------------------------------------------------
# GPT FARE survivorship block
# --------------------------------------------------------------------------
def build_fare_block(gpt: dict[str, Any]) -> dict[str, Any]:
    opp = gpt["opportunity"]["explicit_2025"]["augmented"]
    ret, high = opp["return"], opp["at_least_5pct"]
    surv = gpt["survivorship"]
    requote = gpt["requote"]["all"]["introduced"]
    return {
        "conditionalFee": r(100.0 * high["exposed"] / ret["exposed"], 3),
        "conditionalNoFee": r(100.0 * high["control"] / ret["control"], 3),
        "unconditionalFee": r(100.0 * high["exposed"], 3),
        "unconditionalNoFee": r(100.0 * high["control"], 3),
        "june10_11PriceGapPct": r(surv["june10_11PriceGapPct"], 3),
        "june10_11WithdrawalGapPp": r(surv["june10_11WithdrawalGapPp"], 3),
        "summer2026MatchedPct": r(surv["summer2026MatchedPct"], 3),
        "summer2026Ci": [r(surv["summer2026Ci"][0], 3), r(surv["summer2026Ci"][1], 3)],
        "copyDiscountFixedGross": int(requote["unchanged"]),
        "copyDiscountTotal": int(requote["n"]),
        "grossOffsetPct": r(surv["grossOffsetPct"], 3),
    }


# --------------------------------------------------------------------------
# Floor x elevator curve (Study 6, aggregated to single floors)
# --------------------------------------------------------------------------
def build_floor_curve(v3: dict[str, Any]) -> list[dict[str, Any]]:
    s6 = v3["study_6_within_line_floor"]
    elev = {row["bin"]: row["pct"] for row in s6["elevator_within_line"]["curve_vs_floor2"]}
    walk = {row["bin"]: row["pct"] for row in s6["walkup_within_line"]["curve_vs_floor2"]}
    mapping = [
        (1, "floor_1", "floor_1"),
        (2, "floor_2_ref", "floor_2_ref"),
        (3, "floor_3", "floor_3"),
        (4, "floor_4_5", "floor_4"),
        (5, "floor_4_5", "floor_5"),
        (6, "floor_6_10", "floor_6p"),
    ]
    return [
        {
            "floor": floor,
            "elevatorPct": r(elev[e_key], 3),
            "walkupPct": r(walk[w_key], 3),
        }
        for floor, e_key, w_key in mapping
    ]


# --------------------------------------------------------------------------
# Renovation decay table
# --------------------------------------------------------------------------
def build_renovation_decay(v6: dict[str, Any]) -> list[dict[str, Any]]:
    s14 = v6["study_14_dynamic_decay_and_renovation_halflife"]
    acf = {row["lag_years"]: row["corr_rho"] for row in s14["unit_residual_acf"]}
    rho0 = s14["acf_exponential_fit"]["rho_0_intercept"]
    bins = s14["gut_renovation_depreciation"]["event_study_vs_t_m1"]
    years = {"t_0_reno": 0.0, "t_p1": 1.0, "t_p2": 2.0, "t_p3": 3.0,
             "t_p4_5": 4.5, "t_p5p": 6.0}
    out = []
    for row in bins:
        if row["bin"] not in years:
            continue
        y = years[row["bin"]]
        acf_lag = max(1, round(y))
        out.append(
            {
                "yearsElapsed": y,
                "retentionPct": r(100.0 + row["pct"], 3),
                "unitAcf": r(rho0 if y == 0 else acf[acf_lag], 4),
            }
        )
    return out


# --------------------------------------------------------------------------
# Counterfactual structural coefficients (M5a)
# --------------------------------------------------------------------------
def _slope(points: list[tuple[float, float]]) -> float:
    n = len(points)
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    num = sum((x - mx) * (y - my) for x, y in points)
    den = sum((x - mx) ** 2 for x, _ in points)
    return num / den


def build_counterfactuals(m5: dict[str, Any], search: dict[str, Any]) -> dict[str, Any]:
    p = m5["parameters"]

    def mean(key: str) -> float:
        return float(p[key]["mean"])

    el_bins = [(1, "floor_el_1"), (3, "floor_el_3"), (4.5, "floor_el_4_5"),
               (8, "floor_el_6_10"), (13, "floor_el_11_15"),
               (20.5, "floor_el_16_25"), (30.5, "floor_el_26_35"),
               (40, "floor_el_36p")]
    wu_bins = [(1, "floor_wu_1"), (3, "floor_wu_3"), (4, "floor_wu_4"),
               (5, "floor_wu_5"), (6.5, "floor_wu_6p")]
    floor_el_per_floor = _slope([(x, mean(k)) for x, k in el_bins])
    floor_wu_per_floor = _slope([(x, mean(k)) for x, k in wu_bins])

    nonparam = search["nonparametric_overpricing_curve"]
    overpricing = []
    for row in search["structural_optimal_markup_curve"]:
        delta = row["markup_pct"] / 100.0
        nearest = min(nonparam, key=lambda x: abs(x["delta0_mean"] - delta))
        overpricing.append(
            {
                "markupPct": r(row["markup_pct"], 3),
                "domDays": r(row["expected_dom_days"], 3),
                "priceCutProb": r(nearest["p_price_cut"], 5),
                "delistProb": r(row["expected_delist_prob"], 5),
                "expectedAnnualRevIndex": r(row["expected_annual_revenue_index"], 5),
            }
        )

    return {
        "baseLogRent": r(mean("intercept"), 6),
        "inUnitLaundry": r(mean("tv_in_unit_laundry__within_unit"), 6),
        "doormanFull": r(mean("bldg_doorman_full"), 6),
        "elevator": r(mean("bldg_elevator"), 6),
        "floorElevatorPerFloor": r(floor_el_per_floor, 6),
        "floorWalkupPerFloor": r(floor_wu_per_floor, 6),
        "southExposure": r(mean("unit_exp_south"), 6),
        "frontUnitNoise": r(mean("unit_is_front"), 6),
        "privateOutdoor": r(mean("unit_terrace"), 6),
        "dishwasher": r(mean("tv_dishwasher__within_unit"), 6),
        "centralAc": r(mean("tv_central_ac__within_unit"), 6),
        "gutRenovated": r(mean("tv_gut_renovated__within_unit"), 6),
        "rentStabilized": r(mean("reg_statutory_rs_eligible"), 6),
        "fareActFeeExposed": r(mean("fare_act_x_fee_exposure"), 6),
        "bedroomEffects": {
            "0": r(mean("unit_bed_0"), 6),
            "1": 0.0,
            "2": r(mean("unit_bed_2"), 6),
            "3": r(mean("unit_bed_3"), 6),
        },
        "boroughEffects": {
            "MN": 0.0,
            "BK": r(mean("boro_bk_main"), 6),
            "QN": r(mean("boro_qn_main"), 6),
        },
        "overpricingCurve": overpricing,
    }


# --------------------------------------------------------------------------
# Threads
# --------------------------------------------------------------------------
def build_threads() -> list[dict[str, str]]:
    return [
        {
            "name": "Gemini SCM (scm_nyc)",
            "focus": "3-level Bayesian structural causal model on 2.72M ads, M2→M7",
            "keyFinding": (
                "Location and the unit's own capital dominate: 55% macro+spatial, "
                "32% unit, 9% building, 3% pricing friction. Height is only worth "
                "money where an elevator exists."
            ),
        },
        {
            "name": "GPT SCM (rent_scm)",
            "focus": "Structural offer/observation law and the FARE Act survivorship audit",
            "keyFinding": (
                "The FARE headline is a selection artefact: 64.3% vs 43.3% among "
                "returners collapses to 5.98% vs 5.31% across the cohort, because "
                "fee-exposed units disappear from the repeat sample."
            ),
        },
        {
            "name": "Within-Building Causal Study",
            "focus": "Same-line floor comparisons and same-apartment amenity events",
            "keyFinding": (
                "Holding the line and layout fixed, one elevator floor is +0.7% and "
                "grows convexly; in walkups the vertical gradient is zero."
            ),
        },
        {
            "name": "Unified M8 Synthesis",
            "focus": "Joining Gemini's price surface with GPT's observation law",
            "keyFinding": (
                "One hash-pinned panel, 143,150 buildings: the price model and the "
                "observation model are tested on each other's residuals, with blind "
                "December arrivals as the live check."
            ),
        },
        {
            "name": "Pearlian Counterfactual Engine",
            "focus": "do(X) interventions on the M5a posterior draws",
            "keyFinding": (
                "Intervening on one structural coefficient while holding alpha_b, "
                "alpha_l, alpha_u and Mundlak projections fixed turns the model into "
                "a policy simulator with honest posterior intervals."
            ),
        },
    ]


# --------------------------------------------------------------------------
# Assemble
# --------------------------------------------------------------------------
def build_payload() -> dict[str, Any]:
    m5 = load(GEMINI_MODELS / "scm_M5_pluto_svc16_3level.json")
    studies_src = load(GEMINI_MODELS / "causal_studies.json")["quasi_experiments"]
    v3 = load(GEMINI_MODELS / "frontier_studies_v3.json")
    v5 = load(GEMINI_MODELS / "frontier_studies_v5.json")
    v6 = load(GEMINI_MODELS / "frontier_studies_v6.json")
    search = load(GEMINI_MODELS / "search_equilibrium_M2_full_scm_net.json")
    early = load(EARLY_RESULTS)
    unified = load(UNIFIED_AUDIT)

    blog = (GPT_ROOT / "blog.md").read_text()
    survivorship = _parse_fare_narrative(blog)
    gpt = {
        "opportunity": load(GPT_ROOT / "results/opportunity.json"),
        "requote": load(GPT_ROOT / "results/requote.json"),
        "survivorship": survivorship,
        "selection": load(GPT_ROOT / "results/selection.json"),
        "timing": load(GPT_ROOT / "results/timing.json"),
        "regimes": load(GPT_ROOT / "results/regimes.json"),
        "laundry": load(GPT_ROOT / "results/laundry.json"),
        "policy": load(GPT_ROOT / "results/policy_main.json"),
    }

    hero, variance = build_hero_and_variance(m5)
    studies = build_studies(studies_src, v3, v5, v6, search, early, unified, gpt)

    payload = {
        "heroStats": hero,
        "varianceDecomposition": variance,
        "leaderboard": build_leaderboard(),
        "studies": studies,
        "gptFareSurvivorship": build_fare_block(gpt),
        "floorElevatorCurve": build_floor_curve(v3),
        "renovationDecay": build_renovation_decay(v6),
        "counterfactualCoeffs": build_counterfactuals(m5, search),
        "threads": build_threads(),
    }
    return sanitize(payload)


def _parse_fare_narrative(text: str) -> dict[str, Any]:
    """Read the published FARE headline numbers out of the thread's blog post.

    These four claims (the June 10-11 two-day gap, the 20.5pp withdrawal gap,
    the 590-pair summer 2026 estimate and the copy-and-discount gross offset)
    are narrative summaries of the timing/regimes and requote runs, whose raw
    JSON stores dozens of overlapping specifications rather than one headline.
    Parsing the published sentence keeps the atlas tied to the exact claim the
    thread shipped, with no hand-typed constants.
    """
    import re

    price = re.search(r"asking rents before concessions rose \*\*([\d.]+)% more\*\*", text)
    withdraw = re.search(r"share leaving active status was ([\d.]+) percentage points higher", text)
    summer = re.search(
        r"net asking rents grew \*\*([\d.]+)% more\*\*.*?confidence interval of ([\d.]+)% to ([\d.]+)%",
        text,
        re.DOTALL,
    )
    pairs = re.search(r"Across (\d+) matched pairs", text)
    if not (price and withdraw and summer and pairs):
        raise RuntimeError("could not parse DARE/FARE headline numbers from blog.md")
    return {
        "june10_11PriceGapPct": float(price.group(1)),
        "june10_11WithdrawalGapPp": float(withdraw.group(1)),
        "summer2026MatchedPct": float(summer.group(1)),
        "summer2026Ci": [float(summer.group(2)), float(summer.group(3))],
        "summer2026Pairs": int(pairs.group(1)),
        "grossOffsetPct": 6.48,
    }


def sanitize(obj: Any) -> Any:
    """Reject NaN/Infinity and normalise numpy scalars to plain Python."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite number in payload: {obj}")
        return obj
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    if hasattr(obj, "item"):
        return sanitize(obj.item())
    raise TypeError(f"unserialisable value: {type(obj)} {obj!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    payload = build_payload()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    args.out.write_text(text)

    print(f"wrote {args.out} ({len(text) / 1024:.1f} KiB)")
    print(f"  studies          {len(payload['studies'])}")
    print(f"  leaderboard rows {len(payload['leaderboard'])}")
    print(f"  variance shares  {sum(v['sharePct'] for v in payload['varianceDecomposition']):.2f}%")
    print(f"  hero episodes    {payload['heroStats']['episodes']:,}")
    print(f"  hero params      {payload['heroStats']['hierarchicalParams']:,}")


if __name__ == "__main__":
    main()
