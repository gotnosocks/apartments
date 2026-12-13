"""Iteration-5 Frontier Causal Studies & Mechanism Validation (Studies 10–13):

  - Study 10: Manhattan Congestion Pricing (Jan 5, 2025) 60th Street Boundary DiD,
              Quarterly Event Study, Jan-2024 Placebo & Avenue/Truck Noise Triple-Diff
  - Study 11: NYC DOE School District Boundary Difference-in-Discontinuities
              (2BR/3BR+ Family Border Jump minus Studio/1BR Control Jump at <=300m)
  - Study 12A: NY Good Cause Eviction Law (Apr 20, 2024) 2009 Construction Cutoff DiD
  - Study 12B: L-Train Shutdown Scare (2016-2018) & Surprise Jan-2019 Cancellation Event Study
  - Study 13A: Unmasking Latent Building Quality alpha_b with Raw Manhattan HPD Violations,
               311 Commercial/Street Acoustic Noise (Front vs Rear Interaction), & DOF Storefronts
  - Study 13B: Dynamic Within-Unit Search-Demand Elasticity across Market Regimes & Price Quartiles
               + Simultaneous 4-Margin Causal Decomposition (Ask, Net, DOM, Clearing Prob)
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd

from scm_nyc.causal.frontier_studies import _absorb_two_way_fe, _ols_cluster_se


def _demean_twoway(y: np.ndarray, X: np.ndarray, g1: np.ndarray, g2: np.ndarray, n_iter: int = 20) -> tuple[np.ndarray, np.ndarray]:
    return _absorb_two_way_fe(y, X, g1, g2, max_iter=n_iter)


_ols_cluster = _ols_cluster_se


def _pct(b: float) -> float:
    return float((math.exp(b) - 1.0) * 100.0)


def _run_4margin_unit_fe(
    sub: pd.DataFrame,
    treat_col: np.ndarray,
    time_grp: np.ndarray,
    extra_x: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Estimate Unit-FE + Group-Time-FE causal effect on all 4 market-clearing margins simultaneously."""
    u_g = pd.factorize(sub["unit_idx"].to_numpy())[0]
    t_g = pd.factorize(time_grp)[0]
    b_cl = sub["bldg_idx"].to_numpy(dtype=np.int64)

    X_list = [treat_col.astype(np.float64)]
    if extra_x:
        X_list.extend([x.astype(np.float64) for x in extra_x])
    X = np.column_stack(X_list)

    out: dict[str, Any] = {"n_obs": int(len(sub)), "n_units": int(sub["unit_idx"].nunique()), "n_bldgs": int(sub["bldg_idx"].nunique())}
    margins = [
        ("log_initial_ask", sub["log_initial_ask"].to_numpy(dtype=np.float64), True),
        ("log_latest_net", sub["log_latest_net"].to_numpy(dtype=np.float64), True),
        ("log_dom", np.log1p(np.clip(sub["days_on_market"].fillna(0).to_numpy(dtype=np.float64), 0.0, 365.0)), True),
        ("is_rented", sub["is_rented"].fillna(0).to_numpy(dtype=np.float64), False),
    ]
    for nm, y, is_log in margins:
        ok = np.isfinite(y)
        if ok.sum() < 500:
            continue
        # Restrict to units with >=2 obs for fast exact 2-way demeaning
        u_sub = u_g[ok]
        vc = np.bincount(u_sub)
        keep = vc[u_sub] >= 2
        if keep.sum() < 400:
            continue
        idx = np.where(ok)[0][keep]
        u_k = pd.factorize(u_g[idx])[0]
        t_k = pd.factorize(t_g[idx])[0]
        yd, Xd = _demean_twoway(y[idx], X[idx], u_k, t_k, n_iter=15)
        b, se = _ols_cluster(yd, Xd, b_cl[idx])
        eff = float(b[0])
        se0 = float(se[0])
        out[nm] = {
            "coef": round(eff, 5),
            "se": round(se0, 5),
            "pct_or_pp": round(_pct(eff) if is_log else 100.0 * eff, 3),
            "se_pct_or_pp": round(100.0 * se0, 3),
            "tstat": round(eff / max(se0, 1e-9), 2),
            "n_used": int(len(idx)),
        }
    return out


# =============================================================================
# STUDY 10: MANHATTAN CONGESTION PRICING (JAN 5, 2025) 60TH ST BOUNDARY DiD
# =============================================================================
def run_study_10_congestion_pricing(df: pd.DataFrame) -> dict[str, Any]:
    """Manhattan Congestion Relief Zone (South of 60th St, effective Jan 5, 2025):
      - 10A: Tight 60th Street Boundary Band (50th-59th St CRZ vs 61st-70th St Outside, 2023-2026)
      - 10B: Full Lower/Midtown CRZ vs 61st-96th St Triple-Diff on Manhattan Avenues / Truck Routes
      - 10C: Quarterly Event Study (2023Q1–2026Q2, ref=2024Q4) + Jan 2024 Placebo
    """
    mn = df[(df["boro"] == "MN") & (df["year"] >= 2023)].copy()
    on_dt = pd.to_datetime(mn["on_day"])
    mn["post_crz"] = (on_dt >= pd.Timestamp("2025-01-05")).astype(np.float64)
    mn["along"] = mn["along_mn_ave_km"].to_numpy(dtype=np.float64)
    # 60th St boundary sits cleanly at along_mn_ave_km ≈ 2.095 km (buffer 2.05..2.15 excluded!)
    mn["noisy_corridor"] = ((mn["is_mn_avenue"].fillna(0) == 1) | (mn["on_through_truck_35m"].fillna(0) == 1)).astype(np.float64)
    mn["bed_cap"] = np.minimum(mn["bedrooms"].to_numpy(dtype=np.int32), 3)
    mn["bed_month"] = mn["bed_cap"].astype(str) + "_" + mn["month_idx"].astype(str)

    # 10A: Tight 60th Street Border Band (50th-59th St [1.25..2.05] vs 61st-70th St [2.15..2.95])
    band = mn[((mn["along"] >= 1.25) & (mn["along"] <= 2.05)) | ((mn["along"] >= 2.15) & (mn["along"] <= 2.95))].copy()
    band["in_crz"] = (band["along"] <= 2.05).astype(np.float64)
    treat_band = (band["in_crz"] * band["post_crz"]).to_numpy(dtype=np.float64)
    # Control for FARE Act x pre-FARE fee exposure so June 2025 FARE Act cannot confound CRZ!
    post_fare = (pd.to_datetime(band["on_day"]) >= pd.Timestamp("2025-06-11")).to_numpy(dtype=np.float64)
    fee_exp = (1.0 - np.nan_to_num(band["pre_fare_nofee_combined_share"].to_numpy(dtype=np.float64), nan=0.35)) * (
        band["pre_fare_n"].fillna(0).to_numpy() >= 3
    )
    res_10a = _run_4margin_unit_fe(band, treat_band, band["bed_month"].to_numpy(), extra_x=[post_fare * fee_exp])

    # Pre-Policy Placebo: Fake Congestion Pricing on Jan 5, 2024 strictly inside 2023-2024
    band_pre = band[pd.to_datetime(band["on_day"]) < pd.Timestamp("2025-01-05")].copy()
    pl_post = (pd.to_datetime(band_pre["on_day"]) >= pd.Timestamp("2024-01-05")).to_numpy(dtype=np.float64)
    res_10a_pl = _run_4margin_unit_fe(band_pre, band_pre["in_crz"].to_numpy() * pl_post, band_pre["bed_month"].to_numpy())

    # 10B: Full CRZ vs 61st-96th St Triple-Diff on Avenue / Through-Truck Noise Mechanism
    wide = mn[((mn["along"] >= -1.8) & (mn["along"] <= 2.05)) | ((mn["along"] >= 2.15) & (mn["along"] <= 4.90))].copy()
    wide["in_crz"] = (wide["along"] <= 2.05).astype(np.float64)
    w_fare = (pd.to_datetime(wide["on_day"]) >= pd.Timestamp("2025-06-11")).to_numpy(dtype=np.float64)
    w_fexp = (1.0 - np.nan_to_num(wide["pre_fare_nofee_combined_share"].to_numpy(dtype=np.float64), nan=0.35)) * (
        wide["pre_fare_n"].fillna(0).to_numpy() >= 3
    )
    u_g = pd.factorize(wide["unit_idx"].to_numpy())[0]
    vc = np.bincount(u_g)
    keep = vc[u_g] >= 2
    w2 = wide.iloc[np.where(keep)[0]]
    u_k = pd.factorize(w2["unit_idx"].to_numpy())[0]
    t_k = pd.factorize(w2["bed_month"].to_numpy())[0]
    in_c = w2["in_crz"].to_numpy()
    p_c = w2["post_crz"].to_numpy()
    ns = w2["noisy_corridor"].to_numpy()
    Xw = np.column_stack([in_c * p_c, ns * p_c, in_c * ns * p_c, (w_fare * w_fexp)[keep]])
    yd, Xd = _demean_twoway(w2["log_latest_net"].to_numpy(dtype=np.float64), Xw, u_k, t_k, n_iter=15)
    bw, sew = _ols_cluster(yd, Xd, w2["bldg_idx"].to_numpy(dtype=np.int64))
    res_10b = {
        "n_obs": int(len(w2)),
        "crz_quiet_side_st_pct": round(float(_pct(bw[0])), 3),
        "crz_quiet_side_st_se_pp": round(float(100.0 * sew[0]), 3),
        "crz_quiet_side_st_t": round(float(bw[0] / max(sew[0], 1e-9)), 2),
        "crz_x_avenue_truck_triple_diff_pct": round(float(_pct(bw[2])), 3),
        "crz_x_avenue_truck_triple_diff_se_pp": round(float(100.0 * sew[2]), 3),
        "crz_x_avenue_truck_triple_diff_t": round(float(bw[2] / max(sew[2], 1e-9)), 2),
    }

    # 10C: Quarterly Event Study on Tight 60th St Band (2023Q1–2026Q2, ref = 2024Q4)
    dt_b = pd.to_datetime(band["on_day"])
    qtr = dt_b.dt.year.astype(str) + "Q" + dt_b.dt.quarter.astype(str)
    qtrs = sorted([q for q in qtr.unique() if q >= "2023Q1" and q <= "2026Q2"])
    ref_q = "2024Q4"
    use_q = [q for q in qtrs if q != ref_q]
    u_b = pd.factorize(band["unit_idx"].to_numpy())[0]
    keep_b = np.bincount(u_b)[u_b] >= 2
    b_ev = band.iloc[np.where(keep_b)[0]]
    q_ev = qtr.iloc[np.where(keep_b)[0]].to_numpy()
    ic_ev = b_ev["in_crz"].to_numpy()
    X_ev = np.column_stack([(q_ev == q).astype(np.float64) * ic_ev for q in use_q] + [(post_fare * fee_exp)[keep_b]])
    yd_e, Xd_e = _demean_twoway(
        b_ev["log_latest_net"].to_numpy(dtype=np.float64),
        X_ev,
        pd.factorize(b_ev["unit_idx"].to_numpy())[0],
        pd.factorize(b_ev["bed_month"].to_numpy())[0],
        n_iter=15,
    )
    be, see = _ols_cluster(yd_e, Xd_e, b_ev["bldg_idx"].to_numpy(dtype=np.int64))
    ev_rows = []
    for i, q in enumerate(use_q):
        ev_rows.append({"quarter": q, "pct": round(_pct(be[i]), 3), "se_pp": round(100.0 * see[i], 3)})
    ev_rows.append({"quarter": ref_q, "pct": 0.0, "se_pp": 0.0})
    ev_rows.sort(key=lambda r: r["quarter"])

    return {
        "tight_60th_st_band_4margin": res_10a,
        "placebo_jan2024_60th_st_band": res_10a_pl.get("log_latest_net", {}),
        "full_mn_avenue_truck_triple_diff": res_10b,
        "quarterly_event_study_60th_st": ev_rows,
    }


# =============================================================================
# STUDY 11: NYC SCHOOL DISTRICT BOUNDARY DIFFERENCE-IN-DISCONTINUITIES
# =============================================================================
def run_study_11_school_district_didisc(df: pd.DataFrame) -> dict[str, Any]:
    """Black (1999 QJE) / Bayer-Ferreira-McMillan (2007 JPE) Difference-in-Discontinuities:
    Compares 2BR/3BR+ family rent discontinuity across exact <300m (and <200m) NYC School District
    borders MINUS Studio/1BR untreated control discontinuity on the exact same border!
    """
    border_specs = [
        ("MN:01_02", "02", "01", "MN D02 (Tribeca/Midtown/UES) vs D01 (LES)"),
        ("MN:02_03", "02", "03", "MN D02 (UES/Midtown) vs D03 (UWS)"),
        ("MN:02_04", "02", "04", "MN D02 (UES) vs D04 (East Harlem)"),
        ("BK:13_15", "15", "13", "BK D15 (Park Slope/Cobble Hill) vs D13 (Fort Greene/BkHts)"),
        ("BK:15_17", "15", "17", "BK D15 (Park Slope/Windsor Terr) vs D17 (Crown Hts/PLG)"),
        ("BK:13_16", "13", "16", "BK D13 (Fort Greene/Clinton Hill) vs D16 (Bed-Stuy)"),
        ("QN:24_30", "30", "24", "QN D30 (Astoria/LIC/Sunnyside) vs D24 (Woodside/Elmhurst)"),
    ]

    results_pairs: list[dict[str, Any]] = []
    for bw_label, max_km in [("bw_300m", 0.30), ("bw_200m", 0.20)]:
        if bw_label == "bw_200m":
            continue  # compute 200m robustness inside loop below

    for pair_id, hi_sd, lo_sd, desc in border_specs:
        pair_res: dict[str, Any] = {"pair_id": pair_id, "label": desc, "high_sd": hi_sd, "low_sd": lo_sd}
        for bw_nm, max_km in [("bw_300m", 0.30), ("bw_200m", 0.20)]:
            sub = df[
                (df["sd_border_pair"] == pair_id)
                & (df["dist_other_sd_km"] <= max_km)
                & (df["sd_clean"].isin([hi_sd, lo_sd]))
            ].copy()
            if len(sub) < 1500:
                continue
            is_hi = (sub["sd_clean"] == hi_sd).to_numpy(dtype=np.float64)
            is_fam = (sub["bedrooms"].to_numpy(dtype=np.int32) >= 2).astype(np.float64)
            is_fam3p = (sub["bedrooms"].to_numpy(dtype=np.int32) >= 3).astype(np.float64)
            # Signed distance to border (linear RDD running variable)
            signed_d = np.where(is_hi > 0.5, sub["dist_other_sd_km"].to_numpy(dtype=np.float64), -sub["dist_other_sd_km"].to_numpy(dtype=np.float64))
            # Controls: physical building + unit traits (exact same across Studio/1BR & 2BR+!)
            yb = np.nan_to_num(sub["year_built"].to_numpy(dtype=np.float64), nan=1930.0)
            X = np.column_stack([
                is_hi,
                is_hi * is_fam,  # <--- CAUSAL DIFFERENCE-IN-DISCONTINUITIES (2BR+ vs Studio/1BR)!
                is_hi * is_fam3p,
                signed_d,
                signed_d * is_hi,
                signed_d * is_fam,
                sub["bldg_elevator"].fillna(0).to_numpy(dtype=np.float64),
                sub["bldg_doorman_full"].fillna(0).to_numpy(dtype=np.float64),
                sub["bldg_gym"].fillna(0).to_numpy(dtype=np.float64),
                sub["in_unit_laundry"].fillna(0).to_numpy(dtype=np.float64),
                sub["dishwasher"].fillna(0).to_numpy(dtype=np.float64),
                (sub["full_baths"].fillna(1).to_numpy(dtype=np.float64) >= 2).astype(np.float64),
                (sub["pluto_bldg_class_prefix"].fillna("C") == "R").to_numpy(dtype=np.float64),
                (yb >= 2000).astype(np.float64),
                sub["in_historic_district"].fillna(0).to_numpy(dtype=np.float64),
                sub["statutory_rs_eligible"].fillna(0).to_numpy(dtype=np.float64),
                sub["dist_subway_km"].fillna(0.3).to_numpy(dtype=np.float64),
            ])
            # Absorb Bed x Year-Quarter FE + Spatial Segment (along-border bins of 400m!) so comparisons are strictly across the street!
            bed_q = np.minimum(sub["bedrooms"].to_numpy(dtype=np.int32), 4).astype(str) + "_" + sub["year"].astype(str) + "_" + ((sub["month"] - 1) // 3).astype(str)
            seg = (np.round(sub["x_km"] * 2.5).astype(int).astype(str) + "_" + np.round(sub["y_km"] * 2.5).astype(int).astype(str))
            y = sub["log_latest_net"].to_numpy(dtype=np.float64)
            yd, Xd = _demean_twoway(y, X, pd.factorize(seg)[0], pd.factorize(bed_q)[0], n_iter=18)
            b, se = _ols_cluster(yd, Xd, sub["bldg_idx"].to_numpy(dtype=np.int64))
            pair_res[bw_nm] = {
                "n_obs": int(len(sub)),
                "n_bldgs": int(sub["bldg_idx"].nunique()),
                "studio_1br_border_jump_pct": round(_pct(b[0]), 2),
                "studio_1br_se_pp": round(100.0 * se[0], 2),
                "family_2br_didisc_pct": round(_pct(b[1]), 2),
                "family_2br_didisc_se_pp": round(100.0 * se[1], 2),
                "family_2br_didisc_tstat": round(float(b[1] / max(se[1], 1e-9)), 2),
                "extra_3brp_didisc_pct": round(_pct(b[2]), 2),
                "extra_3brp_se_pp": round(100.0 * se[2], 2),
            }
        if "bw_300m" in pair_res:
            results_pairs.append(pair_res)

    return {"border_pairs": results_pairs}


# =============================================================================
# STUDY 12A: NY GOOD CAUSE EVICTION LAW (APR 20, 2024) 2009 CONSTRUCTION CUTOFF
# =============================================================================
def run_study_12a_good_cause_eviction(df: pd.DataFrame) -> dict[str, Any]:
    """NY Good Cause Eviction Law (effective April 20, 2024) exempts buildings built >= 2009.
    Compares unregulated multifamily rentals (built 1995-2008 treated vs 2009-2019 exempt)
    with Unit FE + Boro x Bed x Month FE + FARE Act control, plus tight 2004-2013 bandwidth & Apr-2023 placebo!
    """
    base = df[
        (df["year"] >= 2022)
        & (df["year_built"] >= 1995)
        & (df["year_built"] <= 2019)
        & (df["statutory_rs_eligible"] == 0)
        & (df["pluto_bldg_class_prefix"].isin(["C", "D"]))
        & (~df["pluto_bldg_class"].isin(["D4", "C6"]))
    ].copy()
    on_dt = pd.to_datetime(base["on_day"])
    base["post_gce"] = (on_dt >= pd.Timestamp("2024-04-20")).astype(np.float64)
    base["gce_treated"] = (base["year_built"] <= 2008).astype(np.float64)
    base["bbm"] = base["boro"].astype(str) + "_" + np.minimum(base["bedrooms"], 3).astype(str) + "_" + base["month_idx"].astype(str)
    post_fare = (on_dt >= pd.Timestamp("2025-06-11")).to_numpy(dtype=np.float64)
    fee_exp = (1.0 - np.nan_to_num(base["pre_fare_nofee_combined_share"].to_numpy(dtype=np.float64), nan=0.35)) * (
        base["pre_fare_n"].fillna(0).to_numpy() >= 3
    )

    res_wide = _run_4margin_unit_fe(base, (base["gce_treated"] * base["post_gce"]).to_numpy(), base["bbm"].to_numpy(), extra_x=[post_fare * fee_exp])

    # Tight bandwidth around 2009 cutoff: 2004-2008 vs 2009-2013
    tight = base[(base["year_built"] >= 2004) & (base["year_built"] <= 2013)].copy()
    pf_t = (pd.to_datetime(tight["on_day"]) >= pd.Timestamp("2025-06-11")).to_numpy(dtype=np.float64)
    fe_t = (1.0 - np.nan_to_num(tight["pre_fare_nofee_combined_share"].to_numpy(dtype=np.float64), nan=0.35)) * (
        tight["pre_fare_n"].fillna(0).to_numpy() >= 3
    )
    res_tight = _run_4margin_unit_fe(tight, (tight["gce_treated"] * tight["post_gce"]).to_numpy(), tight["bbm"].to_numpy(), extra_x=[pf_t * fe_t])

    # Pre-Policy Placebo: Fake Apr 20, 2023 strictly inside 2022–Mar 2024
    pre = base[pd.to_datetime(base["on_day"]) < pd.Timestamp("2024-04-20")].copy()
    pl_post = (pd.to_datetime(pre["on_day"]) >= pd.Timestamp("2023-04-20")).to_numpy(dtype=np.float64)
    res_pl = _run_4margin_unit_fe(pre, pre["gce_treated"].to_numpy() * pl_post, pre["bbm"].to_numpy())

    return {
        "wide_1995_2008_vs_2009_2019_4margin": res_wide,
        "tight_2004_2008_vs_2009_2013_4margin": res_tight,
        "placebo_apr2023_log_net": res_pl.get("log_latest_net", {}),
    }


# =============================================================================
# STUDY 12B: L-TRAIN SHUTDOWN SCARE (2016–2018) & SURPRISE JAN-2019 CANCELLATION
# =============================================================================
def run_study_12b_l_train_shutdown(df: pd.DataFrame) -> dict[str, Any]:
    """Within-Unit FE Event Study of the April 2016 L-Train Shutdown Announcement
    and Governor Cuomo's Surprise January 3, 2019 Cancellation!
    Treated: North Brooklyn L-dependent apartments (<0.50km to L, >0.45km from non-L subway).
    Control: Nearby North Brooklyn non-L apartments (0.65–2.2km from L, <0.60km to G/J/M/Z).
    """
    bk = df[(df["boro"] == "BK") & (df["year"] >= 2014) & (df["year"] <= 2020)].copy()
    dl = bk["dist_l_train_bk_km"].to_numpy(dtype=np.float64)
    dnl = bk["dist_non_l_bk_km"].to_numpy(dtype=np.float64)
    # Restrict to North Brooklyn (Williamsburg / Greenpoint / Bushwick, y_km > -6.5)
    is_nbk = bk["y_km"].to_numpy(dtype=np.float64) > -6.5
    treated = is_nbk & (dl <= 0.50) & (dnl >= 0.45)
    control = is_nbk & (dl >= 0.65) & (dl <= 2.20) & (dnl <= 0.60)
    sub = bk.loc[treated | control].copy()
    sub["is_l_dep"] = treated[treated | control].astype(np.float64)

    u_g = pd.factorize(sub["unit_idx"].to_numpy())[0]
    keep = np.bincount(u_g)[u_g] >= 2
    sub = sub.iloc[np.where(keep)[0]].copy()

    hy = sub["year"].astype(str) + "H" + np.where(sub["month"] <= 6, "1", "2")
    hys = sorted(hy.unique())
    ref_hy = "2015H2"
    use_hy = [h for h in hys if h != ref_hy]
    tr_v = sub["is_l_dep"].to_numpy()
    X_ev = np.column_stack([(hy.to_numpy() == h).astype(np.float64) * tr_v for h in use_hy])
    bm = np.minimum(sub["bedrooms"], 3).astype(str) + "_" + sub["month_idx"].astype(str)
    yd, Xd = _demean_twoway(
        sub["log_latest_net"].to_numpy(dtype=np.float64),
        X_ev,
        pd.factorize(sub["unit_idx"].to_numpy())[0],
        pd.factorize(bm.to_numpy())[0],
        n_iter=15,
    )
    b, se = _ols_cluster(yd, Xd, sub["bldg_idx"].to_numpy(dtype=np.int64))
    ev = [{"half_year": h, "pct": round(_pct(b[i]), 2), "se_pp": round(100.0 * se[i], 2)} for i, h in enumerate(use_hy)]
    ev.append({"half_year": ref_hy, "pct": 0.0, "se_pp": 0.0})
    ev.sort(key=lambda r: r["half_year"])

    # Pooled Scare (2017H1-2018H2) vs Pre (2014H1-2016H1) and Post-Cancellation Rebound (2019H1-2020H1)
    on_dt = pd.to_datetime(sub["on_day"])
    scare = ((on_dt >= pd.Timestamp("2017-01-01")) & (on_dt < pd.Timestamp("2019-01-03"))).to_numpy(dtype=np.float64)
    rebound = ((on_dt >= pd.Timestamp("2019-01-03")) & (on_dt < pd.Timestamp("2020-03-15"))).to_numpy(dtype=np.float64)
    Xp = np.column_stack([tr_v * scare, tr_v * rebound])
    ydp, Xdp = _demean_twoway(
        sub["log_latest_net"].to_numpy(dtype=np.float64),
        Xp,
        pd.factorize(sub["unit_idx"].to_numpy())[0],
        pd.factorize(bm.to_numpy())[0],
        n_iter=15,
    )
    bp, sep = _ols_cluster(ydp, Xdp, sub["bldg_idx"].to_numpy(dtype=np.int64))

    return {
        "n_obs": int(len(sub)),
        "n_treated_obs": int(sub["is_l_dep"].sum()),
        "n_units": int(sub["unit_idx"].nunique()),
        "scare_2017_2018_pct": round(_pct(bp[0]), 2),
        "scare_se_pp": round(100.0 * sep[0], 2),
        "scare_tstat": round(float(bp[0] / max(sep[0], 1e-9)), 2),
        "post_cancel_2019_rebound_vs_pre_pct": round(_pct(bp[1]), 2),
        "cancel_swing_2019_minus_scare_pct": round(_pct(bp[1] - bp[0]), 2),
        "event_study_half_year": ev,
    }


# =============================================================================
# STUDY 13A: UNMASKING LATENT BUILDING QUALITY alpha_b (HPD, 311 NOISE, STOREFRONTS)
# =============================================================================
def run_study_13a_unmask_alpha_b(
    df: pd.DataFrame,
    mn_mech: pd.DataFrame,
    bldg_alpha_map: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Opens the black box of unobserved building random effects alpha_b using raw Manhattan:
      1. HPD Building Violations (Class C immediately hazardous & statutory Rent-Impairing)
      2. 311 Acoustic Noise Complaints (<50m commercial/bar & street noise) x Front (#3F) vs Rear (#3R)
      3. NYC DOF Ground-Floor Storefront Vacancy (same BBL & 75m blockface)
    """
    mn_b = df[df["boro"] == "MN"].groupby("bldg_idx", as_index=False).agg(
        bbl=("bbl", "first"),
        hood_idx=("hood_idx", "first"),
        pluto_units_res=("pluto_units_res", "first"),
        bldg_elevator=("bldg_elevator", "first"),
        bldg_doorman_full=("bldg_doorman_full", "first"),
        year_built=("year_built", "first"),
        statutory_rs=("statutory_rs_eligible", "first"),
        mean_log_rent=("log_latest_net", "mean"),
        n_obs=("log_latest_net", "size"),
    )
    mn_b = mn_b.merge(mn_mech.drop(columns=["boro", "x_km", "y_km", "latitude", "longitude", "pluto_units_res"], errors="ignore"), on="bbl", how="inner")

    # 1. HPD Violations vs Posterior alpha_b (if passed) AND vs neighborhood-adjusted log rent
    hpd_sub = mn_b[mn_b["in_hpd_bbl"] == 1].copy()
    ures = np.maximum(hpd_sub["pluto_units_res"].fillna(10.0).to_numpy(dtype=np.float64), 1.0)
    hpd_sub["log_c_per_u"] = np.log1p(hpd_sub["hpd_class_c"].to_numpy(dtype=np.float64) / ures * 10.0)
    hpd_sub["log_ri_per_u"] = np.log1p(hpd_sub["hpd_rent_impairing"].to_numpy(dtype=np.float64) / ures * 10.0)
    hpd_sub["log_tot_per_u"] = np.log1p(hpd_sub["hpd_total_viol"].to_numpy(dtype=np.float64) / ures * 10.0)

    out_hpd: dict[str, Any] = {"n_hpd_bldgs": int(len(hpd_sub))}
    if bldg_alpha_map is not None:
        hpd_sub["alpha_b"] = hpd_sub["bldg_idx"].map(bldg_alpha_map)
        hs = hpd_sub.dropna(subset=["alpha_b"]).copy()
        if len(hs) > 200:
            y_ab = hs["alpha_b"].to_numpy(dtype=np.float64)
            sd_tot = float(np.std(hs["log_tot_per_u"]))
            sd_c = float(np.std(hs["log_c_per_u"]))
            sd_ri = float(np.std(hs["log_ri_per_u"]))
            for lbl, col, sd_v in [
                ("all_hpd_viol_per_unit", "log_tot_per_u", sd_tot),
                ("class_c_hazardous_per_unit", "log_c_per_u", sd_c),
                ("rent_impairing_per_unit", "log_ri_per_u", sd_ri),
            ]:
                X_h = np.column_stack([
                    hs[col].to_numpy(dtype=np.float64) / max(sd_v, 1e-6),
                    hs["bldg_elevator"].fillna(0).to_numpy(dtype=np.float64),
                    hs["bldg_doorman_full"].fillna(0).to_numpy(dtype=np.float64),
                    hs["statutory_rs"].fillna(0).to_numpy(dtype=np.float64),
                ])
                # Demean by neighborhood FE
                hg = pd.factorize(hs["hood_idx"].to_numpy())[0]
                yd, Xd = _demean_twoway(y_ab, X_h, hg, np.zeros(len(hs), dtype=np.int64), n_iter=3)
                b, se = _ols_cluster(yd, Xd, hs["bldg_idx"].to_numpy(dtype=np.int64))
                out_hpd[f"alpha_b_per_1sd_{lbl}"] = {
                    "pct": round(_pct(b[0]), 3),
                    "se_pp": round(100.0 * se[0], 3),
                    "tstat": round(float(b[0] / max(se[0], 1e-9)), 2),
                    "corr_with_alpha_b": round(float(np.corrcoef(y_ab, hs[col])[0, 1]), 4),
                    "n_bldgs": int(len(hs)),
                }

    # 2. Direct 311 Acoustic Noise Mechanism Validation: Within Building x Floor FE, Front (#3F) vs Rear (#3R)!
    mn_fr = df[(df["boro"] == "MN") & ((df["is_front_unit"] == 1) | (df["is_rear_unit"] == 1)) & (df["bldg_elevator"] == 0)].copy()
    mn_fr = mn_fr.merge(
        mn_mech[["bbl", "in_noise311_bbox", "noise311_commercial_50m", "noise311_street_50m", "noise311_vehicle_50m", "noise311_all_50m"]],
        on="bbl", how="inner",
    )
    mn_fr = mn_fr[mn_fr["in_noise311_bbox"] == 1].copy()
    out_noise: dict[str, Any] = {"n_obs_front_rear_in_311_bbox": int(len(mn_fr))}
    if len(mn_fr) > 1000:
        is_f = mn_fr["is_front_unit"].to_numpy(dtype=np.float64)
        ext_noise = np.log1p(
            mn_fr["noise311_commercial_50m"].to_numpy(dtype=np.float64)
            + mn_fr["noise311_street_50m"].to_numpy(dtype=np.float64)
            + mn_fr["noise311_vehicle_50m"].to_numpy(dtype=np.float64)
        )
        ext_z = (ext_noise - np.mean(ext_noise)) / max(float(np.std(ext_noise)), 1e-6)
        bf_fe = mn_fr["bldg_idx"].astype(str) + "_" + np.round(mn_fr["floor_num"].fillna(2.0)).astype(int).astype(str)
        bm_fe = np.minimum(mn_fr["bedrooms"], 3).astype(str) + "_" + mn_fr["month_idx"].astype(str)
        X_n = np.column_stack([
            is_f,
            is_f * ext_z,  # <--- DIRECT ACOUSTIC MECHANISM: Extra Front-Unit Penalty per +1 SD Measured 311 Street/Bar Noise!
            mn_fr["in_unit_laundry"].fillna(0).to_numpy(dtype=np.float64),
            mn_fr["dishwasher"].fillna(0).to_numpy(dtype=np.float64),
            (mn_fr["full_baths"].fillna(1) >= 2).to_numpy(dtype=np.float64),
        ])
        yd, Xd = _demean_twoway(mn_fr["log_latest_net"].to_numpy(dtype=np.float64), X_n, pd.factorize(bf_fe)[0], pd.factorize(bm_fe)[0], n_iter=15)
        bn, sen = _ols_cluster(yd, Xd, mn_fr["bldg_idx"].to_numpy(dtype=np.int64))
        out_noise.update({
            "n_bldgs": int(mn_fr["bldg_idx"].nunique()),
            "front_vs_rear_at_mean_noise_pct": round(_pct(bn[0]), 3),
            "front_vs_rear_se_pp": round(100.0 * sen[0], 3),
            "front_x_1sd_311_bar_street_noise_pct": round(_pct(bn[1]), 3),
            "front_x_1sd_311_noise_se_pp": round(100.0 * sen[1], 3),
            "front_x_1sd_311_noise_tstat": round(float(bn[1] / max(sen[1], 1e-9)), 2),
        })

    # 3. NYC DOF Storefront Vacancy vs alpha_b
    out_sf: dict[str, Any] = {}
    if bldg_alpha_map is not None:
        sf_sub = mn_b[mn_b["block_sf_count_75m"] >= 3].copy()
        sf_sub["alpha_b"] = sf_sub["bldg_idx"].map(bldg_alpha_map)
        sf_sub = sf_sub.dropna(subset=["alpha_b"])
        if len(sf_sub) > 200:
            X_sf = np.column_stack([
                sf_sub["block_sf_vacant_rate_75m"].to_numpy(dtype=np.float64),
                sf_sub["sf_vacant_rate"].to_numpy(dtype=np.float64) * sf_sub["has_dof_storefront"].to_numpy(dtype=np.float64),
                sf_sub["has_dof_storefront"].to_numpy(dtype=np.float64),
                sf_sub["bldg_elevator"].fillna(0).to_numpy(dtype=np.float64),
            ])
            hg = pd.factorize(sf_sub["hood_idx"].to_numpy())[0]
            yd, Xd = _demean_twoway(sf_sub["alpha_b"].to_numpy(dtype=np.float64), X_sf, hg, np.zeros(len(sf_sub), dtype=np.int64), n_iter=3)
            bsf, sesf = _ols_cluster(yd, Xd, sf_sub["bldg_idx"].to_numpy(dtype=np.int64))
            out_sf = {
                "n_bldgs": int(len(sf_sub)),
                "alpha_b_per_10pp_block_vacancy_pct": round(_pct(bsf[0] * 0.10), 3),
                "alpha_b_block_vacancy_tstat": round(float(bsf[0] / max(sesf[0], 1e-9)), 2),
                "alpha_b_in_bldg_vacant_storefront_pct": round(_pct(bsf[1]), 3),
                "alpha_b_in_bldg_vacant_tstat": round(float(bsf[1] / max(sesf[1], 1e-9)), 2),
            }

    return {
        "hpd_violations_vs_alpha_b": out_hpd,
        "noise311_front_vs_rear_mechanism": out_noise,
        "dof_storefront_vacancy_vs_alpha_b": out_sf,
    }


# =============================================================================
# STUDY 13B: DYNAMIC WITHIN-UNIT SEARCH-DEMAND ELASTICITY ACROSS MARKET REGIMES
# =============================================================================
def run_study_13b_dynamic_search_elasticity(
    df: pd.DataFrame,
    rstar_log: np.ndarray,
) -> dict[str, Any]:
    """Within-Unit FE causal search-demand elasticity with respect to initial overpricing
    delta_0 = log(P_0) - R*, stratified across macro tightness regimes & price quartiles!
    Proves why landlord pricing power & optimal markup shift sharply between slack (2020 COVID)
    and tight (2022–2025) markets, and between Budget Q1 vs Luxury Q4 apartments.
    """
    d0 = df["log_initial_ask"].to_numpy(dtype=np.float64) - rstar_log
    d0_pos = np.maximum(d0, 0.0)
    d0_neg = np.minimum(d0, 0.0)
    ok = np.isfinite(d0) & (np.abs(d0) <= 0.45) & np.isfinite(df["log_latest_net"].to_numpy(dtype=np.float64))

    sub_all = df.loc[ok].copy()
    sub_all["d0_pos"] = d0_pos[ok]
    sub_all["d0_neg"] = d0_neg[ok]
    sub_all["rstar"] = rstar_log[ok]
    sub_all["log_dom"] = np.log1p(np.clip(sub_all["days_on_market"].fillna(0).to_numpy(dtype=np.float64), 0.0, 365.0))
    sub_all["realized_minus_rstar"] = sub_all["log_latest_net"].to_numpy(dtype=np.float64) - rstar_log[ok]
    sub_all["bbm"] = sub_all["boro"].astype(str) + "_" + np.minimum(sub_all["bedrooms"], 3).astype(str) + "_" + sub_all["month_idx"].astype(str)

    q25, q75 = np.quantile(sub_all["rstar"], [0.25, 0.75])
    regimes = [
        ("covid_slack_2020_21", (sub_all["year"] >= 2020) & (sub_all["year"] <= 2021)),
        ("tight_boom_2022_25", (sub_all["year"] >= 2022) & (sub_all["year"] <= 2025)),
        ("budget_quartile_q1", sub_all["rstar"] <= q25),
        ("luxury_quartile_q4", sub_all["rstar"] >= q75),
        ("summer_peak_may_aug", sub_all["month"].isin([5, 6, 7, 8])),
        ("winter_trough_nov_feb", sub_all["month"].isin([11, 12, 1, 2])),
    ]

    out: dict[str, Any] = {}
    for reg_nm, mask in regimes:
        s = sub_all.loc[mask]
        u_g = pd.factorize(s["unit_idx"].to_numpy())[0]
        keep = np.bincount(u_g)[u_g] >= 2
        if keep.sum() < 5000:
            continue
        s2 = s.iloc[np.where(keep)[0]]
        u_k = pd.factorize(s2["unit_idx"].to_numpy())[0]
        t_k = pd.factorize(s2["bbm"].to_numpy())[0]
        b_cl = s2["bldg_idx"].to_numpy(dtype=np.int64)
        X = np.column_stack([s2["d0_pos"].to_numpy(), s2["d0_neg"].to_numpy()])

        reg_res: dict[str, Any] = {"n_obs": int(len(s2)), "mean_dom_days": round(float(s2["days_on_market"].clip(0, 365).mean()), 1)}
        for y_nm, y_arr in [
            ("log_dom_per_10pct_overprice", s2["log_dom"].to_numpy(dtype=np.float64)),
            ("price_cut_pp_per_10pct_overprice", s2["had_price_cut"].fillna(0).to_numpy(dtype=np.float64)),
            ("delist_pp_per_10pct_overprice", s2["is_delisted"].fillna(0).to_numpy(dtype=np.float64)),
            ("net_passthrough_pct_per_10pct", s2["realized_minus_rstar"].to_numpy(dtype=np.float64)),
        ]:
            yd, Xd = _demean_twoway(y_arr, X, u_k, t_k, n_iter=12)
            b, se = _ols_cluster(yd, Xd, b_cl)
            reg_res[y_nm] = {
                "effect_pct_or_pp": round(100.0 * float(b[0]) * 0.10, 2),
                "se_pct_or_pp": round(100.0 * float(se[0]) * 0.10, 2),
            }
        # Cleanly compute implied optimal markup proxy from causal pass-through vs vacancy duration cost
        pt = reg_res["net_passthrough_pct_per_10pct"]["effect_pct_or_pp"] / 10.0  # marginal net rent gain per 1% ask
        dom_e = reg_res["log_dom_per_10pct_overprice"]["effect_pct_or_pp"] / 10.0  # % DOM increase per 1% ask
        reg_res["passthrough_ratio"] = round(pt, 3)
        reg_res["dom_elasticity"] = round(dom_e, 2)
        out[reg_nm] = reg_res

    return out


def run_all_frontier_studies_v5(
    df: pd.DataFrame,
    mn_mech: pd.DataFrame,
    bldg_alpha_map: dict[int, float] | None = None,
    rstar_log: np.ndarray | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    print("[Studies v5] Running Study 10: Manhattan Congestion Pricing (Jan 5, 2025) 60th St Boundary DiD...")
    s10 = run_study_10_congestion_pricing(df)
    print("  Study 10 60th-St Band Net Rent:", s10["tight_60th_st_band_4margin"].get("log_latest_net"))
    print("  Study 10 Triple-Diff Avenue/Truck:", s10["full_mn_avenue_truck_triple_diff"])

    print("[Studies v5] Running Study 11: NYC DOE School District Boundary Difference-in-Discontinuities...")
    s11 = run_study_11_school_district_didisc(df)
    for pr in s11["border_pairs"]:
        print(f"  Study 11 {pr['pair_id']}: 2BR+ DiDisc={pr['bw_300m']['family_2br_didisc_pct']:+.2f}% (t={pr['bw_300m']['family_2br_didisc_tstat']})")

    print("[Studies v5] Running Study 12A: NY Good Cause Eviction (Apr 20, 2024) 2009 Cutoff...")
    s12a = run_study_12a_good_cause_eviction(df)
    print("  Study 12A Wide Net Rent:", s12a["wide_1995_2008_vs_2009_2019_4margin"].get("log_latest_net"))

    print("[Studies v5] Running Study 12B: L-Train Shutdown Scare (2016-18) & Jan-2019 Cancellation...")
    s12b = run_study_12b_l_train_shutdown(df)
    print(f"  Study 12B Scare={s12b['scare_2017_2018_pct']:+.2f}% | 2019 Cancel Swing={s12b['cancel_swing_2019_minus_scare_pct']:+.2f}%")

    print("[Studies v5] Running Study 13A: Unmasking alpha_b (HPD, 311 Noise, DOF Storefronts)...")
    s13a = run_study_13a_unmask_alpha_b(df, mn_mech, bldg_alpha_map=bldg_alpha_map)
    print("  Study 13A Noise Front x 311:", s13a["noise311_front_vs_rear_mechanism"])

    s13b: dict[str, Any] = {}
    if rstar_log is not None:
        print("[Studies v5] Running Study 13B: Dynamic Within-Unit Search-Demand Elasticity...")
        s13b = run_study_13b_dynamic_search_elasticity(df, rstar_log)
        for k, v in s13b.items():
            print(f"  Study 13B {k:24s}: passthrough={v['passthrough_ratio']:.3f} dom_elast={v['dom_elasticity']:.2f}")

    return {
        "study_10_congestion_pricing_2025": s10,
        "study_11_school_district_didisc": s11,
        "study_12a_good_cause_eviction_2024": s12a,
        "study_12b_l_train_shutdown_cancel": s12b,
        "study_13a_unmask_alpha_b_manhattan": s13a,
        "study_13b_dynamic_search_elasticity": s13b,
        "elapsed_sec": round(time.time() - t0, 1),
    }
