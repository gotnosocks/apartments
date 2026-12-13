"""Iteration-6 Frontier Causal Studies & Prospective Policy Counterfactuals (Studies 14–16):

  - Study 14: Dynamic Decay of Unit Quality (Repeat-Listing Autocorrelation rho(dt) across 1–10 yrs)
              & Causal Capital Depreciation Half-Life of a Gut Renovation (Event Study t=-2..+6 yrs)
  - Study 15A: Local New-Supply Shock (Asquith-Mast-Reed 2023 REStat Design on Manhattan HousingDB
               50+ unit completions, Within-Unit FE Event Study <250m vs 350-700m)
  - Study 15B: HSTPA 2019 Rent-Stabilization General-Equilibrium Spillover onto Unregulated
               Neighboring Buildings (Diamond-McQuade-Qian 2019 AER Design)
  - Study 16: Structural NYC Policy Counterfactual Simulator:
              (16A) Second Avenue Subway Phase 2 (East Harlem 106th/116th/125th St) Prospective Lift,
              (16B) Walk-Up In-Unit W/D Electrification Mandate via M5a 2D SVC Surface,
              (16C) 2025–2026 Active Market Mispricing & Vacancy-Loss Audit.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from scm_nyc.causal.frontier_studies import _absorb_two_way_fe, _ols_cluster_se
from scm_nyc.config import KM_PER_DEG_LAT, KM_PER_DEG_LON, ORIGIN_LAT, ORIGIN_LON


def _pct(b: float) -> float:
    return float((math.exp(b) - 1.0) * 100.0)


# =============================================================================
# STUDY 14: DYNAMIC DECAY OF UNIT QUALITY & GUT-RENOVATION HALF-LIFE
# =============================================================================
def run_study_14_dynamic_decay_and_renovation_halflife(
    df: pd.DataFrame,
    mu_fixed: np.ndarray,
) -> dict[str, Any]:
    """14A: Empirical within-unit residual autocorrelation rho(dt) across lags 1..10 years.
    14B: Within-Unit FE Event Study of Gut Renovation depreciation across t = -2..+6+ years.
    """
    # 14A: Repeat-listing residual autocorrelation by exact year-gap lag (1..10 yrs)
    res_full = (df["log_latest_net"].to_numpy(dtype=np.float64) - mu_fixed).astype(np.float64)
    sub = pd.DataFrame({
        "unit_idx": df["unit_idx"].to_numpy(dtype=np.int64),
        "day": df["day_since_2014"].to_numpy(dtype=np.float64),
        "res": res_full,
    }).sort_values(["unit_idx", "day"])

    # Compute consecutive AND all-pair (first vs subsequent) lag correlations cleanly
    # Using first listing of each multi-listing unit vs each subsequent listing avoids double-counting
    vc = sub["unit_idx"].value_counts()
    multi_u = set(vc[vc >= 2].index.to_numpy())
    sm = sub[sub["unit_idx"].isin(multi_u)].copy()
    first = sm.groupby("unit_idx", as_index=False).first().rename(columns={"day": "day0", "res": "res0"})
    sm = sm.merge(first, on="unit_idx", how="left")
    sm["dt_yr"] = (sm["day"] - sm["day0"]) / 365.25
    pairs = sm[sm["dt_yr"] >= 0.4].copy()

    # Also compute consecutive-pair correlation for clean AR(1) comparison
    acf_rows = []
    for yr in range(1, 11):
        lo, hi = yr - 0.5, yr + 0.5
        m = (pairs["dt_yr"] >= lo) & (pairs["dt_yr"] < hi)
        if m.sum() < 500:
            continue
        r0 = pairs.loc[m, "res0"].to_numpy(dtype=np.float64)
        rt = pairs.loc[m, "res"].to_numpy(dtype=np.float64)
        corr = float(np.corrcoef(r0, rt)[0, 1])
        # AR(1) slope beta = cov(r0, rt) / var(r0)
        slope = float(np.cov(r0, rt)[0, 1] / max(np.var(r0), 1e-12))
        acf_rows.append({
            "lag_years": yr,
            "n_pairs": int(m.sum()),
            "corr_rho": round(corr, 4),
            "persistence_beta": round(slope, 4),
        })

    # Fit exponential decay rho(dt) = rho_0 * exp(-lambda * dt) for implied half-life
    if len(acf_rows) >= 4:
        ts = np.array([r["lag_years"] for r in acf_rows], dtype=np.float64)
        ys = np.log(np.maximum([r["corr_rho"] for r in acf_rows], 1e-4))
        sl, ic = np.polyfit(ts, ys, 1)
        decay_rate = max(-float(sl), 1e-5)
        half_life_yr = float(math.log(2.0) / decay_rate)
        rho_0 = float(math.exp(ic))
    else:
        decay_rate, half_life_yr, rho_0 = 0.0, 99.0, 0.0

    # 14B: Gut Renovation Depreciation Event Study (units observed both BEFORE and AFTER first gut_renovated==1)
    u_g = df[["unit_idx", "bldg_idx", "day_since_2014", "gut_renovated", "log_latest_net", "boro", "bedrooms", "month_idx"]].copy()
    u_g["gut"] = u_g["gut_renovated"].fillna(0).to_numpy(dtype=np.int8)
    # Find units that have at least one gut==0 and one gut==1 where min(day|gut==0) < min(day|gut==1)
    g1_min = u_g[u_g["gut"] == 1].groupby("unit_idx")["day_since_2014"].min()
    g0_min = u_g[u_g["gut"] == 0].groupby("unit_idx")["day_since_2014"].min()
    both = pd.DataFrame({"t_gut": g1_min, "t_pre": g0_min}).dropna()
    switch_u = both[both["t_pre"] < both["t_gut"] - 90.0]

    ev_sub = u_g[u_g["unit_idx"].isin(switch_u.index)].copy()
    ev_sub["t_gut"] = ev_sub["unit_idx"].map(switch_u["t_gut"])
    ev_sub["rel_yr"] = (ev_sub["day_since_2014"] - ev_sub["t_gut"]) / 365.25
    # Bin relative years: <=-2, -1 (ref), 0 (0..0.99), +1 (1..1.99), +2, +3, +4, +5p (>=4.5)
    bins = [(-99, -1.5, "t_m2p"), (-1.5, -0.01, "t_m1_ref"), (-0.01, 0.5, "t_0_reno"), (0.5, 1.5, "t_p1"), (1.5, 2.5, "t_p2"), (2.5, 3.5, "t_p3"), (3.5, 5.0, "t_p4_5"), (5.0, 99, "t_p5p")]
    # Add control units (never gut-renovated multi-listing units, 150k sample) to pin down exact Boro x Bed x Month FEs!
    never_gut_u = set(u_g.groupby("unit_idx")["gut"].max().loc[lambda s: s == 0].index)
    ctrl_sub = u_g[u_g["unit_idx"].isin(never_gut_u)].copy()
    vc_c = ctrl_sub["unit_idx"].value_counts()
    ctrl_sub = ctrl_sub[ctrl_sub["unit_idx"].isin(vc_c[vc_c >= 2].index)]
    if len(ctrl_sub) > 180000:
        rng = np.random.default_rng(20261212)
        keep_cu = rng.choice(ctrl_sub["unit_idx"].unique(), size=50000, replace=False)
        ctrl_sub = ctrl_sub[ctrl_sub["unit_idx"].isin(keep_cu)].copy()
    ctrl_sub["rel_yr"] = np.nan

    comb = pd.concat([ev_sub, ctrl_sub], ignore_index=True)
    use_bins = [b for b in bins if b[2] != "t_m1_ref"]
    X_ev = np.column_stack([
        ((comb["rel_yr"] >= lo) & (comb["rel_yr"] < hi)).fillna(False).to_numpy(dtype=np.float64)
        for lo, hi, _ in use_bins
    ])
    bbm = comb["boro"].astype(str) + "_" + np.minimum(comb["bedrooms"], 3).astype(str) + "_" + comb["month_idx"].astype(str)
    yd, Xd = _absorb_two_way_fe(
        comb["log_latest_net"].to_numpy(dtype=np.float64),
        X_ev,
        pd.factorize(comb["unit_idx"].to_numpy())[0],
        pd.factorize(bbm.to_numpy())[0],
        max_iter=15,
    )
    b, se = _ols_cluster_se(yd, Xd, comb["bldg_idx"].to_numpy(dtype=np.int64))
    reno_ev = []
    for i, (_, _, nm) in enumerate(use_bins):
        reno_ev.append({"bin": nm, "pct": round(_pct(b[i]), 2), "se_pp": round(float(100.0 * se[i]), 2), "tstat": round(float(b[i] / max(se[i], 1e-9)), 2)})
    reno_ev.insert(1, {"bin": "t_m1_ref", "pct": 0.0, "se_pp": 0.0, "tstat": 0.0})

    return {
        "unit_residual_acf": acf_rows,
        "acf_exponential_fit": {
            "rho_0_intercept": round(rho_0, 4),
            "annual_decay_rate": round(decay_rate, 4),
            "implied_half_life_years": round(half_life_yr, 2),
        },
        "gut_renovation_depreciation": {
            "n_switching_units": int(len(switch_u)),
            "n_switching_obs": int(len(ev_sub)),
            "event_study_vs_t_m1": reno_ev,
        },
    }


# =============================================================================
# STUDY 15A: LOCAL NEW-SUPPLY SHOCK (MANHATTAN HOUSINGDB 50+ UNIT COMPLETIONS)
# =============================================================================
def run_study_15a_local_supply_shock(df: pd.DataFrame, hdb: pd.DataFrame) -> dict[str, Any]:
    """Asquith-Mast-Reed (2023 REStat) Local New-Supply Event Study on Manhattan HousingDB:
    Existing Manhattan buildings (built < 2012) within <=250m of a completed 50+ unit new building
    (2015–2024) vs 350–750m nearby controls, Within-Unit FE + Bed x Month FE!
    """
    comp = hdb[
        (hdb["job_type"] == "New Building")
        & (hdb["job_status"] == "5. Completed Construction")
        & (pd.to_numeric(hdb["classanet"], errors="coerce") >= 50)
        & hdb["datecomplt"].notna()
        & hdb["latitude"].notna()
        & hdb["longitude"].notna()
    ].copy()
    comp["comp_dt"] = pd.to_datetime(comp["datecomplt"])
    comp = comp[(comp["comp_dt"] >= pd.Timestamp("2015-01-01")) & (comp["comp_dt"] <= pd.Timestamp("2024-12-31"))].copy()
    comp["cx"] = (comp["longitude"].to_numpy(dtype=np.float64) - ORIGIN_LON) * KM_PER_DEG_LON
    comp["cy"] = (comp["latitude"].to_numpy(dtype=np.float64) - ORIGIN_LAT) * KM_PER_DEG_LAT
    comp["comp_day"] = (comp["comp_dt"] - pd.Timestamp("2014-01-01")).dt.days.to_numpy(dtype=np.float64)

    mn = df[(df["boro"] == "MN") & (df["year"] >= 2014) & (df["year_built"] < 2012)].copy()
    b_mn = mn[["bldg_idx", "x_km", "y_km"]].drop_duplicates("bldg_idx").reset_index(drop=True)
    tree = cKDTree(comp[["cx", "cy"]].to_numpy(dtype=np.float64))
    dd, nn = tree.query(b_mn[["x_km", "y_km"]].to_numpy(dtype=np.float64), k=1)
    b_mn["dist_comp_km"] = dd
    b_mn["comp_day"] = comp["comp_day"].to_numpy()[nn]
    b_mn["comp_units"] = pd.to_numeric(comp["classanet"], errors="coerce").to_numpy()[nn]

    # Treated: <= 0.25 km; Control: 0.35 – 0.75 km
    b_keep = b_mn[((b_mn["dist_comp_km"] <= 0.25) | ((b_mn["dist_comp_km"] >= 0.35) & (b_mn["dist_comp_km"] <= 0.75)))].copy()
    b_keep["near_supply"] = (b_keep["dist_comp_km"] <= 0.25).astype(np.float64)
    mn = mn.merge(b_keep[["bldg_idx", "near_supply", "comp_day"]], on="bldg_idx", how="inner")
    mn["rel_yr"] = (mn["day_since_2014"].to_numpy(dtype=np.float64) - mn["comp_day"].to_numpy(dtype=np.float64)) / 365.25
    mn = mn[(mn["rel_yr"] >= -3.5) & (mn["rel_yr"] <= 3.5)].copy()

    # Keep repeat units (>=2 obs)
    u_g = pd.factorize(mn["unit_idx"].to_numpy())[0]
    keep = np.bincount(u_g)[u_g] >= 2
    mn = mn.iloc[np.where(keep)[0]].copy()

    # Pooled Post-Completion DiD + Event Study (-3, -2, -1 [ref], 0, +1, +2, +3)
    ns = mn["near_supply"].to_numpy(dtype=np.float64)
    ry = mn["rel_yr"].to_numpy(dtype=np.float64)
    bm = np.minimum(mn["bedrooms"], 3).astype(str) + "_" + mn["month_idx"].astype(str)
    u_k = pd.factorize(mn["unit_idx"].to_numpy())[0]
    t_k = pd.factorize(bm.to_numpy())[0]
    b_cl = mn["bldg_idx"].to_numpy(dtype=np.int64)
    y = mn["log_latest_net"].to_numpy(dtype=np.float64)

    # Pooled DiD
    X_p = np.column_stack([ns * (ry >= 0.0).astype(np.float64), (ry >= 0.0).astype(np.float64)])
    yd, Xd = _absorb_two_way_fe(y, X_p, u_k, t_k, max_iter=15)
    bp, sep = _ols_cluster_se(yd, Xd, b_cl)

    # Event study
    ev_bins = [(-3.5, -2.5, "t_m3"), (-2.5, -1.5, "t_m2"), (-1.5, -0.5, "t_m1_ref"), (-0.5, 0.5, "t_0"), (0.5, 1.5, "t_p1"), (1.5, 2.5, "t_p2"), (2.5, 3.5, "t_p3")]
    use_ev = [b for b in ev_bins if b[2] != "t_m1_ref"]
    X_ev = np.column_stack(
        [ns * ((ry >= lo) & (ry < hi)).astype(np.float64) for lo, hi, _ in use_ev]
        + [((ry >= lo) & (ry < hi)).astype(np.float64) for lo, hi, _ in use_ev]
    )
    yde, Xde = _absorb_two_way_fe(y, X_ev, u_k, t_k, max_iter=15)
    be, see = _ols_cluster_se(yde, Xde, b_cl)
    ev_rows = [{"bin": nm, "pct": round(_pct(be[i]), 2), "se_pp": round(float(100.0 * see[i]), 2)} for i, (_, _, nm) in enumerate(use_ev)]
    ev_rows.insert(2, {"bin": "t_m1_ref", "pct": 0.0, "se_pp": 0.0})

    return {
        "n_completed_big_bldgs": int(len(comp)),
        "n_obs": int(len(mn)),
        "n_units": int(mn["unit_idx"].nunique()),
        "n_treated_obs_250m": int(ns.sum()),
        "pooled_post_completion_did_pct": round(_pct(bp[0]), 2),
        "pooled_se_pp": round(float(100.0 * sep[0]), 2),
        "pooled_tstat": round(float(bp[0] / max(sep[0], 1e-9)), 2),
        "event_study_vs_t_m1": ev_rows,
    }


# =============================================================================
# STUDY 15B: HSTPA 2019 RENT-STABILIZATION SPILLOVER ONTO UNREGULATED NEIGHBORS
# =============================================================================
def run_study_15b_hstpa_rs_spillover(df: pd.DataFrame) -> dict[str, Any]:
    """Diamond-McQuade-Qian (2019 AER) General-Equilibrium Spillover Test:
    Restricts strictly to UNREGULATED buildings (statutory_rs==0 & bldg_rs_text_share==0)
    in 2016–2024 and tests whether unregulated units surrounded by High-RS neighbors (>60% RS
    within 250m) saw higher post-HSTPA (July 2019+) rent growth than Low-RS neighbors (<20%)!
    """
    b_all = df[["bldg_idx", "x_km", "y_km", "statutory_rs_eligible", "bldg_rs_text_share"]].drop_duplicates("bldg_idx").reset_index(drop=True)
    xy = b_all[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    rs = b_all["statutory_rs_eligible"].fillna(0).to_numpy(dtype=np.float64)
    tree = cKDTree(xy)
    nb_lists = tree.query_ball_point(xy, r=0.25)
    loc_rs = np.zeros(len(b_all), dtype=np.float64)
    loc_n = np.zeros(len(b_all), dtype=np.int32)
    for i, idxs in enumerate(nb_lists):
        if len(idxs) > 1:
            s = sum(rs[j] for j in idxs if j != i)
            loc_rs[i] = s / (len(idxs) - 1)
            loc_n[i] = len(idxs) - 1
    b_all["local_rs_250m"] = loc_rs
    b_all["local_n_250m"] = loc_n

    unreg_b = b_all[(b_all["statutory_rs_eligible"] == 0) & (b_all["bldg_rs_text_share"].fillna(0) == 0) & (b_all["local_n_250m"] >= 10)]
    sub = df[(df["year"] >= 2016) & (df["year"] <= 2024)].merge(unreg_b[["bldg_idx", "local_rs_250m"]], on="bldg_idx", how="inner")
    u_g = pd.factorize(sub["unit_idx"].to_numpy())[0]
    keep = np.bincount(u_g)[u_g] >= 2
    sub = sub.iloc[np.where(keep)[0]].copy()

    post_h = (sub["period"] >= pd.Timestamp("2019-07-01")).to_numpy(dtype=np.float64)
    lrs = sub["local_rs_250m"].to_numpy(dtype=np.float64)
    bbm = sub["boro"].astype(str) + "_" + np.minimum(sub["bedrooms"], 3).astype(str) + "_" + sub["month_idx"].astype(str)
    u_k = pd.factorize(sub["unit_idx"].to_numpy())[0]
    t_k = pd.factorize(bbm.to_numpy())[0]
    b_cl = sub["bldg_idx"].to_numpy(dtype=np.int64)
    y = sub["log_latest_net"].to_numpy(dtype=np.float64)

    # Continuous interaction: Post-HSTPA x Local RS Share (per +50pp local RS intensity!)
    X_c = np.column_stack([post_h * lrs])
    yd, Xd = _absorb_two_way_fe(y, X_c, u_k, t_k, max_iter=15)
    bc, sec = _ols_cluster_se(yd, Xd, b_cl)

    # Pre-HSTPA Placebo (2016-2019H1, fake cutoff Jan 2018)
    pre = sub[sub["period"] < pd.Timestamp("2019-07-01")].copy()
    u_p = pd.factorize(pre["unit_idx"].to_numpy())[0]
    kp = np.bincount(u_p)[u_p] >= 2
    pre = pre.iloc[np.where(kp)[0]]
    pl_h = (pre["period"] >= pd.Timestamp("2018-01-01")).to_numpy(dtype=np.float64)
    bbm_p = pre["boro"].astype(str) + "_" + np.minimum(pre["bedrooms"], 3).astype(str) + "_" + pre["month_idx"].astype(str)
    ydp, Xdp = _absorb_two_way_fe(
        pre["log_latest_net"].to_numpy(dtype=np.float64),
        np.column_stack([pl_h * pre["local_rs_250m"].to_numpy(dtype=np.float64)]),
        pd.factorize(pre["unit_idx"].to_numpy())[0],
        pd.factorize(bbm_p.to_numpy())[0],
        max_iter=15,
    )
    bpl, sepl = _ols_cluster_se(ydp, Xdp, pre["bldg_idx"].to_numpy(dtype=np.int64))

    return {
        "n_unregulated_obs": int(len(sub)),
        "n_unregulated_units": int(sub["unit_idx"].nunique()),
        "n_unregulated_bldgs": int(sub["bldg_idx"].nunique()),
        "post_hstpa_per_50pp_local_rs_pct": round(_pct(bc[0] * 0.50), 2),
        "se_50pp_pp": round(float(100.0 * sec[0] * 0.50), 2),
        "tstat": round(float(bc[0] / max(sec[0], 1e-9)), 2),
        "placebo_jan2018_per_50pp_pct": round(_pct(bpl[0] * 0.50), 2),
        "placebo_se_pp": round(float(100.0 * sepl[0] * 0.50), 2),
    }


# =============================================================================
# STUDY 16: STRUCTURAL NYC POLICY COUNTERFACTUAL SIMULATOR
# =============================================================================
def run_study_16_policy_counterfactuals(
    df: pd.DataFrame,
    m5_json: dict[str, Any],
    rstar_log: np.ndarray,
) -> dict[str, Any]:
    """Prospective Level-2 Pearlian NYC Policy Counterfactuals using M5a + Phase-1 Causal Elasticity:
      16A: Second Avenue Subway Phase 2 (East Harlem: 106th, 116th, 125th St / 2nd Ave!)
      16B: Walk-Up In-Unit W/D Electrification Mandate via M5a 2D SVC Surface
      16C: 2025–2026 Active Market Mispricing & Vacancy-Loss Audit
    """
    # 16A: Second Avenue Subway Phase 2 Prospective Counterfactual (East Harlem!)
    sas2_stations = [
        ("106th St & 2nd Ave", 40.7908, -73.9426),
        ("116th St & 2nd Ave", 40.7972, -73.9378),
        ("125th St & Lex/2nd Ave", 40.8041, -73.9375),
    ]
    s2_xy = np.array([[(lon - ORIGIN_LON) * KM_PER_DEG_LON, (lat - ORIGIN_LAT) * KM_PER_DEG_LAT] for _, lat, lon in sas2_stations])

    # Active 2024–2026 East Harlem / Upper Manhattan apartments near Phase 2
    rec = df[df["year"] >= 2024].copy()
    mn_rec = rec[rec["boro"] == "MN"].copy()
    mn_xy = mn_rec[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    d_sas2, _ = cKDTree(s2_xy).query(mn_xy, k=1)
    mn_rec["dist_sas2_km"] = d_sas2
    mn_rec["dist_cut_km"] = np.maximum(0.0, mn_rec["dist_subway_km"].to_numpy(dtype=np.float64) - d_sas2)

    # Study 2 Phase-1 causal elasticity: +6.86% ± 1.56% per km of subway distance reduction (coef=0.06635, se=0.0151)
    beta_sas = 0.06635
    se_sas = 0.01510
    eh = mn_rec[mn_rec["dist_sas2_km"] <= 1.0].copy()
    eh_u = eh.sort_values("day_since_2014").groupby("unit_idx", as_index=False).last()
    eh_u["pred_lift_pct"] = (np.exp(beta_sas * eh_u["dist_cut_km"]) - 1.0) * 100.0
    eh_u["pred_usd_mo"] = eh_u["latest_net"] * (np.exp(beta_sas * eh_u["dist_cut_km"]) - 1.0)

    sas2_bands = []
    for lbl, lo, hi in [("<250m (Station Portal)", 0.0, 0.25), ("250–500m (Core Walkshed)", 0.25, 0.50), ("500–800m (Outer Walkshed)", 0.50, 0.80)]:
        b = eh_u[(eh_u["dist_sas2_km"] >= lo) & (eh_u["dist_sas2_km"] < hi)]
        if len(b) == 0:
            continue
        mean_cut = float(b["dist_cut_km"].mean())
        mean_lift = float(b["pred_lift_pct"].mean())
        mean_usd = float(b["pred_usd_mo"].mean())
        ci_half = float((math.exp(1.96 * se_sas * mean_cut) - 1.0) * 100.0)
        sas2_bands.append({
            "band": lbl,
            "n_observed_units_2024_26": int(len(b)),
            "n_buildings": int(b["bldg_idx"].nunique()),
            "mean_subway_dist_cut_m": round(mean_cut * 1000.0, 0),
            "predicted_rent_lift_pct": round(mean_lift, 2),
            "ci95_half_pp": round(ci_half, 2),
            "mean_monthly_usd_lift": round(mean_usd, 0),
            "mean_current_rent_usd": round(float(b["latest_net"].mean()), 0),
        })

    # 16B: Walk-Up In-Unit W/D Electrification Mandate via M5a 2D SVC Surface
    cells = pd.DataFrame(m5_json["svc_spatial_maps"]["cells"])
    c_tree = cKDTree(np.column_stack([
        (cells["lon"].to_numpy(dtype=np.float64) - ORIGIN_LON) * KM_PER_DEG_LON,
        (cells["lat"].to_numpy(dtype=np.float64) - ORIGIN_LAT) * KM_PER_DEG_LAT,
    ]))
    wu_no_wd = rec[(rec["bldg_elevator"] == 0) & (rec["in_unit_laundry"] == 0)].sort_values("day_since_2014").groupby("unit_idx", as_index=False).last()
    _, c_nn = c_tree.query(wu_no_wd[["x_km", "y_km"]].to_numpy(dtype=np.float64), k=1)
    wu_no_wd["svc_wd_pct"] = cells["svc_laundry_wb_pct"].to_numpy()[c_nn]
    wu_no_wd["svc_wd_usd"] = wu_no_wd["latest_net"] * (wu_no_wd["svc_wd_pct"] / 100.0)
    wd_by_boro = {}
    for bo in ("MN", "BK", "QN"):
        sb = wu_no_wd[wu_no_wd["boro"] == bo]
        wd_by_boro[bo] = {
            "n_walkup_units_no_wd": int(len(sb)),
            "mean_wd_lift_pct": round(float(sb["svc_wd_pct"].mean()), 2),
            "mean_monthly_usd_lift": round(float(sb["svc_wd_usd"].mean()), 0),
        }

    # 16C: 2025–2026 Active Market Mispricing Audit
    m25 = df["year"].to_numpy() >= 2025
    d0_25 = df.loc[m25, "log_initial_ask"].to_numpy(dtype=np.float64) - rstar_log[m25]
    sub25 = df.loc[m25, ["boro", "source_type", "days_on_market", "had_price_cut", "is_delisted"]].copy()
    sub25["d0"] = d0_25
    sub25 = sub25[np.isfinite(sub25["d0"]) & (np.abs(sub25["d0"]) <= 0.50)]
    misp_by_boro = {}
    for bo in ("MN", "BK", "QN"):
        sb = sub25[sub25["boro"] == bo]
        misp_by_boro[bo] = {
            "n_obs_2025_26": int(len(sb)),
            "mean_delta0_pct": round(float(100.0 * sb["d0"].mean()), 2),
            "pct_overpriced_gt5pct": round(float(100.0 * (sb["d0"] > 0.05).mean()), 1),
            "pct_underpriced_ltm5pct": round(float(100.0 * (sb["d0"] < -0.05).mean()), 1),
            "median_dom": round(float(sb["days_on_market"].median()), 1),
            "price_cut_rate_pct": round(float(100.0 * sb["had_price_cut"].mean()), 1),
        }

    return {
        "study_16a_sas_phase2_east_harlem": {
            "stations": [s[0] for s in sas2_stations],
            "phase1_causal_elasticity_per_km_pct": 6.86,
            "by_distance_band": sas2_bands,
        },
        "study_16b_walkup_wd_electrification": wd_by_boro,
        "study_16c_2025_26_mispricing_audit": misp_by_boro,
    }


def run_all_frontier_studies_v6(
    df: pd.DataFrame,
    hdb: pd.DataFrame,
    m5_json: dict[str, Any],
    mu_fixed: np.ndarray,
    rstar_log: np.ndarray,
) -> dict[str, Any]:
    t0 = time.time()
    print("[Studies v6] Running Study 14: Unit Quality Decay ACF & Gut-Renovation Depreciation Half-Life...")
    s14 = run_study_14_dynamic_decay_and_renovation_halflife(df, mu_fixed)
    print("  Study 14 ACF fit:", s14["acf_exponential_fit"])
    print("  Study 14 Gut Reno event study:", [(r["bin"], r["pct"]) for r in s14["gut_renovation_depreciation"]["event_study_vs_t_m1"]])

    print("[Studies v6] Running Study 15A: Local New-Supply Shock (Manhattan HousingDB 50+ Unit Completions)...")
    s15a = run_study_15a_local_supply_shock(df, hdb)
    print("  Study 15A Pooled DiD:", s15a["pooled_post_completion_did_pct"], "% t=", s15a["pooled_tstat"])

    print("[Studies v6] Running Study 15B: HSTPA 2019 Rent-Stabilization Spillover onto Unregulated Neighbors...")
    s15b = run_study_15b_hstpa_rs_spillover(df)
    print("  Study 15B Per +50pp Local RS:", s15b["post_hstpa_per_50pp_local_rs_pct"], "% t=", s15b["tstat"])

    print("[Studies v6] Running Study 16: Structural NYC Policy Counterfactual Simulator...")
    s16 = run_study_16_policy_counterfactuals(df, m5_json, rstar_log)
    print("  Study 16A SAS Phase 2 East Harlem:", s16["study_16a_sas_phase2_east_harlem"]["by_distance_band"])

    return {
        "study_14_dynamic_decay_and_renovation_halflife": s14,
        "study_15a_local_new_supply_shock": s15a,
        "study_15b_hstpa_rs_spillover": s15b,
        "study_16_policy_counterfactuals": s16,
        "elapsed_sec": round(time.time() - t0, 1),
    }
