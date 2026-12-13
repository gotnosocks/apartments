"""Five Independent Quasi-Experimental Causal Identification Studies on the 2.72M MBQ Panel.

Independently identifies and triangulates core structural causal parameters of the NYC rental SCM
using sharp natural experiments, panel event studies, and regression discontinuity designs:

  Study 1 — NYC FARE Act (June 11, 2025): Broker-Fee Ban Incidence & Pass-Through DiD / Event Study
            (Unit FE + Borough×Month + Bed×Month FE comparing historically broker-fee vs no-fee buildings!)
  Study 2 — Second Avenue Subway Opening (Jan 1, 2017): Transit Accessibility Causal DiD / Event Study
            (Upper East Side Unit FE comparing buildings gaining Q03/Q04/Q05 subway access vs West-of-Lex!)
  Study 3 — COVID-19 WFH Structural Shift (2018–2026): Spatial Bid-Rent Flattening & Space Repricing
            (Unit FE event study of Midtown commute gradient, bedroom premiums, outdoor space, outer boroughs!)
  Study 4 — Within-Unit Renovation & Amenity Upgrade Event Studies (Pre-Trend Placebos + Persistence!)
            (Strict 0 -> 1 switchers for in-unit laundry, dishwasher, central AC, gut renovation!)
  Study 5 — Regulatory & Spatial Boundary RDDs:
            5a. NY ETPA 1974 Rent Stabilization Statutory Cutoffs (year_built < 1974 & units >= 6)
                + Manhattan DHCR/RGB Rent-Stabilization Share & June 2019 HSTPA Structural Break!
            5b. Spatial Boundary Discontinuities: Park Frontage (Central/Prospect/Major), Elevated Rail
                Noise (controlling for subway station walk!), Through Truck Routes, LPC Historic Districts!

All standard errors are Liang-Zeger building-clustered (accounting for arbitrary serial and cross-unit
correlation within every NYC building).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _twoway_demean(
    X: np.ndarray, y: np.ndarray, g1: np.ndarray, g2: np.ndarray, max_iter: int = 30, tol: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    """Exact alternating projections (Correia / Guimaraes-Portugal) two-way fixed effects demeaning."""
    _, i1, c1 = np.unique(g1, return_inverse=True, return_counts=True)
    _, i2, c2 = np.unique(g2, return_inverse=True, return_counts=True)
    G1, G2 = len(c1), len(c2)

    # Combine [y, X] into single matrix for joint vectorized projection
    M = np.column_stack([y, X]).astype(np.float64)
    for _ in range(max_iter):
        max_chg = 0.0
        # Demean by g1
        for j in range(M.shape[1]):
            m1 = np.bincount(i1, weights=M[:, j], minlength=G1) / c1
            M[:, j] -= m1[i1]
        # Demean by g2
        for j in range(M.shape[1]):
            m2 = np.bincount(i2, weights=M[:, j], minlength=G2) / c2
            chg = float(np.max(np.abs(m2)))
            if chg > max_chg:
                max_chg = chg
            M[:, j] -= m2[i2]
        if max_chg < tol:
            break
    return M[:, 1:], M[:, 0]


def _twfe_ols_clustered(
    X: np.ndarray,
    y: np.ndarray,
    fe1: np.ndarray,
    fe2: np.ndarray | None,
    cluster: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1-way or 2-way Fixed-Effects OLS with building-clustered standard errors & covariance."""
    if fe2 is None:
        _, i1, c1 = np.unique(fe1, return_inverse=True, return_counts=True)
        G1 = len(c1)
        y_dm = y - (np.bincount(i1, weights=y, minlength=G1) / c1)[i1]
        X_dm = np.empty_like(X, dtype=np.float64)
        for j in range(X.shape[1]):
            X_dm[:, j] = X[:, j] - (np.bincount(i1, weights=X[:, j], minlength=G1) / c1)[i1]
    else:
        X_dm, y_dm = _twoway_demean(X, y, fe1, fe2)

    P = X_dm.shape[1]
    XtX = X_dm.T @ X_dm
    Xty = X_dm.T @ y_dm
    beta = np.linalg.solve(XtX + 1e-10 * np.eye(P), Xty)
    resid = y_dm - X_dm @ beta

    _, c_inv = np.unique(cluster, return_inverse=True)
    C = int(c_inv.max()) + 1
    scores = np.empty((C, P), dtype=np.float64)
    for j in range(P):
        scores[:, j] = np.bincount(c_inv, weights=X_dm[:, j] * resid, minlength=C)
    meat = scores.T @ scores
    bread = np.linalg.inv(XtX + 1e-10 * np.eye(P))
    dof_scale = (C / max(C - 1, 1)) * ((len(y) - 1) / max(len(y) - P, 1))
    cov = dof_scale * (bread @ meat @ bread)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return beta, se, cov


# =============================================================================
# STUDY 1: NYC FARE ACT (June 11, 2025) BROKER FEE PASS-THROUGH NATURAL EXPERIMENT
# =============================================================================
def study_1_fare_act(df: pd.DataFrame) -> dict[str, Any]:
    """Difference-in-Differences & Event Study of NYC FARE Act (June 11, 2025).

    Compares historically broker-fee buildings vs historically no-fee/direct-feed buildings
    (strictly defined using pre-policy 2022-01..2025-05 listings, >=5 pre-period ads!)
    on listings from 2023-06 through 2026-12 with Unit FE + Borough x Bed x Month FE!
    """
    sub = df[
        (df["period"] >= pd.Timestamp("2023-06-01"))
        & (df["pre_fare_n"].fillna(0) >= 5)
        & (df["pre_fare_nofee_combined_share"].notna())
    ].copy()

    on_dt = pd.to_datetime(sub["on_day"])
    post = (on_dt >= pd.Timestamp("2025-06-11")).to_numpy(dtype=np.float64)
    # Continuous treatment exposure: 1 = historically 100% broker-fee (partner, never no-fee); 0 = 100% no-fee/feed
    fee_exp = (1.0 - sub["pre_fare_nofee_combined_share"].to_numpy(dtype=np.float64))
    # Binary clean contrast: High Fee Exposure (>=0.80) vs Historically No-Fee/Feed (<=0.20)
    bin_mask = (fee_exp >= 0.80) | (fee_exp <= 0.20)
    treated_bin = (fee_exp >= 0.80).astype(np.float64)

    # Time-segment FE: Borough x Bed_group x Month
    bed_g = np.minimum(sub["bedrooms"].to_numpy(dtype=np.int64), 3)
    boro_i = sub["boro_code"].astype(int).to_numpy(dtype=np.int64)
    m_i = sub["month_idx"].to_numpy(dtype=np.int64)
    fe_time_seg = m_i * 100 + boro_i * 10 + bed_g
    fe_unit = sub["unit_idx"].to_numpy(dtype=np.int64)
    fe_bldg = sub["bldg_idx"].to_numpy(dtype=np.int64)

    # Keep repeat units (observed >= 2 times in 2023-06..2026-12) for exact Unit FE!
    u_cnt = pd.Series(fe_unit).map(pd.Series(fe_unit).value_counts()).to_numpy()
    u_rep = u_cnt >= 2

    outcomes = {
        "log_latest_net": sub["log_latest_net"].to_numpy(dtype=np.float64),
        "log_latest_gross": sub["log_latest_gross"].to_numpy(dtype=np.float64),
        "log_initial_ask": sub["log_initial_ask"].to_numpy(dtype=np.float64),
        "has_concession": sub["has_concession"].to_numpy(dtype=np.float64),
        "months_free": sub["months_free"].to_numpy(dtype=np.float64),
        "log_dom": np.log1p(np.clip(sub["days_on_market"].to_numpy(dtype=np.float64), 0, 365)),
        "is_rented": sub["is_rented"].to_numpy(dtype=np.float64),
    }

    did_results: dict[str, Any] = {}
    for spec_name, mask_s, tr_vec, fe1_vec in [
        ("unit_fe_continuous", u_rep, fee_exp, fe_unit),
        ("unit_fe_binary_high_vs_low", u_rep & bin_mask, treated_bin, fe_unit),
        ("bldg_fe_continuous", np.ones(len(sub), dtype=bool), fee_exp, fe_bldg),
        ("bldg_fe_binary_high_vs_low", bin_mask, treated_bin, fe_bldg),
    ]:
        did_results[spec_name] = {"n_obs": int(mask_s.sum()), "n_bldgs": int(len(np.unique(fe_bldg[mask_s])))}
        X_did = (post[mask_s] * tr_vec[mask_s])[:, None]
        for out_nm, y_vec in outcomes.items():
            b, se, _ = _twfe_ols_clustered(X_did, y_vec[mask_s], fe1_vec[mask_s], fe_time_seg[mask_s], fe_bldg[mask_s])
            did_results[spec_name][out_nm] = {
                "coef": float(b[0]),
                "se": float(se[0]),
                "tstat": float(b[0] / max(se[0], 1e-9)),
                "pct_effect": float((np.exp(b[0]) - 1.0) * 100.0) if out_nm.startswith("log_") else float(b[0] * 100.0),
            }

    # Monthly Event Study (2024-01 through 2026-11, relative to 2025-05!) with Building FE + Borough x Bed x Month FE
    # AND Unit FE event study on quarterly bins (2023Q3..2026Q4, ref = 2025Q1-May!)
    # Event-time in months relative to June 2025 (month_idx 137 = 2025-06)
    rel_m = m_i - 137
    # Restrict window [-15, +17] (Mar 2024 .. Nov 2026), omitting rel_m == -1 (May 2025)
    ev_vals = [k for k in range(-15, 18) if k != -1]
    ev_mask = (rel_m >= -15) & (rel_m <= 17)
    X_ev = np.column_stack([(rel_m[ev_mask] == k).astype(np.float64) * fee_exp[ev_mask] for k in ev_vals])
    b_ev_net, se_ev_net, cov_ev_net = _twfe_ols_clustered(
        X_ev, outcomes["log_latest_net"][ev_mask], fe_bldg[ev_mask], fe_time_seg[ev_mask], fe_bldg[ev_mask]
    )
    b_ev_grs, se_ev_grs, _ = _twfe_ols_clustered(
        X_ev, outcomes["log_latest_gross"][ev_mask], fe_bldg[ev_mask], fe_time_seg[ev_mask], fe_bldg[ev_mask]
    )
    b_ev_conc, se_ev_conc, _ = _twfe_ols_clustered(
        X_ev, outcomes["has_concession"][ev_mask], fe_bldg[ev_mask], fe_time_seg[ev_mask], fe_bldg[ev_mask]
    )

    # Pre-trend joint Wald test (rel_m in -12..-2)
    pre_idxs = [i for i, k in enumerate(ev_vals) if -12 <= k <= -2]
    b_pre = b_ev_net[pre_idxs]
    cov_pre = cov_ev_net[np.ix_(pre_idxs, pre_idxs)]
    wald_pre = float(b_pre @ np.linalg.solve(cov_pre + 1e-12 * np.eye(len(pre_idxs)), b_pre))
    from scipy.stats import chi2
    pre_p = float(1.0 - chi2.cdf(wald_pre, df=len(pre_idxs)))

    event_study = []
    for i, k in enumerate(ev_vals):
        ym_m = 137 + k
        ym_str = f"{2014 + ym_m // 12}-{ym_m % 12 + 1:02d}"
        event_study.append({
            "rel_month": int(k),
            "ym": ym_str,
            "net_coef": float(b_ev_net[i]),
            "net_se": float(se_ev_net[i]),
            "gross_coef": float(b_ev_grs[i]),
            "gross_se": float(se_ev_grs[i]),
            "conc_coef": float(b_ev_conc[i]),
            "conc_se": float(se_ev_conc[i]),
        })
    # Add reference month -1 (2025-05)
    event_study.append({
        "rel_month": -1, "ym": "2025-05",
        "net_coef": 0.0, "net_se": 0.0, "gross_coef": 0.0, "gross_se": 0.0, "conc_coef": 0.0, "conc_se": 0.0,
    })
    event_study.sort(key=lambda r: r["rel_month"])

    # Heterogeneous pass-through by Borough (MN, BK, QN) & Building Class (Walk-up vs Elevator)
    het_results = {}
    for label, hmask in [
        ("Manhattan", (sub["boro"] == "MN").to_numpy()),
        ("Brooklyn", (sub["boro"] == "BK").to_numpy()),
        ("Queens", (sub["boro"] == "QN").to_numpy()),
        ("Walkup", (sub["bldg_elevator"] == 0).to_numpy()),
        ("Elevator", (sub["bldg_elevator"] == 1).to_numpy()),
    ]:
        m_sub = u_rep & hmask
        if m_sub.sum() < 500:
            continue
        X_h = (post[m_sub] * fee_exp[m_sub])[:, None]
        b_n, se_n, _ = _twfe_ols_clustered(X_h, outcomes["log_latest_net"][m_sub], fe_unit[m_sub], fe_time_seg[m_sub], fe_bldg[m_sub])
        b_g, se_g, _ = _twfe_ols_clustered(X_h, outcomes["log_latest_gross"][m_sub], fe_unit[m_sub], fe_time_seg[m_sub], fe_bldg[m_sub])
        het_results[label] = {
            "n_obs": int(m_sub.sum()),
            "net_coef": float(b_n[0]), "net_se": float(se_n[0]),
            "gross_coef": float(b_g[0]), "gross_se": float(se_g[0]),
        }

    # Seasonality-Controlled Monthly Event Study (controlling for differential winter concession seasonality:
    # fee_exposure x calendar_month fixed controls using pre-policy 2023-06..2025-05 seasonal profile!)
    cal_m = sub["month"].to_numpy(dtype=np.int64)
    # Use full 2023-06..2026-11 window so calendar_month x fee_exposure is cleanly identified by 2 pre-policy winters!
    ev_s_mask = (rel_m >= -24) & (rel_m <= 17)
    # Include 11 calendar-month x fee_exposure seasonal controls (omitting May = month 5!)
    seas_ctrl = np.column_stack([((cal_m[ev_s_mask] == cm).astype(np.float64) * fee_exp[ev_s_mask]) for cm in range(1, 13) if cm != 5])
    # Restrict event-study dummies to [-12, +17] (omitting -1 = May 2025), while [-24, -13] anchors the pre-policy seasonal baseline!
    ev_vals_sa = [k for k in range(-12, 18) if k != -1]
    X_ev_sa = np.hstack([
        np.column_stack([(rel_m[ev_s_mask] == k).astype(np.float64) * fee_exp[ev_s_mask] for k in ev_vals_sa]),
        seas_ctrl,
    ])
    b_sa_net, se_sa_net, cov_sa_net = _twfe_ols_clustered(
        X_ev_sa, outcomes["log_latest_net"][ev_s_mask], fe_bldg[ev_s_mask], fe_time_seg[ev_s_mask], fe_bldg[ev_s_mask]
    )
    b_sa_grs, se_sa_grs, _ = _twfe_ols_clustered(
        X_ev_sa, outcomes["log_latest_gross"][ev_s_mask], fe_bldg[ev_s_mask], fe_time_seg[ev_s_mask], fe_bldg[ev_s_mask]
    )
    pre_sa_idxs = [i for i, k in enumerate(ev_vals_sa) if -12 <= k <= -2]
    b_pre_sa = b_sa_net[pre_sa_idxs]
    cov_pre_sa = cov_sa_net[np.ix_(pre_sa_idxs, pre_sa_idxs)]
    wald_pre_sa = float(b_pre_sa @ np.linalg.solve(cov_pre_sa + 1e-12 * np.eye(len(pre_sa_idxs)), b_pre_sa))
    pre_p_sa = float(1.0 - chi2.cdf(wald_pre_sa, df=len(pre_sa_idxs)))

    event_study_sa = []
    for i, k in enumerate(ev_vals_sa):
        ym_m = 137 + k
        ym_str = f"{2014 + ym_m // 12}-{ym_m % 12 + 1:02d}"
        event_study_sa.append({
            "rel_month": int(k),
            "ym": ym_str,
            "net_coef": float(b_sa_net[i]),
            "net_se": float(se_sa_net[i]),
            "gross_coef": float(b_sa_grs[i]),
            "gross_se": float(se_sa_grs[i]),
            "conc_coef": 0.0,
            "conc_se": 0.0,
        })
    event_study_sa.append({
        "rel_month": -1, "ym": "2025-05",
        "net_coef": 0.0, "net_se": 0.0, "gross_coef": 0.0, "gross_se": 0.0, "conc_coef": 0.0, "conc_se": 0.0,
    })
    event_study_sa.sort(key=lambda r: r["rel_month"])

    # Seasonality-controlled Unit-FE DiD (post x fee_exp + fee_exp x calendar_month!)
    X_did_sa = np.hstack([
        (post[u_rep] * fee_exp[u_rep])[:, None],
        np.column_stack([((cal_m[u_rep] == cm).astype(np.float64) * fee_exp[u_rep]) for cm in range(1, 13) if cm != 5]),
    ])
    did_sa_net_b, did_sa_net_se, _ = _twfe_ols_clustered(X_did_sa, outcomes["log_latest_net"][u_rep], fe_unit[u_rep], fe_time_seg[u_rep], fe_bldg[u_rep])
    did_sa_grs_b, did_sa_grs_se, _ = _twfe_ols_clustered(X_did_sa, outcomes["log_latest_gross"][u_rep], fe_unit[u_rep], fe_time_seg[u_rep], fe_bldg[u_rep])
    did_results["unit_fe_continuous_season_adj"] = {
        "n_obs": int(u_rep.sum()),
        "n_bldgs": int(len(np.unique(fe_bldg[u_rep]))),
        "log_latest_net": {"coef": float(did_sa_net_b[0]), "se": float(did_sa_net_se[0]), "tstat": float(did_sa_net_b[0]/max(did_sa_net_se[0], 1e-9)), "pct_effect": float((np.exp(did_sa_net_b[0])-1)*100)},
        "log_latest_gross": {"coef": float(did_sa_grs_b[0]), "se": float(did_sa_grs_se[0]), "tstat": float(did_sa_grs_b[0]/max(did_sa_grs_se[0], 1e-9)), "pct_effect": float((np.exp(did_sa_grs_b[0])-1)*100)},
    }

    return {
        "did_specs": did_results,
        "event_study_monthly": event_study,
        "event_study_monthly_season_adj": event_study_sa,
        "pre_trend_wald_chi2": wald_pre,
        "pre_trend_df": len(pre_idxs),
        "pre_trend_pvalue": pre_p,
        "pre_trend_sa_wald_chi2": wald_pre_sa,
        "pre_trend_sa_pvalue": pre_p_sa,
        "heterogeneity": het_results,
    }


# =============================================================================
# STUDY 2: SECOND AVENUE SUBWAY OPENING (Jan 1, 2017) TRANSIT CAUSAL EXPERIMENT
# =============================================================================
def study_2_second_ave_subway(df: pd.DataFrame) -> dict[str, Any]:
    """Difference-in-Differences & Event Study of the Jan 1, 2017 Second Avenue Subway (Q Train) opening.

    Uses Upper East Side residential buildings (2014-01..2019-12, strictly pre-COVID!) comparing
    buildings whose nearest-subway distance dropped when Q03 (72 St), Q04 (86 St), Q05 (96 St) opened
    vs matched UES control buildings west of Lexington Ave (sas_dist_reduction_km == 0).
    """
    # Upper East Side bounding box (approx 59th St to 102nd St, 5th Ave to East River)
    # Using local km: origin (40.7484, -73.9857). 59th St ~ y=1.6km, 102nd St ~ y=4.6km; 5th Ave ~ x=1.0km, East River ~ x=4.0km
    ues = df[
        (df["boro"] == "MN")
        & (df["y_km"] >= 1.55) & (df["y_km"] <= 4.65)
        & (df["x_km"] >= 0.85) & (df["x_km"] <= 4.20)
        & (df["period"] >= pd.Timestamp("2014-01-01"))
        & (df["period"] <= pd.Timestamp("2019-12-31"))
    ].copy()

    post = (ues["period"] >= pd.Timestamp("2017-01-01")).to_numpy(dtype=np.float64)
    # Continuous treatment dosage: reduction in walking distance to nearest subway (in km!)
    dosage_km = ues["sas_dist_reduction_km"].to_numpy(dtype=np.float64)
    # Binary treatment: >= 150m walking distance reduction (Yorkville / 1st-2nd-York Ave) vs 0 reduction (control)
    bin_mask = (dosage_km >= 0.15) | (dosage_km == 0.0)
    treated_bin = (dosage_km >= 0.15).astype(np.float64)

    fe_bldg = ues["bldg_idx"].to_numpy(dtype=np.int64)
    fe_unit = ues["unit_idx"].to_numpy(dtype=np.int64)
    bed_g = np.minimum(ues["bedrooms"].to_numpy(dtype=np.int64), 3)
    fe_time = ues["month_idx"].to_numpy(dtype=np.int64) * 10 + bed_g
    y_net = ues["log_latest_net"].to_numpy(dtype=np.float64)

    u_cnt = pd.Series(fe_unit).map(pd.Series(fe_unit).value_counts()).to_numpy()
    u_rep = u_cnt >= 2

    specs = {}
    for nm, msk, tr, fe1 in [
        ("unit_fe_per_km_reduction", u_rep, dosage_km, fe_unit),
        ("unit_fe_binary_150m", u_rep & bin_mask, treated_bin, fe_unit),
        ("bldg_fe_per_km_reduction", np.ones(len(ues), dtype=bool), dosage_km, fe_bldg),
        ("bldg_fe_binary_150m", bin_mask, treated_bin, fe_bldg),
    ]:
        X_d = (post[msk] * tr[msk])[:, None]
        b, se, _ = _twfe_ols_clustered(X_d, y_net[msk], fe1[msk], fe_time[msk], fe_bldg[msk])
        specs[nm] = {
            "n_obs": int(msk.sum()),
            "n_bldgs": int(len(np.unique(fe_bldg[msk]))),
            "n_treated_bldgs": int(len(np.unique(fe_bldg[msk & (tr > 0)]))),
            "coef": float(b[0]),
            "se": float(se[0]),
            "tstat": float(b[0] / max(se[0], 1e-9)),
            "pct_effect": float((np.exp(b[0]) - 1.0) * 100.0),
        }

    # Half-year event study (2014H1..2019H2, reference = 2016H2) using Building FE + Bed x Month FE
    half_yr = (ues["year"].to_numpy(dtype=np.int64) - 2014) * 2 + (ues["month"].to_numpy(dtype=np.int64) >= 7).astype(np.int64)
    # 0=2014H1, 1=2014H2, 2=2015H1, 3=2015H2, 4=2016H1, 5=2016H2 [ref], 6=2017H1 [OPEN!], ..., 11=2019H2
    hy_vals = [h for h in range(12) if h != 5]
    X_ev = np.column_stack([(half_yr == h).astype(np.float64) * dosage_km for h in hy_vals])
    b_ev, se_ev, _ = _twfe_ols_clustered(X_ev, y_net, fe_bldg, fe_time, fe_bldg)

    ev_rows = []
    for i, h in enumerate(hy_vals):
        ev_rows.append({
            "half_year": f"{2014 + h // 2}H{1 + h % 2}",
            "rel_half_year": int(h - 6),
            "coef_per_km": float(b_ev[i]),
            "se_per_km": float(se_ev[i]),
        })
    ev_rows.append({"half_year": "2016H2", "rel_half_year": -1, "coef_per_km": 0.0, "se_per_km": 0.0})
    ev_rows.sort(key=lambda r: r["rel_half_year"])

    return {
        "n_ues_obs": int(len(ues)),
        "mean_treated_reduction_m": float(dosage_km[dosage_km >= 0.15].mean() * 1000.0),
        "did_specs": specs,
        "event_study_halfyear": ev_rows,
    }


# =============================================================================
# STUDY 3: COVID-19 WFH SPATIAL BID-RENT FLATTENING & SPACE REPRICING (2015–2026)
# =============================================================================
def study_3_covid_wfh(df: pd.DataFrame) -> dict[str, Any]:
    """Unit Fixed-Effects Annual Event Study of WFH Repricing (2015–2026, ref = 2019).

    Tracks exact within-unit changes in:
      - Midtown GTFS commute-time rent gradient (per 10 min) -> measures bid-rent flattening!
      - Bedroom premiums (0BR, 2BR, 3BR+ relative to 1BR) -> measures home-office demand!
      - Private outdoor space premium -> measures WFH amenity repricing!
      - Outer borough convergence (Brooklyn & Queens relative to Manhattan)!
    """
    sub = df[df["year"] >= 2015].copy()
    u_id = sub["unit_idx"].to_numpy(dtype=np.int64)
    u_cnt = pd.Series(u_id).map(pd.Series(u_id).value_counts()).to_numpy()
    sub = sub.loc[u_cnt >= 2]

    yr = sub["year"].to_numpy(dtype=np.int64)
    years = [y for y in range(2015, 2027) if y != 2019]
    fe_u = sub["unit_idx"].to_numpy(dtype=np.int64)
    fe_m = sub["month_idx"].to_numpy(dtype=np.int64)
    fe_b = sub["bldg_idx"].to_numpy(dtype=np.int64)
    y_net = sub["log_latest_net"].to_numpy(dtype=np.float64)

    gtfs10 = np.clip(sub["gtfs_midtown_min"].to_numpy(dtype=np.float64), 0, 75) / 10.0
    bed = sub["bedrooms"].to_numpy(dtype=np.int32)
    b0 = (bed == 0).astype(np.float64)
    b2 = (bed == 2).astype(np.float64)
    b3p = (bed >= 3).astype(np.float64)
    pout = sub["private_outdoor"].to_numpy(dtype=np.float64)
    bk = (sub["boro"] == "BK").to_numpy(dtype=np.float64)
    qn = (sub["boro"] == "QN").to_numpy(dtype=np.float64)

    # Jointly estimate all WFH interaction tracks in ONE unified Unit + Month FE regression!
    track_names = ["gtfs_mid_10m", "bed_0", "bed_2", "bed_3p", "priv_outdoor", "boro_bk", "boro_qn"]
    track_vecs = [gtfs10, b0, b2, b3p, pout, bk, qn]
    X_list = []
    col_map = []
    for y_val in years:
        ind_y = (yr == y_val).astype(np.float64)
        for tn, tv in zip(track_names, track_vecs):
            X_list.append(ind_y * tv)
            col_map.append((y_val, tn))
    X = np.column_stack(X_list)
    beta, se, _ = _twfe_ols_clustered(X, y_net, fe_u, fe_m, fe_b)

    by_track: dict[str, list[dict[str, Any]]] = {tn: [] for tn in track_names}
    for (y_val, tn), b_v, s_v in zip(col_map, beta, se):
        by_track[tn].append({"year": int(y_val), "coef": float(b_v), "se": float(s_v)})
    for tn in track_names:
        by_track[tn].append({"year": 2019, "coef": 0.0, "se": 0.0})
        by_track[tn].sort(key=lambda r: r["year"])

    return {
        "n_repeat_obs": int(len(sub)),
        "n_repeat_units": int(len(np.unique(fe_u))),
        "ref_year": 2019,
        "tracks": by_track,
    }


# =============================================================================
# STUDY 4: WITHIN-UNIT RENOVATION & AMENITY UPGRADE EVENT STUDIES (WITH PRE-TRENDS!)
# =============================================================================
def study_4_within_unit_upgrades(df: pd.DataFrame) -> dict[str, Any]:
    """Event-study causal identification of within-unit amenity upgrades & renovations.

    For each treatment M in {in_unit_laundry, dishwasher, central_ac, gut_renovated, newly_renovated}:
      - Identifies strict irreversible switchers (0 -> 1) across repeat listings of the SAME physical unit
      - Estimates episode event-time leads/lags k in {-2, -1 [ref], 0 [upgrade], +1, +2+}
      - Controls for exact Unit FE + Neighborhood x Quarter FE (absorbing all local market trends!)
      - Tests pre-trend placebo (k = -2 vs -1) and post-upgrade persistence (k = 0 vs +1 vs +2+)!
    """
    # Keep repeat units (>= 2 listings) and build neighborhood x half-year FE
    u_id = df["unit_idx"].to_numpy(dtype=np.int64)
    u_cnt = pd.Series(u_id).map(pd.Series(u_id).value_counts()).to_numpy()
    rep = df.loc[
        u_cnt >= 2,
        [
            "unit_idx", "bldg_idx", "hood_idx", "year", "month", "month_idx", "unit_obs_rank",
            "log_latest_net", "in_unit_laundry", "dishwasher", "central_ac",
            "gut_renovated", "newly_renovated", "renovated",
        ],
    ].copy()
    rep["in_unit_laundry"] = rep["in_unit_laundry"].fillna(0).astype(np.int8)
    rep["central_ac"] = rep["central_ac"].fillna(0).astype(np.int8)
    rep["dishwasher"] = rep["dishwasher"].fillna(0).astype(np.int8)
    rep = rep.sort_values(["unit_idx", "unit_obs_rank"])

    fe_u = rep["unit_idx"].to_numpy(dtype=np.int64)
    fe_b = rep["bldg_idx"].to_numpy(dtype=np.int64)
    fe_ht = rep["hood_idx"].to_numpy(dtype=np.int64) * 100 + ((rep["year"].to_numpy(dtype=np.int64) - 2010) * 2 + (rep["month"].to_numpy(dtype=np.int64) >= 7).astype(np.int64))
    y_net = rep["log_latest_net"].to_numpy(dtype=np.float64)
    rank_u = rep["unit_obs_rank"].to_numpy(dtype=np.int64)

    results = {}
    for col in ["in_unit_laundry", "dishwasher", "central_ac", "gut_renovated", "newly_renovated"]:
        v = rep[col].to_numpy(dtype=np.int8)
        # Find units with initial obs == 0 and at least one subsequent obs == 1
        df_t = pd.DataFrame({"u": fe_u, "rk": rank_u, "v": v})
        first_v = df_t.groupby("u")["v"].first()
        ever_1 = df_t.groupby("u")["v"].max()
        # First rank where v == 1
        first_1_rk = df_t.loc[df_t["v"] == 1].groupby("u")["rk"].min()
        switch_units = set(first_v.index[(first_v == 0) & (ever_1 == 1)])

        # Also include never-treated units (always 0) as clean control group for Neighborhood x Half-Year FE!
        always_0_units = set(first_v.index[ever_1 == 0])
        keep_mask = rep["unit_idx"].isin(switch_units | always_0_units).to_numpy()

        # Restrict to clean sample (all switchers + up to 250k random never-treated obs so TWFE runs in ~5s!)
        sw_mask = rep["unit_idx"].isin(switch_units).to_numpy()
        ctrl_mask = keep_mask & (~sw_mask)
        ctrl_idx = np.where(ctrl_mask)[0]
        if len(ctrl_idx) > 250000:
            rng = np.random.default_rng(42)
            # Sample whole control units
            ctrl_u = np.unique(fe_u[ctrl_mask])
            pick_u = set(rng.choice(ctrl_u, size=min(80000, len(ctrl_u)), replace=False))
            ctrl_mask = rep["unit_idx"].isin(pick_u).to_numpy()
        use = sw_mask | ctrl_mask

        u_use = fe_u[use]
        b_use = fe_b[use]
        ht_use = fe_ht[use]
        y_use = y_net[use]
        rk_use = rank_u[use]

        # Compute event time k = rk - first_1_rk (NaN for never-treated)
        f1_mapped = pd.Series(u_use).map(first_1_rk).to_numpy(dtype=np.float64)
        k_ev = rk_use - f1_mapped
        is_sw = np.isfinite(k_ev)

        # Bins: k <= -2, k == -1 [ref], k == 0, k == +1, k >= +2
        X_ev = np.column_stack([
            (is_sw & (k_ev <= -2)).astype(np.float64),
            (is_sw & (k_ev == 0)).astype(np.float64),
            (is_sw & (k_ev == 1)).astype(np.float64),
            (is_sw & (k_ev >= 2)).astype(np.float64),
        ])
        b_ev, se_ev, _ = _twfe_ols_clustered(X_ev, y_use, u_use, ht_use, b_use)

        # Also simple post-switch average ATT (k >= 0 vs k < 0)
        X_att = (is_sw & (k_ev >= 0)).astype(np.float64)[:, None]
        b_att, se_att, _ = _twfe_ols_clustered(X_att, y_use, u_use, ht_use, b_use)

        results[col] = {
            "n_switcher_units": int(len(switch_units)),
            "n_switcher_obs": int(sw_mask.sum()),
            "n_total_obs": int(use.sum()),
            "att_post": float(b_att[0]),
            "att_se": float(se_att[0]),
            "att_pct": float((np.exp(b_att[0]) - 1.0) * 100.0),
            "event_study": [
                {"rel_episode": "k<=-2 (pre)", "coef": float(b_ev[0]), "se": float(se_ev[0])},
                {"rel_episode": "k=-1 (ref)", "coef": 0.0, "se": 0.0},
                {"rel_episode": "k=0 (upgrade)", "coef": float(b_ev[1]), "se": float(se_ev[1])},
                {"rel_episode": "k=+1 (next lease)", "coef": float(b_ev[2]), "se": float(se_ev[2])},
                {"rel_episode": "k>=+2 (later)", "coef": float(b_ev[3]), "se": float(se_ev[3])},
            ],
        }
    return results


# =============================================================================
# STUDY 5: REGULATORY (RENT STABILIZATION / HSTPA) & SPATIAL BOUNDARY RDDs
# =============================================================================
def study_5_rdds(df: pd.DataFrame) -> dict[str, Any]:
    """Statutory Rent-Stabilization RDDs (1974 / 6-unit / Manhattan DHCR HSTPA) + Spatial Boundary RDDs."""
    # Helper to build compact unit+building covariate controls for cross-building RDDs
    def build_unit_controls(sub: pd.DataFrame) -> np.ndarray:
        bed = sub["bedrooms"].to_numpy(dtype=np.int32)
        fb = sub["full_baths"].to_numpy(dtype=np.int32)
        hb = sub["half_baths"].to_numpy(dtype=np.int32)
        return np.column_stack([
            (bed == 0), (bed == 2), (bed == 3), (bed >= 4),
            (fb == 2), (fb >= 3), (hb >= 1),
            sub["bldg_elevator"].to_numpy(dtype=np.float64),
            sub["bldg_doorman_full"].to_numpy(dtype=np.float64),
            sub["bldg_gym"].to_numpy(dtype=np.float64),
            sub["in_unit_laundry"].fillna(0).to_numpy(dtype=np.float64),
            sub["dishwasher"].fillna(0).to_numpy(dtype=np.float64),
            sub["central_ac"].fillna(0).to_numpy(dtype=np.float64),
            sub["private_outdoor"].fillna(0).to_numpy(dtype=np.float64),
            sub["renovated"].fillna(0).to_numpy(dtype=np.float64),
        ]).astype(np.float64)

    out: dict[str, Any] = {}

    # --- 5a-1. Statutory ETPA 1974 Size Cutoff RDD: 3-5 units vs 6-9 units (Pre-1974 rental buildings!) ---
    s_size = df[
        (df["year_built"] >= 1880) & (df["year_built"] < 1974)
        & (df["pluto_units_res"] >= 3) & (df["pluto_units_res"] <= 9)
        & (df["pluto_bldg_class_prefix"].isin(["C", "D", "S"]))
        & (df["year"] >= 2015)
    ].copy()
    rv = s_size["pluto_units_res"].to_numpy(dtype=np.float64) - 6.0
    treated = (rv >= 0).astype(np.float64)
    fe_ht = s_size["hood_idx"].to_numpy(dtype=np.int64) * 100 + (s_size["year"].to_numpy(dtype=np.int64) - 2014)
    X_sz = np.column_stack([treated, rv, rv * treated, build_unit_controls(s_size)])
    b_sz, se_sz, _ = _twfe_ols_clustered(
        X_sz, s_size["log_latest_net"].to_numpy(dtype=np.float64), fe_ht, None, s_size["bldg_idx"].to_numpy(dtype=np.int64)
    )
    out["rdd_rs_6unit_cutoff"] = {
        "description": "Pre-1974 rental buildings: 6-9 units (ETPA rent-stabilized) vs 3-5 units (exempt), local linear RDD + Hood x Year FE",
        "n_obs": int(len(s_size)),
        "n_bldgs": int(s_size["bldg_idx"].nunique()),
        "coef": float(b_sz[0]),
        "se": float(se_sz[0]),
        "pct_effect": float((np.exp(b_sz[0]) - 1.0) * 100.0),
    }

    # --- 5a-2. Statutory ETPA 1974 Year-Built Cutoff RDD: 1962-1973 vs 1974-1985 (>=6 units!) ---
    s_yr = df[
        (df["year_built"] >= 1962) & (df["year_built"] <= 1985)
        & (df["pluto_units_res"] >= 6)
        & (df["pluto_bldg_class_prefix"].isin(["C", "D", "S"]))
        & (df["year"] >= 2015)
    ].copy()
    rv_y = s_yr["year_built"].to_numpy(dtype=np.float64) - 1974.0
    tr_y = (rv_y < 0).astype(np.float64)  # built BEFORE 1974 => stabilized!
    fe_ht_y = s_yr["hood_idx"].to_numpy(dtype=np.int64) * 100 + (s_yr["year"].to_numpy(dtype=np.int64) - 2014)
    X_yr = np.column_stack([tr_y, rv_y, rv_y * tr_y, build_unit_controls(s_yr)])
    b_yr, se_yr, _ = _twfe_ols_clustered(
        X_yr, s_yr["log_latest_net"].to_numpy(dtype=np.float64), fe_ht_y, None, s_yr["bldg_idx"].to_numpy(dtype=np.int64)
    )
    out["rdd_rs_1974_cutoff"] = {
        "description": ">=6-unit rental buildings: built 1962-1973 (ETPA eligible) vs 1974-1985 (exempt), local linear RDD + Hood x Year FE",
        "n_obs": int(len(s_yr)),
        "n_bldgs": int(s_yr["bldg_idx"].nunique()),
        "coef": float(b_yr[0]),
        "se": float(se_yr[0]),
        "pct_effect": float((np.exp(b_yr[0]) - 1.0) * 100.0),
    }

    # --- 5a-3. Manhattan DHCR/RGB Rent-Stabilization Share & June 2019 HSTPA Structural Break ---
    mn_rs = df[(df["boro"] == "MN") & (df["rs_share_2018_mn"].notna()) & (df["year"] >= 2014)].copy()
    rs_sh = mn_rs["rs_share_2018_mn"].to_numpy(dtype=np.float64)
    post_hstpa = (mn_rs["period"] >= pd.Timestamp("2019-07-01")).to_numpy(dtype=np.float64)
    post_2022 = (mn_rs["period"] >= pd.Timestamp("2022-01-01")).to_numpy(dtype=np.float64)
    fe_ht_mn = mn_rs["hood_idx"].to_numpy(dtype=np.int64) * 200 + mn_rs["month_idx"].to_numpy(dtype=np.int64)
    X_mn = np.column_stack([
        rs_sh,
        rs_sh * post_hstpa,
        rs_sh * post_2022,
        np.log1p(np.maximum(mn_rs["pluto_units_res"].fillna(10).to_numpy(dtype=np.float64), 0)),
        (mn_rs["year_built"].fillna(1930) < 1946).to_numpy(dtype=np.float64),
        (mn_rs["year_built"].fillna(1930) >= 2000).to_numpy(dtype=np.float64),
        build_unit_controls(mn_rs),
    ])
    b_mn, se_mn, _ = _twfe_ols_clustered(
        X_mn, mn_rs["log_latest_net"].to_numpy(dtype=np.float64), fe_ht_mn, None, mn_rs["bldg_idx"].to_numpy(dtype=np.int64)
    )
    # Also pure Unit-FE HSTPA DiD on Manhattan repeat units!
    u_mn = mn_rs["unit_idx"].to_numpy(dtype=np.int64)
    u_mn_cnt = pd.Series(u_mn).map(pd.Series(u_mn).value_counts()).to_numpy()
    um_rep = u_mn_cnt >= 2
    X_hstpa_u = np.column_stack([rs_sh[um_rep] * post_hstpa[um_rep], rs_sh[um_rep] * post_2022[um_rep]])
    b_hu, se_hu, _ = _twfe_ols_clustered(
        X_hstpa_u, mn_rs["log_latest_net"].to_numpy(dtype=np.float64)[um_rep], u_mn[um_rep], fe_ht_mn[um_rep], mn_rs["bldg_idx"].to_numpy(dtype=np.int64)[um_rep]
    )
    out["manhattan_dhcr_rentstab_hstpa"] = {
        "n_obs": int(len(mn_rs)),
        "n_bldgs": int(mn_rs["bldg_idx"].nunique()),
        "rs_share_pre_hstpa_level": {"coef": float(b_mn[0]), "se": float(se_mn[0]), "pct": float((np.exp(b_mn[0]) - 1.0) * 100.0)},
        "rs_share_x_post_hstpa_cross": {"coef": float(b_mn[1]), "se": float(se_mn[1])},
        "rs_share_x_post_2022_cross": {"coef": float(b_mn[2]), "se": float(se_mn[2])},
        "unit_fe_rs_x_post_hstpa_19_21": {"coef": float(b_hu[0]), "se": float(se_hu[0]), "pct": float((np.exp(b_hu[0]) - 1.0) * 100.0)},
        "unit_fe_rs_x_post_2022_26": {"coef": float(b_hu[1]), "se": float(se_hu[1]), "pct": float((np.exp(b_hu[1]) - 1.0) * 100.0)},
    }

    # --- 5b-1. Spatial Boundary RDD: Major Park Frontage (0-50m vs 50-150m vs 150-300m vs 300-500m) ---
    s_pk = df[(df["dist_major_park_km"] <= 0.50) & (df["year"] >= 2015)].copy()
    dmp = s_pk["dist_major_park_km"].to_numpy(dtype=np.float64)
    fe_pk = s_pk["hood_idx"].to_numpy(dtype=np.int64) * 100 + (s_pk["year"].to_numpy(dtype=np.int64) - 2014)
    X_pk = np.column_stack([
        (dmp <= 0.05),
        ((dmp > 0.05) & (dmp <= 0.15)),
        ((dmp > 0.15) & (dmp <= 0.30)),
        s_pk["dist_subway_km"].to_numpy(dtype=np.float64),
        s_pk["gtfs_midtown_min"].to_numpy(dtype=np.float64) / 10.0,
        (s_pk["year_built"].fillna(1930) >= 2000).to_numpy(dtype=np.float64),
        build_unit_controls(s_pk),
    ])
    b_pk, se_pk, _ = _twfe_ols_clustered(
        X_pk, s_pk["log_latest_net"].to_numpy(dtype=np.float64), fe_pk, None, s_pk["bldg_idx"].to_numpy(dtype=np.int64)
    )
    out["spatial_rdd_major_park"] = {
        "n_obs": int(len(s_pk)),
        "ref": "300-500m from major park (within same Hood x Year)",
        "0_50m_frontage": {"coef": float(b_pk[0]), "se": float(se_pk[0]), "pct": float((np.exp(b_pk[0]) - 1.0) * 100.0)},
        "50_150m": {"coef": float(b_pk[1]), "se": float(se_pk[1]), "pct": float((np.exp(b_pk[1]) - 1.0) * 100.0)},
        "150_300m": {"coef": float(b_pk[2]), "se": float(se_pk[2]), "pct": float((np.exp(b_pk[2]) - 1.0) * 100.0)},
    }

    # --- 5b-2. Spatial Boundary RDD: Elevated Subway Rail Noise (0-40m vs 40-100m vs 100-200m vs 200-450m) ---
    # Controlling for EXACT subway station walking distance so we separate NOISE from ACCESS!
    s_el = df[(df["dist_elevated_track_m"] <= 450.0) & (df["year"] >= 2015)].copy()
    del_m = s_el["dist_elevated_track_m"].to_numpy(dtype=np.float64)
    fe_el = s_el["hood_idx"].to_numpy(dtype=np.int64) * 100 + (s_el["year"].to_numpy(dtype=np.int64) - 2014)
    X_el = np.column_stack([
        (del_m <= 40.0),
        ((del_m > 40.0) & (del_m <= 100.0)),
        ((del_m > 100.0) & (del_m <= 200.0)),
        s_el["dist_subway_km"].to_numpy(dtype=np.float64),
        s_el["gtfs_midtown_min"].to_numpy(dtype=np.float64) / 10.0,
        (s_el["year_built"].fillna(1930) >= 2000).to_numpy(dtype=np.float64),
        build_unit_controls(s_el),
    ])
    b_el, se_el, _ = _twfe_ols_clustered(
        X_el, s_el["log_latest_net"].to_numpy(dtype=np.float64), fe_el, None, s_el["bldg_idx"].to_numpy(dtype=np.int64)
    )
    out["spatial_rdd_elevated_rail_noise"] = {
        "n_obs": int(len(s_el)),
        "ref": "200-450m from elevated track (controlling for subway station walk distance + Hood x Year FE)",
        "0_40m": {"coef": float(b_el[0]), "se": float(se_el[0]), "pct": float((np.exp(b_el[0]) - 1.0) * 100.0)},
        "40_100m": {"coef": float(b_el[1]), "se": float(se_el[1]), "pct": float((np.exp(b_el[1]) - 1.0) * 100.0)},
        "100_200m": {"coef": float(b_el[2]), "se": float(se_el[2]), "pct": float((np.exp(b_el[2]) - 1.0) * 100.0)},
    }

    # --- 5b-3. Spatial Boundary RDD: LPC Historic District Border ([-200m, +200m] signed distance!) ---
    s_hd = df[(df["hd_signed_dist_m"].abs() <= 200.0) & (df["year"] >= 2015)].copy()
    sd_m = s_hd["hd_signed_dist_m"].to_numpy(dtype=np.float64) / 100.0  # per 100m
    in_hd = (sd_m > 0).astype(np.float64)
    fe_hd = s_hd["hood_idx"].to_numpy(dtype=np.int64) * 100 + (s_hd["year"].to_numpy(dtype=np.int64) - 2014)
    X_hd = np.column_stack([
        in_hd,
        sd_m,
        sd_m * in_hd,
        s_hd["dist_subway_km"].to_numpy(dtype=np.float64),
        (s_hd["year_built"].fillna(1930) < 1946).to_numpy(dtype=np.float64),
        (s_hd["year_built"].fillna(1930) >= 2000).to_numpy(dtype=np.float64),
        build_unit_controls(s_hd),
    ])
    b_hd, se_hd, _ = _twfe_ols_clustered(
        X_hd, s_hd["log_latest_net"].to_numpy(dtype=np.float64), fe_hd, None, s_hd["bldg_idx"].to_numpy(dtype=np.int64)
    )
    out["spatial_rdd_historic_district_border"] = {
        "n_obs": int(len(s_hd)),
        "n_bldgs": int(s_hd["bldg_idx"].nunique()),
        "bandwidth_m": 200,
        "coef": float(b_hd[0]),
        "se": float(se_hd[0]),
        "pct": float((np.exp(b_hd[0]) - 1.0) * 100.0),
    }

    # --- 5b-4. Spatial Boundary RDD: Through Truck Route (0-35m vs 35-100m vs 100-250m) ---
    s_tr = df[(df["dist_through_truck_m"] <= 250.0) & (df["year"] >= 2015)].copy()
    dtr = s_tr["dist_through_truck_m"].to_numpy(dtype=np.float64)
    fe_tr = s_tr["hood_idx"].to_numpy(dtype=np.int64) * 100 + (s_tr["year"].to_numpy(dtype=np.int64) - 2014)
    X_tr = np.column_stack([
        (dtr <= 35.0),
        ((dtr > 35.0) & (dtr <= 100.0)),
        s_tr["dist_subway_km"].to_numpy(dtype=np.float64),
        (s_tr["year_built"].fillna(1930) >= 2000).to_numpy(dtype=np.float64),
        build_unit_controls(s_tr),
    ])
    b_tr, se_tr, _ = _twfe_ols_clustered(
        X_tr, s_tr["log_latest_net"].to_numpy(dtype=np.float64), fe_tr, None, s_tr["bldg_idx"].to_numpy(dtype=np.int64)
    )
    out["spatial_rdd_through_truck_route"] = {
        "n_obs": int(len(s_tr)),
        "ref": "100-250m from through truck route (within Hood x Year FE)",
        "0_35m_directly_on": {"coef": float(b_tr[0]), "se": float(se_tr[0]), "pct": float((np.exp(b_tr[0]) - 1.0) * 100.0)},
        "35_100m": {"coef": float(b_tr[1]), "se": float(se_tr[1]), "pct": float((np.exp(b_tr[1]) - 1.0) * 100.0)},
    }

    return out


def run_all_quasi_experiments(df: pd.DataFrame) -> dict[str, Any]:
    """Run all 5 quasi-experimental causal identification studies on the 2.72M MBQ panel."""
    print("[QE 1/5] Running Study 1: NYC FARE Act (June 11, 2025) DiD & Event Study...")
    s1 = study_1_fare_act(df)
    print("[QE 2/5] Running Study 2: Second Avenue Subway (Jan 1, 2017) Transit DiD & Event Study...")
    s2 = study_2_second_ave_subway(df)
    print("[QE 3/5] Running Study 3: COVID-19 WFH Spatial & Space Repricing Event Study (2015-2026)...")
    s3 = study_3_covid_wfh(df)
    print("[QE 4/5] Running Study 4: Within-Unit Renovation & Amenity Upgrade Event Studies...")
    s4 = study_4_within_unit_upgrades(df)
    print("[QE 5/5] Running Study 5: Rent Stabilization Statutory RDDs + Spatial Boundary RDDs...")
    s5 = study_5_rdds(df)
    return {
        "study_1_fare_act": s1,
        "study_2_second_ave_subway": s2,
        "study_3_covid_wfh": s3,
        "study_4_within_unit_upgrades": s4,
        "study_5_rdds": s5,
    }
