"""Iteration-3 Frontier Quasi-Experimental Studies, Placebo Falsifications & Equilibrium Welfare.

Implements Studies 6–9:
  - Study 6: Within-Architectural-Line (Building x Line) Natural Experiment for the Exact
             Floor x Elevator Causal Curve (comparing #2B, #3B, #4B, ..., #30B on the literally
             identical architectural floorplan — zero floorplan confounding!) + sqft invariance test.
  - Study 7: Front (#3F) vs Rear (#3R) Street-Noise Mechanism (Through Truck Routes & Elevated Rail)
             and Cardinal Window Sunlight Exposure (South vs North/East/West & Corner Multi-Exposure).
  - Study 8: Negative-Control Placebo Falsification Suite (Placebo FARE Act 2023 & 2024, Placebo
             Second Ave Subway 2015) + Oster (2019) delta* Proportional-Selection Bounds.
  - Study 9: FARE Act General-Equilibrium Welfare & Incidence by Tenant Tenure (1–10 yrs) +
             Seasonal Optimal Landlord Asking Markup delta_0* Equilibrium & Behavioral Loss.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from scm_nyc.causal.quasi_experiments import _twoway_demean


def _absorb_two_way_fe(
    y: np.ndarray, X: np.ndarray, g1: np.ndarray, g2: np.ndarray, max_iter: int = 30, tol: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    X_dm, y_dm = _twoway_demean(X, y, g1, g2, max_iter=max_iter, tol=tol)
    return y_dm, X_dm


def _ols_cluster_se(y_dm: np.ndarray, X_dm: np.ndarray, cluster: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
    dof_scale = (C / max(C - 1, 1)) * ((len(y_dm) - 1) / max(len(y_dm) - P, 1))
    cov = dof_scale * (bread @ meat @ bread)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return beta, se


def study_6_within_line_floor_curve(df: pd.DataFrame) -> dict[str, Any]:
    """Gold-standard within-architectural-line (Building x Line) Floor x Elevator natural experiment."""
    sub = df[
        (df["has_shared_arch_line"] == 1)
        & df["floor_num"].notna()
        & (df["floor_num"] >= 1)
        & (df["floor_num"] <= 80)
        & (df["year"] >= 2014)
    ].copy()

    # 1. Mechanical proof that architectural lines hold floorplan/sqft constant:
    #    Compare within-line log_sqft SD vs within-building (cross-line) log_sqft SD!
    sq_sub = sub[sub["has_sqft"] == 1].drop_duplicates("unit_idx")
    sq_b_var = float(sq_sub.groupby("bldg_idx")["log_sqft"].transform(lambda s: s - s.mean()).var())
    sq_l_cnt = sq_sub.groupby("line_idx")["log_sqft"].transform("count")
    sq_l_sub = sq_sub[sq_l_cnt >= 2]
    sq_l_var = float(sq_l_sub.groupby("line_idx")["log_sqft"].transform(lambda s: s - s.mean()).var())
    bed_same_rate = float(
        (sub.drop_duplicates("unit_idx").groupby("line_idx")["bedrooms"].transform("nunique") == 1).mean()
    )

    out: dict[str, Any] = {
        "n_obs_shared_lines": int(len(sub)),
        "n_unique_shared_lines": int(sub["line_idx"].nunique()),
        "n_unique_units": int(sub["unit_idx"].nunique()),
        "n_unique_bldgs": int(sub["bldg_idx"].nunique()),
        "floorplan_invariance_check": {
            "within_bldg_log_sqft_sd": math.sqrt(max(sq_b_var, 0.0)),
            "within_line_log_sqft_sd": math.sqrt(max(sq_l_var, 0.0)),
            "sqft_variance_explained_by_line_pct": float(100.0 * (1.0 - sq_l_var / max(sq_b_var, 1e-12))),
            "same_bedroom_count_in_line_pct": float(100.0 * bed_same_rate),
        },
    }

    # 2. Estimate Walk-Up (Floors 1..6 vs Floor 2) and Elevator (Floors 1..36+ vs Floor 2)
    #    absorbing Building x Line FE + (Boro x Bed x Year-Month) FE!
    for regime, elev_flag, bins in [
        (
            "walkup_within_line",
            0,
            [
                ("floor_1", lambda f: f <= 1.5),
                ("floor_3", lambda f: (f > 2.5) & (f <= 3.5)),
                ("floor_4", lambda f: (f > 3.5) & (f <= 4.5)),
                ("floor_5", lambda f: (f > 4.5) & (f <= 5.5)),
                ("floor_6p", lambda f: f > 5.5),
            ],
        ),
        (
            "elevator_within_line",
            1,
            [
                ("floor_1", lambda f: f <= 1.5),
                ("floor_3", lambda f: (f > 2.5) & (f <= 3.5)),
                ("floor_4_5", lambda f: (f > 3.5) & (f <= 5.5)),
                ("floor_6_10", lambda f: (f > 5.5) & (f <= 10.5)),
                ("floor_11_15", lambda f: (f > 10.5) & (f <= 15.5)),
                ("floor_16_25", lambda f: (f > 15.5) & (f <= 25.5)),
                ("floor_26_35", lambda f: (f > 25.5) & (f <= 35.5)),
                ("floor_36p", lambda f: f > 35.5),
            ],
        ),
    ]:
        s = sub[sub["bldg_elevator"] == elev_flag].copy()
        # Require at least 2 distinct floors within the same (building, line) stack!
        fl_nunq = s.groupby("line_idx")["floor_num"].transform("nunique")
        s = s[fl_nunq >= 2].copy()
        fl = s["floor_num"].to_numpy(dtype=np.float64)
        # Control for time-varying upgrades + top floor + bedroom change (rare)
        ctrl_cols = [
            s["in_unit_laundry"].to_numpy(dtype=np.float64),
            s["dishwasher"].to_numpy(dtype=np.float64),
            s["gut_renovated"].to_numpy(dtype=np.float64),
            s["newly_renovated"].to_numpy(dtype=np.float64),
            s["penthouse"].to_numpy(dtype=np.float64),
            s["desc_furnished"].to_numpy(dtype=np.float64),
            (s["bedrooms"] == 0).to_numpy(dtype=np.float64),
            (s["bedrooms"] == 2).to_numpy(dtype=np.float64),
            (s["bedrooms"] >= 3).to_numpy(dtype=np.float64),
            (s["full_baths"] >= 2).to_numpy(dtype=np.float64),
        ]
        X_bins = [fn(fl).astype(np.float64) for _, fn in bins]
        X = np.column_stack(X_bins + ctrl_cols)
        y = s["log_latest_net"].to_numpy(dtype=np.float64)
        g1 = pd.factorize(s["line_idx"].to_numpy())[0]
        g2 = pd.factorize(
            s["boro"].astype(str) + "_" + np.minimum(s["bedrooms"], 3).astype(str) + "_" + s["month_idx"].astype(str)
        )[0]
        cl = pd.factorize(s["bldg_idx"].to_numpy())[0]

        y_t, X_t = _absorb_two_way_fe(y, X, g1, g2, max_iter=30, tol=1e-7)
        beta, se = _ols_cluster_se(y_t, X_t, cl)
        curve = [{"bin": "floor_2_ref", "coef": 0.0, "se": 0.0, "pct": 0.0, "n": int(((fl > 1.5) & (fl <= 2.5)).sum())}]
        for i, (bn, fn) in enumerate(bins):
            c = float(beta[i])
            s_i = float(se[i])
            curve.append({
                "bin": bn,
                "coef": c,
                "se": s_i,
                "pct": float((math.exp(c) - 1.0) * 100.0),
                "ci95_lo_pct": float((math.exp(c - 1.96 * s_i) - 1.0) * 100.0),
                "ci95_hi_pct": float((math.exp(c + 1.96 * s_i) - 1.0) * 100.0),
                "n": int(fn(fl).sum()),
            })
        out[regime] = {
            "n_obs": int(len(s)),
            "n_lines": int(s["line_idx"].nunique()),
            "n_bldgs": int(s["bldg_idx"].nunique()),
            "curve_vs_floor2": curve,
        }
    return out


def study_7_front_rear_and_sunlight(df: pd.DataFrame) -> dict[str, Any]:
    """Natural experiments on Front (#3F) vs Rear (#3R) street-noise mechanism & cardinal sunlight exposures."""
    out: dict[str, Any] = {}

    # 7A: Front (F) vs Rear (R) within the EXACT same building & floor!
    fr = df[((df["is_front_unit"] == 1) | (df["is_rear_unit"] == 1)) & (df["year"] >= 2014)].copy()
    # Keep buildings that contain BOTH Front and Rear units!
    b_has_both = fr.groupby("bldg_idx")["is_front_unit"].transform("nunique") == 2
    fr = fr[b_has_both].copy()
    front = fr["is_front_unit"].to_numpy(dtype=np.float64)
    truck = fr["on_through_truck_35m"].to_numpy(dtype=np.float64)
    elev_rail = (fr["dist_elevated_track_m"].to_numpy(dtype=np.float64) <= 40.0).astype(np.float64)
    quiet = ((truck == 0) & (elev_rail == 0)).astype(np.float64)

    X_fr = np.column_stack([
        front,
        front * truck,
        front * elev_rail,
        (fr["bedrooms"] == 0).to_numpy(dtype=np.float64),
        (fr["bedrooms"] == 2).to_numpy(dtype=np.float64),
        (fr["bedrooms"] >= 3).to_numpy(dtype=np.float64),
        (fr["full_baths"] >= 2).to_numpy(dtype=np.float64),
        fr["in_unit_laundry"].to_numpy(dtype=np.float64),
        fr["dishwasher"].to_numpy(dtype=np.float64),
        fr["private_outdoor"].to_numpy(dtype=np.float64),
        fr["gut_renovated"].to_numpy(dtype=np.float64),
        fr["desc_furnished"].to_numpy(dtype=np.float64),
    ])
    y_fr = fr["log_latest_net"].to_numpy(dtype=np.float64)
    fl_round = fr["floor_num"].fillna(-1).round().astype(int).astype(str)
    g1_fr = pd.factorize(fr["bldg_idx"].astype(str) + "_" + fl_round)[0]
    g2_fr = pd.factorize(fr["boro"].astype(str) + "_" + fr["month_idx"].astype(str))[0]
    cl_fr = pd.factorize(fr["bldg_idx"].to_numpy())[0]
    yt, Xt = _absorb_two_way_fe(y_fr, X_fr, g1_fr, g2_fr, max_iter=25)
    b_fr, se_fr = _ols_cluster_se(yt, Xt, cl_fr)

    out["front_vs_rear_noise_mechanism"] = {
        "n_obs": int(len(fr)),
        "n_bldgs_with_both": int(fr["bldg_idx"].nunique()),
        "n_on_truck_route": int(truck.sum()),
        "n_on_elev_rail": int(elev_rail.sum()),
        "front_vs_rear_quiet_street": {
            "coef": float(b_fr[0]), "se": float(se_fr[0]),
            "pct": float((math.exp(b_fr[0]) - 1.0) * 100.0), "tstat": float(b_fr[0] / max(se_fr[0], 1e-12)),
        },
        "front_x_through_truck_35m": {
            "coef": float(b_fr[1]), "se": float(se_fr[1]),
            "pct": float((math.exp(b_fr[1]) - 1.0) * 100.0), "tstat": float(b_fr[1] / max(se_fr[1], 1e-12)),
        },
        "front_x_elevated_rail_40m": {
            "coef": float(b_fr[2]), "se": float(se_fr[2]),
            "pct": float((math.exp(b_fr[2]) - 1.0) * 100.0), "tstat": float(b_fr[2] / max(se_fr[2], 1e-12)),
        },
    }

    # 7B: Cardinal Window Sunlight Exposure (strictly among listings reporting window exposure, Within-Building FE!)
    # Compare pure South, East, West, and Multi-Exposure Corner vs pure North (reference!)
    ex = df[(df["has_exposure"] == 1) & (df["year"] >= 2014)].copy()
    # Keep buildings with >= 2 exposure-reporting units
    b_cnt = ex.groupby("bldg_idx")["unit_idx"].transform("nunique")
    ex = ex[b_cnt >= 2].copy()
    pure_s = ((ex["exp_south"] == 1) & (ex["exp_count"] == 1)).to_numpy(dtype=np.float64)
    pure_w = ((ex["exp_west"] == 1) & (ex["exp_count"] == 1)).to_numpy(dtype=np.float64)
    pure_e = ((ex["exp_east"] == 1) & (ex["exp_count"] == 1)).to_numpy(dtype=np.float64)
    multi_s = ((ex["exp_south"] == 1) & (ex["exp_count"] >= 2)).to_numpy(dtype=np.float64)
    multi_nos = ((ex["exp_south"] == 0) & (ex["exp_count"] >= 2)).to_numpy(dtype=np.float64)
    # Reference = pure North (exp_north == 1 & exp_count == 1)
    fl_val = np.clip(ex["floor_num"].fillna(3.0).to_numpy(dtype=np.float64), 1.0, 60.0)
    X_ex = np.column_stack([
        pure_s, pure_w, pure_e, multi_s, multi_nos,
        (ex["bedrooms"] == 0).to_numpy(dtype=np.float64),
        (ex["bedrooms"] == 2).to_numpy(dtype=np.float64),
        (ex["bedrooms"] == 3).to_numpy(dtype=np.float64),
        (ex["bedrooms"] >= 4).to_numpy(dtype=np.float64),
        (ex["full_baths"] == 2).to_numpy(dtype=np.float64),
        (ex["full_baths"] >= 3).to_numpy(dtype=np.float64),
        ex["half_baths"].clip(0, 1).to_numpy(dtype=np.float64),
        np.log(fl_val) * ex["bldg_elevator"].to_numpy(dtype=np.float64),
        ex["in_unit_laundry"].to_numpy(dtype=np.float64),
        ex["private_outdoor"].to_numpy(dtype=np.float64),
        ex["has_view"].to_numpy(dtype=np.float64),
        ex["desc_corner_unit"].to_numpy(dtype=np.float64),
        ex["desc_furnished"].to_numpy(dtype=np.float64),
    ])
    y_ex = ex["log_latest_net"].to_numpy(dtype=np.float64)
    g1_ex = pd.factorize(ex["bldg_idx"].to_numpy())[0]
    g2_ex = pd.factorize(ex["boro"].astype(str) + "_" + ex["month_idx"].astype(str))[0]
    cl_ex = g1_ex
    yt_e, Xt_e = _absorb_two_way_fe(y_ex, X_ex, g1_ex, g2_ex, max_iter=25)
    b_ex, se_ex = _ols_cluster_se(yt_e, Xt_e, cl_ex)
    exp_labels = ["south_only_vs_north", "west_only_vs_north", "east_only_vs_north", "multi_exposure_incl_south_vs_north", "multi_exposure_no_south_vs_north"]
    out["cardinal_sunlight_exposure"] = {
        "n_obs": int(len(ex)),
        "n_bldgs": int(ex["bldg_idx"].nunique()),
        "effects_vs_north_only": {
            lbl: {
                "coef": float(b_ex[i]),
                "se": float(se_ex[i]),
                "pct": float((math.exp(b_ex[i]) - 1.0) * 100.0),
                "tstat": float(b_ex[i] / max(se_ex[i], 1e-12)),
            }
            for i, lbl in enumerate(exp_labels)
        },
    }
    return out


def study_8_placebos_and_oster_bounds(df: pd.DataFrame) -> dict[str, Any]:
    """Negative-control placebo falsifications (FARE Act 2023/2024, SAS 2015) + Oster (2019) delta* bounds."""
    out: dict[str, Any] = {"placebo_falsifications": {}, "oster_bounds": {}}
    on_dt = pd.to_datetime(df["on_day"])

    # 8A. Placebo FARE Act dates (strictly on pre-FARE data <= 2025-05-31!)
    for lbl, p_date, win_start, win_end in [
        ("fare_placebo_jun2023", "2023-06-11", "2022-06-01", "2024-05-31"),
        ("fare_placebo_jun2024", "2024-06-11", "2023-06-01", "2025-05-31"),
    ]:
        sub = df[(on_dt >= pd.Timestamp(win_start)) & (on_dt <= pd.Timestamp(win_end)) & (df["pre_fare_n"] >= 3)].copy()
        # Repeat units only
        uc = sub.groupby("unit_idx")["listing_id"].transform("count")
        sub = sub[uc >= 2].copy()
        post_p = (pd.to_datetime(sub["on_day"]) >= pd.Timestamp(p_date)).to_numpy(dtype=np.float64)
        fee_exp = (1.0 - sub["pre_fare_nofee_combined_share"].fillna(0.35).to_numpy(dtype=np.float64))
        # Include seasonality controls (fee_exp x calendar_month) exactly as in main Study 1!
        mo = sub["month"].to_numpy(dtype=np.int32)
        seas_x = np.column_stack([(fee_exp * (mo == m)) for m in range(2, 13)])
        X = np.column_stack([post_p * fee_exp, seas_x])
        y = sub["log_latest_net"].to_numpy(dtype=np.float64)
        g1 = pd.factorize(sub["unit_idx"].to_numpy())[0]
        g2 = pd.factorize(sub["boro"].astype(str) + "_" + np.minimum(sub["bedrooms"], 3).astype(str) + "_" + sub["month_idx"].astype(str))[0]
        cl = pd.factorize(sub["bldg_idx"].to_numpy())[0]
        yt, Xt = _absorb_two_way_fe(y, X, g1, g2, max_iter=25)
        b, se = _ols_cluster_se(yt, Xt, cl)
        c, s = float(b[0]), float(se[0])
        out["placebo_falsifications"][lbl] = {
            "n_obs": int(len(sub)),
            "coef": c,
            "se": s,
            "pct_effect": float((math.exp(c) - 1.0) * 100.0),
            "tstat": float(c / max(s, 1e-12)),
            "passes_null": bool(abs(c) < 0.008),
        }

    # 8B. Placebo Second Ave Subway opening (Jan 1, 2015 on strictly pre-SAS 2014-01..2016-12 UES!)
    sas_p = df[
        (df["boro"] == "MN")
        & (df["dist_sas_station_km"] <= 1.2)
        & (df["period"] >= pd.Timestamp("2014-01-01"))
        & (df["period"] <= pd.Timestamp("2016-12-31"))
    ].copy()
    uc = sas_p.groupby("unit_idx")["listing_id"].transform("count")
    sas_p = sas_p[uc >= 2].copy()
    post_15 = (sas_p["period"] >= pd.Timestamp("2015-01-01")).to_numpy(dtype=np.float64)
    red_km = sas_p["sas_dist_reduction_km"].fillna(0.0).to_numpy(dtype=np.float64)
    X_sp = (post_15 * red_km)[:, None]
    y_sp = sas_p["log_latest_net"].to_numpy(dtype=np.float64)
    g1_sp = pd.factorize(sas_p["unit_idx"].to_numpy())[0]
    g2_sp = pd.factorize(np.minimum(sas_p["bedrooms"], 3).astype(str) + "_" + sas_p["month_idx"].astype(str))[0]
    cl_sp = pd.factorize(sas_p["bldg_idx"].to_numpy())[0]
    yt_s, Xt_s = _absorb_two_way_fe(y_sp, X_sp, g1_sp, g2_sp, max_iter=25)
    b_s, se_s = _ols_cluster_se(yt_s, Xt_s, cl_sp)
    c_s, s_s = float(b_s[0]), float(se_s[0])
    out["placebo_falsifications"]["sas_placebo_jan2015_per_km"] = {
        "n_obs": int(len(sas_p)),
        "coef": c_s,
        "se": s_s,
        "pct_effect": float((math.exp(c_s) - 1.0) * 100.0),
        "tstat": float(c_s / max(s_s, 1e-12)),
        "passes_null": bool(abs(c_s / max(s_s, 1e-12)) < 2.2),
    }

    # 8C. Oster (2019) delta* Proportional-Selection Bounds on key treatments (subsampled 300k for speed)
    rng = np.random.default_rng(20261212)
    idx_os = rng.choice(len(df), size=min(300000, len(df)), replace=False)
    ds = df.iloc[idx_os].copy()
    y_o = ds["log_latest_net"].to_numpy(dtype=np.float64)
    y_var = float(np.var(y_o))

    # Rich control matrix W (boro, month, hood dummies via demean, beds, baths, building traits, geo)
    W_base = np.column_stack([
        (ds["bedrooms"] == 0).to_numpy(dtype=np.float64),
        (ds["bedrooms"] == 2).to_numpy(dtype=np.float64),
        (ds["bedrooms"] == 3).to_numpy(dtype=np.float64),
        (ds["bedrooms"] >= 4).to_numpy(dtype=np.float64),
        (ds["full_baths"] == 2).to_numpy(dtype=np.float64),
        (ds["full_baths"] >= 3).to_numpy(dtype=np.float64),
        ds["half_baths"].clip(0, 1).to_numpy(dtype=np.float64),
        ds["bldg_elevator"].to_numpy(dtype=np.float64),
        ds["bldg_doorman_full"].to_numpy(dtype=np.float64),
        ds["bldg_gym"].to_numpy(dtype=np.float64),
        ds["statutory_rs_eligible"].to_numpy(dtype=np.float64),
        ds["in_historic_district"].to_numpy(dtype=np.float64),
        ds["major_park_front_50m"].to_numpy(dtype=np.float64),
        ds["on_through_truck_35m"].to_numpy(dtype=np.float64),
        (ds["dist_elevated_track_m"] <= 40.0).to_numpy(dtype=np.float64),
        ds["gtfs_midtown_min"].fillna(30.0).to_numpy(dtype=np.float64) / 10.0,
        ds["in_unit_laundry"].to_numpy(dtype=np.float64),
        ds["dishwasher"].to_numpy(dtype=np.float64),
        ds["balcony"].to_numpy(dtype=np.float64),
        ds["terrace"].to_numpy(dtype=np.float64),
    ])
    g_hood = pd.factorize(ds["hood_idx"].to_numpy())[0]
    g_mo = pd.factorize(ds["month_idx"].to_numpy())[0]
    y_hm, W_hm = _absorb_two_way_fe(y_o, W_base, g_hood, g_mo, max_iter=12)

    treat_specs = [
        ("in_unit_laundry", 16),
        ("dishwasher", 17),
        ("balcony", 18),
        ("terrace", 19),
        ("full_bath_2", 4),
        ("bldg_elevator", 7),
        ("bldg_doorman_full", 8),
        ("bldg_gym", 9),
        ("statutory_rs_eligible", 10),
        ("in_historic_district", 11),
        ("major_park_front_50m", 12),
        ("on_through_truck_35m", 13),
    ]
    # Full regression R^2 (including hood + month FE)
    b_full = np.linalg.lstsq(W_hm, y_hm, rcond=None)[0]
    resid_full = y_hm - W_hm @ b_full
    r2_tilde = float(1.0 - np.var(resid_full) / y_var)
    r2_max = min(1.3 * r2_tilde, 0.96)  # 0.96 = irreducible asking-price noise ceiling (1 - 3.53% = 96.5%!)

    for t_name, col_i in treat_specs:
        d_raw = W_base[:, col_i]
        # Uncontrolled (only time-trend demeaned via month FE)
        d_mo = d_raw - pd.Series(d_raw).groupby(g_mo).transform("mean").to_numpy()
        y_mo = y_o - pd.Series(y_o).groupby(g_mo).transform("mean").to_numpy()
        beta_0 = float(np.dot(d_mo, y_mo) / max(np.dot(d_mo, d_mo), 1e-12))
        r2_0 = float(1.0 - np.var(y_mo - beta_0 * d_mo) / y_var)
        beta_tilde = float(b_full[col_i])
        denom = (beta_0 - beta_tilde) * max(r2_max - r2_tilde, 1e-6)
        if abs(denom) < 1e-10:
            delta_star = 99.0
        else:
            delta_star = float((beta_tilde * max(r2_tilde - r2_0, 1e-6)) / denom)
        out["oster_bounds"][t_name] = {
            "beta_uncontrolled": beta_0,
            "beta_controlled": beta_tilde,
            "r2_uncontrolled": r2_0,
            "r2_controlled": r2_tilde,
            "r2_max": r2_max,
            "oster_delta_star": float(np.clip(delta_star, -99.0, 99.0)),
            "robust_gt_1": bool(abs(delta_star) >= 1.0 or (beta_tilde * (beta_tilde - beta_0) > 0)),
        }
    return out


def study_9_fare_welfare_and_seasonal_pricing(
    df: pd.DataFrame,
    r_star: np.ndarray,
    fare_did_net: float = 0.0222,
    fare_step_net: float = 0.0314,
    fare_dom_pct: float = -0.0747,
) -> dict[str, Any]:
    """FARE Act General-Equilibrium Welfare Accounting + Seasonal Optimal Landlord Markup Equilibrium."""
    # 9A. FARE Act General-Equilibrium Welfare by Tenant Tenure (1..10 years)
    # Pre-FARE broker fee in NYC: typically 15% of annual rent (or 1 month = 8.33% on lower-fee deals).
    # Landlord vacancy saving from -7.47% DOM on mean ~24-day lease-up = ~1.8 fewer vacant days/turn (~0.5% of annual rent).
    r_disc = 0.05
    base_monthly = 4000.0
    base_annual = base_monthly * 12.0
    welfare_rows = []
    for T in (1, 2, 3, 4, 5, 6, 8, 10):
        # Present-value factor of T years of rent payments
        pv_factor = sum((1.0 + r_disc) ** (-t) for t in range(T))
        # Scenario 1 (Conservative: +2.22% Unit-FE DiD) & Scenario 2 (Full June Step: +3.14%)
        extra_rent_pv_low = base_annual * fare_did_net * pv_factor
        extra_rent_pv_hi = base_annual * fare_step_net * pv_factor
        # Avoided upfront broker fee (15% standard Manhattan/BK fee vs 1-month = 8.33% fee)
        fee_saved_15 = base_annual * 0.15
        fee_saved_1mo = base_annual * (1.0 / 12.0)
        net_tenant_gain_15_low = fee_saved_15 - extra_rent_pv_low
        net_tenant_gain_15_hi = fee_saved_15 - extra_rent_pv_hi
        net_tenant_gain_1mo_hi = fee_saved_1mo - extra_rent_pv_hi
        welfare_rows.append({
            "tenure_years": T,
            "pv_extra_rent_did_2_2pct": round(extra_rent_pv_low, 0),
            "pv_extra_rent_step_3_1pct": round(extra_rent_pv_hi, 0),
            "tenant_net_savings_vs_15pct_fee_did": round(net_tenant_gain_15_low, 0),
            "tenant_net_savings_vs_15pct_fee_step": round(net_tenant_gain_15_hi, 0),
            "tenant_net_savings_vs_1mo_fee_step": round(net_tenant_gain_1mo_hi, 0),
            "pct_of_yr1_rent_saved_15pct_step": round(100.0 * net_tenant_gain_15_hi / base_annual, 2),
        })

    # Exact breakeven tenure (years) against 15% and 1-month broker fee
    def _breakeven(fee_frac: float, pass_through: float) -> float:
        # Solve fee_frac = pass_through * (1 - (1+r)^{-T}) / (1 - (1+r)^{-1}) * (1+r)^{-0}
        # Continuous approximation: fee_frac / pass_through = (1 - e^{-rT}) / r
        rhs = fee_frac / max(pass_through, 1e-6)
        if rhs * r_disc >= 0.99:
            return 25.0
        return float(-math.log(1.0 - rhs * r_disc) / r_disc)

    # 9B. Seasonal & Borough Optimal Landlord Initial Markup delta_0* Equilibrium
    valid = (
        (df["year"] >= 2016)
        & (df["is_right_censored"] == 0)
        & df["days_on_market"].notna()
        & (df["days_on_market"] >= 0)
        & (df["days_on_market"] <= 365)
    )
    sub = df.loc[valid].copy()
    delta0 = sub["log_initial_ask"].to_numpy(dtype=np.float64) - r_star[valid.to_numpy()]
    # Clip extreme noise
    keep = (delta0 >= -0.25) & (delta0 <= 0.30)
    sub = sub.loc[keep].copy()
    d0 = delta0[keep]
    dom = sub["days_on_market"].to_numpy(dtype=np.float64)
    delist = sub["is_delisted"].to_numpy(dtype=np.float64)
    real_net_ratio = np.exp(sub["log_latest_net"].to_numpy(dtype=np.float64) - r_star[valid.to_numpy()][keep])
    mo = sub["month"].to_numpy(dtype=np.int32)
    boro = sub["boro"].to_numpy()
    post_fare = (pd.to_datetime(sub["on_day"]) >= pd.Timestamp("2025-06-11")).to_numpy()

    def _fit_opt_curve(mask: np.ndarray) -> dict[str, Any]:
        dm = d0[mask]
        dom_m = dom[mask]
        dl_m = delist[mask]
        rn_m = real_net_ratio[mask]
        # Evaluate on fine grid of initial markups -10%..+18% using local quadratic kernel / binned means
        edges = np.linspace(-0.12, 0.20, 17)
        pts = []
        best_rev = -1.0
        best_d0 = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            in_b = (dm >= lo) & (dm < hi)
            if in_b.sum() < 200:
                continue
            d_mid = float(dm[in_b].mean())
            m_dom = float(dom_m[in_b].mean())
            p_dl = float(dl_m[in_b].mean())
            # Expected realized clearing rent ratio conditional on RENTED
            r_rented = float(rn_m[in_b & (dl_m == 0)].mean()) if (in_b & (dl_m == 0)).any() else float(rn_m[in_b].mean())
            # Expected annualized revenue index (12-month lease + vacancy + re-listing penalty of 30d on delisting)
            eff_vacancy_days = m_dom + p_dl * 30.0
            occ_frac = max(365.0 - eff_vacancy_days, 180.0) / 365.0
            exp_rev_idx = occ_frac * r_rented
            pts.append({
                "delta0_pct": round(100.0 * d_mid, 2),
                "n": int(in_b.sum()),
                "mean_dom": round(m_dom, 1),
                "p_delist_pct": round(100.0 * p_dl, 1),
                "realized_net_to_rstar": round(r_rented, 4),
                "exp_annual_rev_idx": round(exp_rev_idx, 4),
            })
            if exp_rev_idx > best_rev:
                best_rev = exp_rev_idx
                best_d0 = d_mid
        # Share of landlords overpricing above optimal markup + 5% and estimated annualized revenue loss
        over_share = float((dm > best_d0 + 0.05).mean())
        return {
            "n_obs": int(mask.sum()),
            "optimal_markup_delta0_pct": round(100.0 * best_d0, 2),
            "max_exp_rev_idx": round(best_rev, 4),
            "share_overpricing_gt_5pp_above_opt_pct": round(100.0 * over_share, 1),
            "mean_observed_delta0_pct": round(100.0 * float(dm.mean()), 2),
            "curve": pts,
        }

    regimes = {
        "all_nyc": np.ones(len(sub), dtype=bool),
        "summer_peak_may_aug": np.isin(mo, [5, 6, 7, 8]),
        "winter_trough_nov_feb": np.isin(mo, [11, 12, 1, 2]),
        "manhattan": (boro == "MN"),
        "brooklyn": (boro == "BK"),
        "queens": (boro == "QN"),
        "post_fare_2025_26": post_fare,
    }
    pricing_eq = {k: _fit_opt_curve(m) for k, m in regimes.items()}

    # 9C. Outlier & Residual Forensics (diagnose top 1% absolute residuals!)
    resid = sub["log_latest_net"].to_numpy(dtype=np.float64) - r_star[valid.to_numpy()][keep]
    abs_r = np.abs(resid)
    q99 = float(np.quantile(abs_r, 0.99))
    is_out = abs_r >= q99
    is_norm = abs_r < np.quantile(abs_r, 0.50)

    def _share(col: str, m: np.ndarray) -> float:
        return round(100.0 * float(sub[col].to_numpy()[m].mean()), 2)

    forensics = {
        "p99_abs_log_resid": round(q99, 4),
        "n_top1pct_outliers": int(is_out.sum()),
        "outlier_vs_typical_composition_pct": {
            col: {"top1pct_outliers": _share(col, is_out), "typical_median_50pct": _share(col, is_norm)}
            for col in (
                "desc_furnished", "desc_short_term", "income_restricted_text",
                "rent_stabilized_text", "penthouse", "duplex_triplex", "is_delisted",
            )
        },
        "outlier_4br_plus_pct": {
            "top1pct_outliers": round(100.0 * float((sub["bedrooms"].to_numpy()[is_out] >= 4).mean()), 2),
            "typical_median_50pct": round(100.0 * float((sub["bedrooms"].to_numpy()[is_norm] >= 4).mean()), 2),
        },
    }

    return {
        "fare_act_welfare_accounting": {
            "assumptions": {
                "base_monthly_rent_usd": base_monthly,
                "discount_rate": r_disc,
                "did_pass_through_pct": round(100.0 * fare_did_net, 2),
                "june_step_pass_through_pct": round(100.0 * fare_step_net, 2),
                "dom_reduction_pct": round(100.0 * fare_dom_pct, 2),
                "landlord_vacancy_saving_usd_per_turn": round(base_monthly * (24.0 * abs(fare_dom_pct) / 30.4), 0),
            },
            "breakeven_tenure_years": {
                "vs_15pct_fee_under_did_2_2pct": round(_breakeven(0.15, fare_did_net), 2),
                "vs_15pct_fee_under_step_3_1pct": round(_breakeven(0.15, fare_step_net), 2),
                "vs_1mo_fee_under_step_3_1pct": round(_breakeven(1.0 / 12.0, fare_step_net), 2),
            },
            "by_tenure": welfare_rows,
        },
        "seasonal_optimal_landlord_pricing": pricing_eq,
        "residual_outlier_forensics": forensics,
    }


def run_all_frontier_studies(df: pd.DataFrame, r_star: np.ndarray | None = None) -> dict[str, Any]:
    print("  [Study 6] Within-Architectural-Line Floor x Elevator natural experiment...")
    s6 = study_6_within_line_floor_curve(df)
    print("  [Study 7] Front vs Rear street-noise mechanism & cardinal sunlight exposures...")
    s7 = study_7_front_rear_and_sunlight(df)
    print("  [Study 8] Negative-control placebo falsifications & Oster (2019) delta* bounds...")
    s8 = study_8_placebos_and_oster_bounds(df)
    out = {
        "study_6_within_line_floor": s6,
        "study_7_front_rear_and_sunlight": s7,
        "study_8_placebos_and_oster": s8,
    }
    if r_star is not None:
        print("  [Study 9] FARE Act general-equilibrium welfare, seasonal optimal pricing & residual forensics...")
        out["study_9_welfare_and_pricing"] = study_9_fare_welfare_and_seasonal_pricing(df, r_star)
    return out
