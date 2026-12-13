"""Gold-Standard 3-Tier Cross-Fitted Panel-DML (Chernozhukov et al. 2018) with Demeaned Confounders.

Fixes the classic tree-FE nuisance pitfall: when residualizing building-demeaned outcomes
(y - y_bar_b) or unit-demeaned outcomes (y - y_bar_u) with GBDTs, the nuisance learner MUST
receive BOTH raw context W AND demeaned confounders (W - W_bar_b / W - W_bar_u) so trees can
separate within-building bedroom/sqft/time deviations from the treatment of interest!

Also applies unit physical consensus & causal durable forward-fill (matching M3/M4) so
attenuation is removed symmetrically across Bayesian SCM and Nonparametric Panel-DML.
"""
from __future__ import annotations

import math
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from scm_nyc.causal.dml_and_ml_benchmark import _cluster_se_1d, _prepare_ml_frame


UNIT_TIME_CONFOUNDERS = [
    "day_since_2014", "year", "month", "doy", "post_fare_ind",
    "bedrooms", "bathrooms", "full_baths", "half_baths",
    "has_sqft", "log_sqft", "room_count", "floor_num", "has_floor",
    "in_unit_laundry", "dishwasher", "central_ac",
    "hardwood", "fireplace", "private_outdoor", "balcony", "terrace",
    "private_garden", "private_roof", "has_view", "view_water", "view_skyline",
    "gut_renovated", "newly_renovated", "renovated",
    "duplex_triplex", "penthouse", "is_loft", "railroad", "basement_garden",
    "high_ceilings", "exposed_brick", "rent_stabilized_text", "income_restricted_text",
    "src_feed_i", "src_owner_i",
    "exp_south", "exp_count", "has_exposure", "is_front_unit", "is_rear_unit",
    "desc_furnished", "desc_short_term", "desc_utilities_incl",
    "desc_floor_through", "desc_corner_unit", "desc_walkin_closet", "desc_stainless_stone",
]


def _demean_by_group(arr: np.ndarray, g_inv: np.ndarray, g_cnt: np.ndarray) -> np.ndarray:
    means = np.bincount(g_inv, weights=arr, minlength=len(g_cnt)) / g_cnt
    return (arr - means[g_inv]).astype(np.float32)


def run_panel_dml_v4(df: pd.DataFrame, n_subsample: int = 500000, seed: int = 20261212) -> dict[str, Any]:
    """Run exact Within-Unit Panel-DML & Within-Building Panel-DML with demeaned confounders."""
    t0 = time.time()
    rng = np.random.default_rng(seed)

    # Sample buildings intact up to ~500k rows
    all_bldgs = df["bldg_idx"].unique()
    rng.shuffle(all_bldgs)
    b_counts = df.groupby("bldg_idx").size()
    chosen = []
    tot = 0
    for b in all_bldgs:
        chosen.append(b)
        tot += int(b_counts.loc[b])
        if tot >= n_subsample:
            break
    sub = df[df["bldg_idx"].isin(set(chosen))].copy().reset_index(drop=True)

    # Apply causal chronological forward-fill for durable appliances (identical to SCM!)
    sub = sub.sort_values(["unit_idx", "day_since_2014", "listing_id"]).reset_index(drop=True)
    for c in ("in_unit_laundry", "dishwasher", "central_ac"):
        sub[c] = sub.groupby("unit_idx")[c].cummax().astype(np.int8)

    X_raw = _prepare_ml_frame(sub)
    y_all = sub["log_latest_net"].to_numpy(dtype=np.float64)
    b_ids = sub["bldg_idx"].to_numpy(dtype=np.int64)
    u_ids = sub["unit_idx"].to_numpy(dtype=np.int64)

    lgb_y_kw = dict(
        n_estimators=220, learning_rate=0.06, num_leaves=63, min_child_samples=80,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed, verbose=-1,
    )
    lgb_d_kw = dict(
        n_estimators=140, learning_rate=0.07, num_leaves=45, min_child_samples=80,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed + 1, verbose=-1,
    )

    out: dict[str, Any] = {
        "n_obs_total": int(len(sub)),
        "within_building_panel_dml_v4": {},
        "within_unit_panel_dml_v4": {},
    }

    # =========================================================================
    # 1. Within-Building Panel-DML (buildings with >= 3 listings, passing W_raw + W_demeaned!)
    # =========================================================================
    b_cnt_row = sub.groupby("bldg_idx")["listing_id"].transform("count").to_numpy()
    wb_m = b_cnt_row >= 3
    sub_wb = sub.loc[wb_m].reset_index(drop=True)
    X_wb_raw = X_raw.loc[wb_m].reset_index(drop=True)
    y_wb = y_all[wb_m]
    b_wb = b_ids[wb_m]
    _, b_inv, b_cnt = np.unique(b_wb, return_inverse=True, return_counts=True)
    y_wb_dm = (y_wb - (np.bincount(b_inv, weights=y_wb, minlength=len(b_cnt)) / b_cnt)[b_inv]).astype(np.float64)
    fold_wb = (b_wb * 2654435761) % 5
    N_wb = len(sub_wb)

    # Precompute building-demeaned unit/time confounders once!
    wb_dm_cols: dict[str, np.ndarray] = {}
    for c in UNIT_TIME_CONFOUNDERS:
        if c in X_wb_raw.columns:
            arr = np.nan_to_num(X_wb_raw[c].to_numpy(dtype=np.float32), nan=0.0)
            wb_dm_cols[f"dm_{c}"] = _demean_by_group(arr, b_inv, b_cnt)
    X_wb_dm_df = pd.DataFrame(wb_dm_cols)
    ctx_cols = ["x_km", "y_km", "boro_code_i", "bldg_elevator", "bldg_doorman_full", "year_built", "total_floors", "day_since_2014", "year", "month"]
    X_wb_ctx = X_wb_raw[ctx_cols]

    wb_specs = [
        ("in_unit_laundry_wb", "in_unit_laundry", ["in_unit_laundry"]),
        ("dishwasher_wb", "dishwasher", ["dishwasher"]),
        ("central_ac_wb", "central_ac", ["central_ac"]),
        ("balcony_wb", "balcony", ["balcony", "private_outdoor"]),
        ("terrace_wb", "terrace", ["terrace", "private_outdoor"]),
        ("full_bath_2_wb", None, ["full_baths", "bathrooms"]),
        ("penthouse_wb", "penthouse", ["penthouse"]),
        ("railroad_wb", "railroad", ["railroad"]),
        ("desc_furnished_wb", "desc_furnished", ["desc_furnished"]),
        ("exp_south_wb", "exp_south", ["exp_south", "exp_count", "has_exposure"]),
    ]

    for name, col, drop_base in wb_specs:
        D = (sub_wb["full_baths"].to_numpy() == 2).astype(np.float64) if name == "full_bath_2_wb" else sub_wb[col].to_numpy(dtype=np.float64)
        D_dm = (D - (np.bincount(b_inv, weights=D, minlength=len(b_cnt)) / b_cnt)[b_inv]).astype(np.float64)
        drop_dm = {f"dm_{c}" for c in drop_base}
        keep_dm = [c for c in X_wb_dm_df.columns if c not in drop_dm]
        W = np.hstack([X_wb_dm_df[keep_dm].to_numpy(dtype=np.float32), X_wb_ctx.to_numpy(dtype=np.float32)])

        y_hat = np.empty(N_wb, dtype=np.float64)
        d_hat = np.empty(N_wb, dtype=np.float64)
        for f in range(5):
            te = fold_wb == f
            tr = ~te
            my = lgb.LGBMRegressor(**lgb_y_kw).fit(W[tr], y_wb_dm[tr])
            y_hat[te] = my.predict(W[te])
            md = lgb.LGBMRegressor(**lgb_d_kw).fit(W[tr], D_dm[tr])
            d_hat[te] = md.predict(W[te])
        theta, se = _cluster_se_1d(y_wb_dm - y_hat, D_dm - d_hat, b_wb)
        r2_y = float(1.0 - np.var(y_wb_dm - y_hat) / max(np.var(y_wb_dm), 1e-12))
        out["within_building_panel_dml_v4"][name] = {
            "coef": theta, "se": se,
            "pct_effect": float((math.exp(theta) - 1.0) * 100.0),
            "ci95_lo_pct": float((math.exp(theta - 1.96 * se) - 1.0) * 100.0),
            "ci95_hi_pct": float((math.exp(theta + 1.96 * se) - 1.0) * 100.0),
            "tstat": float(theta / max(se, 1e-12)),
            "within_bldg_nuisance_r2": round(r2_y, 4),
            "n_obs": int(N_wb),
        }
        print(f"    [Panel-DML-WB] {name:22s}: {(math.exp(theta)-1)*100:+6.2f}% ± {196*se:4.2f}% (t={theta/max(se,1e-12):+6.1f}, R2_wb={r2_y:.3f})")

    # =========================================================================
    # 2. Within-Unit Panel-DML (repeat units >= 2 listings, exact unit demeaning!)
    # =========================================================================
    u_cnt_row = sub.groupby("unit_idx")["listing_id"].transform("count").to_numpy()
    wu_m = u_cnt_row >= 2
    sub_wu = sub.loc[wu_m].reset_index(drop=True)
    X_wu_raw = X_raw.loc[wu_m].reset_index(drop=True)
    y_wu = y_all[wu_m]
    u_wu = u_ids[wu_m]
    b_wu = b_ids[wu_m]
    _, u_inv, u_cnt = np.unique(u_wu, return_inverse=True, return_counts=True)
    y_wu_dm = (y_wu - (np.bincount(u_inv, weights=y_wu, minlength=len(u_cnt)) / u_cnt)[u_inv]).astype(np.float64)
    fold_wu = (b_wu * 2654435761) % 5
    N_wu = len(sub_wu)

    tv_cols = [
        "day_since_2014", "year", "month", "doy", "post_fare_ind", "fare_fee_exp",
        "in_unit_laundry", "dishwasher", "central_ac", "hardwood",
        "gut_renovated", "newly_renovated", "renovated",
        "desc_furnished", "desc_short_term", "desc_utilities_incl", "desc_stainless_stone",
        "rent_stabilized_text", "no_fee_text", "broker_fee_text", "src_feed_i", "src_owner_i",
    ]
    wu_dm_cols = {f"udm_{c}": _demean_by_group(np.nan_to_num(X_wu_raw[c].to_numpy(dtype=np.float32), nan=0.0), u_inv, u_cnt) for c in tv_cols if c in X_wu_raw.columns}
    X_wu_dm_df = pd.DataFrame(wu_dm_cols)
    wu_ctx = X_wu_raw[["x_km", "y_km", "boro_code_i", "bedrooms", "bldg_elevator", "day_since_2014", "year", "month"]]

    wu_specs = [
        ("in_unit_laundry_wu", "in_unit_laundry", ["in_unit_laundry"]),
        ("dishwasher_wu", "dishwasher", ["dishwasher"]),
        ("gut_renovated_wu", "gut_renovated", ["gut_renovated", "newly_renovated", "renovated"]),
        ("desc_furnished_wu", "desc_furnished", ["desc_furnished"]),
        ("fare_act_fee_wu", "fare_fee_exp", ["fare_fee_exp"]),
    ]

    for name, col, drop_base in wu_specs:
        D = X_wu_raw[col].to_numpy(dtype=np.float64)
        D_dm = (D - (np.bincount(u_inv, weights=D, minlength=len(u_cnt)) / u_cnt)[u_inv]).astype(np.float64)
        drop_dm = {f"udm_{c}" for c in drop_base}
        keep_dm = [c for c in X_wu_dm_df.columns if c not in drop_dm]
        W = np.hstack([X_wu_dm_df[keep_dm].to_numpy(dtype=np.float32), wu_ctx.to_numpy(dtype=np.float32)])

        y_hat = np.empty(N_wu, dtype=np.float64)
        d_hat = np.empty(N_wu, dtype=np.float64)
        for f in range(5):
            te = fold_wu == f
            tr = ~te
            my = lgb.LGBMRegressor(**lgb_y_kw).fit(W[tr], y_wu_dm[tr])
            y_hat[te] = my.predict(W[te])
            md = lgb.LGBMRegressor(**lgb_d_kw).fit(W[tr], D_dm[tr])
            d_hat[te] = md.predict(W[te])
        theta, se = _cluster_se_1d(y_wu_dm - y_hat, D_dm - d_hat, b_wu)
        r2_y = float(1.0 - np.var(y_wu_dm - y_hat) / max(np.var(y_wu_dm), 1e-12))
        out["within_unit_panel_dml_v4"][name] = {
            "coef": theta, "se": se,
            "pct_effect": float((math.exp(theta) - 1.0) * 100.0),
            "ci95_lo_pct": float((math.exp(theta - 1.96 * se) - 1.0) * 100.0),
            "ci95_hi_pct": float((math.exp(theta + 1.96 * se) - 1.0) * 100.0),
            "tstat": float(theta / max(se, 1e-12)),
            "within_unit_nuisance_r2": round(r2_y, 4),
            "n_obs": int(N_wu),
        }
        print(f"    [Panel-DML-WU] {name:22s}: {(math.exp(theta)-1)*100:+6.2f}% ± {196*se:4.2f}% (t={theta/max(se,1e-12):+6.1f}, R2_wu={r2_y:.3f})")

    out["elapsed_sec"] = round(time.time() - t0, 1)
    return out
