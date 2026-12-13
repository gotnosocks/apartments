"""Modal Massively Parallel Orchestration for Iteration-5 Frontier SCM:
  - M5a: Pure Bayesian 3-Level Collapsed SCM (Rich 5-Boro PLUTO Capital + School Dist x Family +
         Street Corridors + Manhattan-Grid Anisotropic GP + 16 SVC 2D GPs + Posterior Uncertainty Maps)
  - M5b: Orthogonalized Static-Context + Multi-Scale Spatial-Peer Robinson 3-Level SCM
         (Zero within-unit time noise! 2-Family LightGBM+CatBoost OOF Ensemble + Exact 3-Level Bayes)
  - Fair Apples-to-Apples Retrained LightGBM v4 (Pure & OOF-TE on identical v4 enriched features)
  - Frontier Causal Studies 10–13 (Congestion Pricing Jan 2025, School District DiDisc,
         Good Cause Eviction Apr 2024, L-Train Cancellation, Unmasking alpha_b via HPD/311/Storefronts,
         and Dynamic Within-Unit Search-Demand Elasticity)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "nyc-rent-scm-v5-frontier"
VOL_NAME = "nyc-scm-v1-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgomp1")
    .pip_install(
        "torch==2.6.0",
        "numpy>=2.1",
        "scipy>=1.14",
        "pandas>=2.2",
        "pyarrow>=17.0",
        "scikit-learn>=1.5",
        "lightgbm>=4.5",
        "catboost>=1.2",
    )
    .add_local_python_source("scm_nyc")
)


def _load_v4():
    from scm_nyc.modal_app_v3 import _load_clean_mbq_panel_v3

    return _load_clean_mbq_panel_v3("/vol/data/mbq_scm_panel_v4.parquet")


def _prepare_static_features_v5(df: "pd.DataFrame") -> "pd.DataFrame":
    """Strictly time-invariant, pre-treatment physical/building/PLUTO/location/unit-size feature frame.
    ZERO time columns (year/month/doy), ZERO building/unit IDs, ZERO time-varying upgrades!
    Guarantees Δg_OOF ≡ 0 within any physical unit across repeat episodes.
    """
    import numpy as np
    import pandas as pd

    num_cols = [
        # Spatial & Manhattan Grid
        "x_km", "y_km", "along_mn_ave_km", "across_mn_st_km",
        "dist_midtown_km", "dist_fidi_km", "dist_cbd_km",
        "dist_subway_km", "subway_routes_400m", "subway_routes_800m",
        "gtfs_midtown_min", "gtfs_fidi_min", "gtfs_cbd_min",
        "dist_central_park_km", "dist_prospect_park_km", "dist_major_park_km",
        "dist_any_park_km", "dist_river_park_km", "dist_waterfront_km",
        "dist_elevated_track_m", "dist_through_truck_m", "dist_local_truck_m",
        "log_jobs_access_3km_2019", "log_jobs_access_1km_2019", "jobs_growth_19_23",
        "hd_signed_dist_m", "dist_l_train_bk_km", "dist_non_l_bk_km", "dist_other_sd_km",
        # Rich 5-Borough PLUTO Physical Capital (v3 + v4!)
        "year_built", "last_alter_year", "pluto_units_res", "total_floors",
        "height_roof_ft", "avg_floor_height_ft", "res_area_per_unit",
        "retail_share", "has_ground_retail", "lot_coverage",
        "log_lotfront", "bldg_depth_ratio", "log_bldg_footprint",
        "log_builtfar", "far_utilization", "pluto_com_share",
        "is_multi_bldg_complex", "pluto_is_corner_lot", "pluto_is_detached",
        "pluto_is_attached", "pluto_irrlot", "pluto_has_basement",
        "has_major_alter", "alter_post2000", "alter_post2010", "is_mn_avenue",
        # Building Amenities & Regulation
        "in_historic_district", "is_individual_landmark", "pluto_flood_zone",
        "statutory_rs_eligible", "bldg_rs_text_share", "bldg_income_restricted_share",
        "bldg_elevator", "bldg_doorman_full", "bldg_doorman_virtual", "bldg_concierge",
        "bldg_gym", "bldg_pool", "bldg_roof_deck", "bldg_shared_outdoor",
        "bldg_laundry", "bldg_live_in_super", "bldg_parking", "bldg_package_room",
        "bldg_bike_room", "bldg_share_storage", "bldg_share_playroom",
        "bldg_share_no_pets", "bldg_share_doorman_part",
        # Static Unit Physical Traits (zero time-varying upgrades!)
        "bedrooms", "bathrooms", "full_baths", "half_baths", "room_count",
        "has_sqft", "log_sqft", "floor_num", "has_floor",
        "balcony", "terrace", "private_garden", "private_roof", "patio", "private_outdoor",
        "view_park", "view_water", "view_skyline", "view_city", "view_garden",
        "duplex_triplex", "penthouse", "is_loft", "railroad", "basement_garden",
        "flex_convertible", "alcove", "high_ceilings", "exposed_brick", "fireplace",
        "exp_north", "exp_south", "exp_east", "exp_west", "exp_multi_corner", "has_exposure",
        "is_front_unit", "is_rear_unit", "desc_floor_through", "desc_corner_unit",
        "desc_walkin_closet", "desc_keyed_elevator", "pet_not_allowed",
        "hvac_mini_split", "hvac_ptac",
    ]
    cols: dict[str, Any] = {}
    for c in num_cols:
        if c in df.columns:
            cols[c] = df[c].to_numpy(dtype=np.float32)

    cols["boro_num"] = df["boro"].map({"MN": 0, "BK": 1, "QN": 2}).fillna(0).to_numpy(dtype=np.float32)
    cols["hood_idx"] = df["hood_idx"].to_numpy(dtype=np.float32)
    cols["bldg_cls_prefix_num"] = df["pluto_bldg_class_prefix"].map({"C": 0, "D": 1, "R": 2, "B": 3, "A": 4, "S": 5}).fillna(6).to_numpy(dtype=np.float32)
    cols["bldg_cls_exact_num"] = pd.Categorical(df["pluto_bldg_class"].fillna("UNK").astype(str)).codes.astype(np.float32)
    cols["zone_grp_num"] = pd.Categorical(df["pluto_zone_grp"].fillna("OTHER").astype(str)).codes.astype(np.float32)
    cols["sd_num"] = pd.to_numeric(df["sd_clean"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    cols["pp_num"] = pd.to_numeric(df["pp_clean"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    cols["street_corr_num"] = df["street_corridor_id"].fillna(-1).to_numpy(dtype=np.float32)
    return pd.DataFrame(cols, index=df.index)


def _prepare_full_ml_v4(df: "pd.DataFrame") -> "pd.DataFrame":
    """Complete pre-treatment v4 feature matrix for apples-to-apples Fair LightGBM v4 benchmark."""
    import numpy as np
    import pandas as pd

    base = _prepare_static_features_v5(df)
    extra: dict[str, Any] = {}
    for c in [
        "year", "month", "month_idx", "day_since_2014", "doy",
        "in_unit_laundry", "in_bldg_laundry", "dishwasher", "central_ac",
        "gut_renovated", "newly_renovated", "renovated",
        "desc_furnished", "desc_short_term", "desc_utilities_incl", "desc_stainless_stone",
        "pre_fare_nofee_combined_share", "pre_fare_feed_share", "pre_fare_n",
    ]:
        if c in df.columns:
            extra[c] = df[c].to_numpy(dtype=np.float32)
    extra["post_fare"] = (df["year"].to_numpy() * 100 + df["month"].to_numpy() >= 202506).astype(np.float32)
    return pd.concat([base, pd.DataFrame(extra, index=df.index)], axis=1)


def _compute_spatial_peer_residual_features(
    ref_bldg_df: "pd.DataFrame",
    query_bldg_df: "pd.DataFrame",
    *,
    exclude_self: bool = False,
) -> "np.ndarray":
    """Exact zero-leakage multi-scale spatial & street-corridor peer residual features!
    Inputs are unique-building tables with columns:
      bldg_idx, x_km, y_km, bldg_elevator, cls_p, street_corridor_id, res_shrunk, n_obs
    Returns (len(query_bldg_df), 8) float32 array:
      [peer_75m, peer_200m, peer_500m, peer_1200m, peer_same_elev_250m,
       peer_same_cls_400m, peer_same_street, dist_nearest_km]
    """
    import numpy as np
    from scipy.spatial import cKDTree

    ref_xy = ref_bldg_df[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    q_xy = query_bldg_df[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    ref_res = ref_bldg_df["res_shrunk"].to_numpy(dtype=np.float64)
    ref_w_n = np.sqrt(np.maximum(ref_bldg_df["n_obs"].to_numpy(dtype=np.float64), 1.0))
    ref_elev = ref_bldg_df["bldg_elevator"].to_numpy(dtype=np.int8)
    ref_cls = ref_bldg_df["cls_p"].to_numpy(dtype=np.int8)
    q_elev = query_bldg_df["bldg_elevator"].to_numpy(dtype=np.int8)
    q_cls = query_bldg_df["cls_p"].to_numpy(dtype=np.int8)

    K = min(40, len(ref_bldg_df) - (1 if exclude_self else 0))
    tree = cKDTree(ref_xy)
    kq = K + 1 if exclude_self else K
    dists, idxs = tree.query(q_xy, k=kq, workers=-1)
    if exclude_self:
        dists = dists[:, 1:]
        idxs = idxs[:, 1:]

    nbr_res = ref_res[idxs]  # (Q, K)
    nbr_wn = ref_w_n[idxs]
    nbr_elev = ref_elev[idxs]
    nbr_cls = ref_cls[idxs]

    def _gauss_agg(sigma_km: float, extra_mask: "np.ndarray | None" = None) -> "np.ndarray":
        w = np.exp(-0.5 * (dists / sigma_km) ** 2) * nbr_wn
        if extra_mask is not None:
            w = w * extra_mask
        w_sum = np.sum(w, axis=1)
        # Shrink toward 0 when local peer weight is tiny (e.g. far inside held-out spatial tile!)
        return (np.sum(w * nbr_res, axis=1) / (w_sum + 1.5)).astype(np.float32)

    p75 = _gauss_agg(0.075)
    p200 = _gauss_agg(0.20)
    p500 = _gauss_agg(0.50)
    p1200 = _gauss_agg(1.20)
    p_elev = _gauss_agg(0.25, (nbr_elev == q_elev[:, None]).astype(np.float64))
    p_cls = _gauss_agg(0.40, (nbr_cls == q_cls[:, None]).astype(np.float64))
    d_near = np.clip(dists[:, 0], 0.0, 5.0).astype(np.float32)

    # Same-street-corridor peer residual (strictly out-of-fold / LOO!)
    st_ref = ref_bldg_df["street_corridor_id"].to_numpy(dtype=np.int64)
    st_q = query_bldg_df["street_corridor_id"].to_numpy(dtype=np.int64)
    st_sum: dict[int, float] = {}
    st_cnt: dict[int, float] = {}
    for s_id, rv, wn in zip(st_ref, ref_res, ref_w_n):
        if s_id >= 0:
            st_sum[int(s_id)] = st_sum.get(int(s_id), 0.0) + rv * wn
            st_cnt[int(s_id)] = st_cnt.get(int(s_id), 0.0) + wn
    p_street = np.zeros(len(query_bldg_df), dtype=np.float32)
    if exclude_self:
        q_res_self = query_bldg_df["res_shrunk"].to_numpy(dtype=np.float64)
        q_wn_self = np.sqrt(np.maximum(query_bldg_df["n_obs"].to_numpy(dtype=np.float64), 1.0))
        for i, (s_id, rv, wn) in enumerate(zip(st_q, q_res_self, q_wn_self)):
            if s_id >= 0 and int(s_id) in st_cnt:
                num = st_sum[int(s_id)] - rv * wn
                den = st_cnt[int(s_id)] - wn
                if den > 0.5:
                    p_street[i] = float(num / (den + 3.0))
    else:
        for i, s_id in enumerate(st_q):
            if s_id >= 0 and int(s_id) in st_cnt:
                p_street[i] = float(st_sum[int(s_id)] / (st_cnt[int(s_id)] + 3.0))

    return np.column_stack([p75, p200, p500, p1200, p_elev, p_cls, p_street, d_near]).astype(np.float32)


def _build_oof_robinson_v5(
    df_tr: "pd.DataFrame",
    y_tr: "np.ndarray",
    df_te: "pd.DataFrame",
    mu_fixed_tr: "np.ndarray",
    *,
    spatial_block_cv: bool = False,
    seed: int = 20261212,
) -> tuple["np.ndarray", "np.ndarray", dict[str, Any]]:
    """Iteration-5 Orthogonalized Static-Context + Spatial-Peer 2-Family Robinson Residualizer!

    1. Uses STRICTLY time-invariant physical/building/PLUTO/location/unit-size features (ZERO time columns,
       ZERO time-varying upgrades -> Δg_OOF ≡ 0 for repeat episodes of seen units!).
    2. Computes strictly Out-of-Fold Multi-Scale Spatial & Street-Corridor Peer Residual features inside
       5 folds (using spatial-tile-grouped folds for expC_spatial, building-grouped folds for expA/expB).
    3. Fits BOTH Tuned LightGBM AND Tuned CatBoost across all 5 folds and learns exact OOF convex weights.
    """
    import gc
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import torch
    from catboost import CatBoostRegressor

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    X_tr_base = _prepare_static_features_v5(df_tr).to_numpy(dtype=np.float32)
    X_te_base = _prepare_static_features_v5(df_te).to_numpy(dtype=np.float32)
    res_tr = (y_tr - mu_fixed_tr).astype(np.float64)

    b_tr = df_tr["bldg_idx"].to_numpy(dtype=np.int64)
    b_te = df_te["bldg_idx"].to_numpy(dtype=np.int64)
    if spatial_block_cv and "spatial_tile_id" in df_tr.columns:
        grp_tr = df_tr["spatial_tile_id"].fillna(0).to_numpy(dtype=np.int64)
        folds = (grp_tr * 2654435761) % 5
    else:
        folds = (b_tr * 2654435761) % 5

    # Build unique building tables for ultra-fast OOF spatial peer computation
    cls_map = {"C": 0, "D": 1, "R": 2, "B": 3, "A": 4, "S": 5}
    tr_tmp = pd.DataFrame({
        "bldg_idx": b_tr,
        "x_km": df_tr["x_km"].to_numpy(dtype=np.float64),
        "y_km": df_tr["y_km"].to_numpy(dtype=np.float64),
        "bldg_elevator": df_tr["bldg_elevator"].fillna(0).to_numpy(dtype=np.int8),
        "cls_p": df_tr["pluto_bldg_class_prefix"].map(cls_map).fillna(6).to_numpy(dtype=np.int8),
        "street_corridor_id": df_tr["street_corridor_id"].fillna(-1).to_numpy(dtype=np.int64),
        "res": res_tr,
        "fold": folds,
    })
    b_tr_agg = tr_tmp.groupby("bldg_idx", as_index=False).agg(
        x_km=("x_km", "first"), y_km=("y_km", "first"),
        bldg_elevator=("bldg_elevator", "first"), cls_p=("cls_p", "first"),
        street_corridor_id=("street_corridor_id", "first"),
        res_sum=("res", "sum"), n_obs=("res", "size"), fold=("fold", "first"),
    )
    b_tr_agg["res_shrunk"] = b_tr_agg["res_sum"] / (b_tr_agg["n_obs"] + 3.0)

    b_te_agg = pd.DataFrame({
        "bldg_idx": b_te,
        "x_km": df_te["x_km"].to_numpy(dtype=np.float64),
        "y_km": df_te["y_km"].to_numpy(dtype=np.float64),
        "bldg_elevator": df_te["bldg_elevator"].fillna(0).to_numpy(dtype=np.int8),
        "cls_p": df_te["pluto_bldg_class_prefix"].map(cls_map).fillna(6).to_numpy(dtype=np.int8),
        "street_corridor_id": df_te["street_corridor_id"].fillna(-1).to_numpy(dtype=np.int64),
    }).drop_duplicates("bldg_idx").reset_index(drop=True)

    # Precompute OOF spatial peer features for every training building (using ONLY buildings outside its fold!)
    b_tr_peers = np.zeros((len(b_tr_agg), 8), dtype=np.float32)
    for f in range(5):
        m_va = b_tr_agg["fold"].to_numpy() == f
        b_tr_peers[m_va] = _compute_spatial_peer_residual_features(
            b_tr_agg.loc[~m_va], b_tr_agg.loc[m_va], exclude_self=False
        )
    # Test building peers: for OOB unseen buildings, exclude_self=False; for seen buildings, exclude_self via bldg match!
    # Wait: even cleaner & 100% leak-free: for any test building that IS in b_tr_agg, use its OOF peer from b_tr_peers
    # (which NEVER sees its own building!), and for unseen test buildings query all b_tr_agg!
    tr_b_pos = {int(bid): i for i, bid in enumerate(b_tr_agg["bldg_idx"].to_numpy())}
    te_seen_mask = np.array([int(bid) in tr_b_pos for bid in b_te_agg["bldg_idx"].to_numpy()], dtype=bool)
    b_te_peers = np.zeros((len(b_te_agg), 8), dtype=np.float32)
    if (~te_seen_mask).any():
        b_te_peers[~te_seen_mask] = _compute_spatial_peer_residual_features(
            b_tr_agg, b_te_agg.loc[~te_seen_mask], exclude_self=False
        )
    if te_seen_mask.any():
        seen_idx = [tr_b_pos[int(bid)] for bid in b_te_agg.loc[te_seen_mask, "bldg_idx"].to_numpy()]
        b_te_peers[te_seen_mask] = b_tr_peers[seen_idx]

    # Map building peer features back to observation rows
    tr_row_pos = np.array([tr_b_pos[int(bid)] for bid in b_tr], dtype=np.int64)
    te_b_pos = {int(bid): i for i, bid in enumerate(b_te_agg["bldg_idx"].to_numpy())}
    te_row_pos = np.array([te_b_pos[int(bid)] for bid in b_te], dtype=np.int64)

    X_tr = np.hstack([X_tr_base, b_tr_peers[tr_row_pos]])
    X_te = np.hstack([X_te_base, b_te_peers[te_row_pos]])

    lgb_kw = dict(
        n_estimators=950,
        learning_rate=0.04,
        num_leaves=191,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_lambda=10.0,
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
    )
    use_gpu_cb = bool(torch.cuda.is_available())
    cat_kw: dict[str, Any] = dict(
        iterations=1400,
        depth=8,
        learning_rate=0.055,
        l2_leaf_reg=8.0,
        random_seed=seed,
        task_type="GPU" if use_gpu_cb else "CPU",
        verbose=False,
    )
    if use_gpu_cb:
        cat_kw["gpu_ram_part"] = 0.55

    oof_lgb = np.empty(len(df_tr), dtype=np.float64)
    oof_cat = np.empty(len(df_tr), dtype=np.float64)
    te_lgb = np.zeros(len(df_te), dtype=np.float64)
    te_cat = np.zeros(len(df_te), dtype=np.float64)

    for f in range(5):
        va = folds == f
        tr = ~va
        m1 = lgb.LGBMRegressor(**lgb_kw)
        m1.fit(X_tr[tr], res_tr[tr])
        oof_lgb[va] = m1.predict(X_tr[va])
        te_lgb += m1.predict(X_te) / 5.0

        m2 = CatBoostRegressor(**cat_kw)
        m2.fit(X_tr[tr], res_tr[tr])
        oof_cat[va] = m2.predict(X_tr[va])
        te_cat += m2.predict(X_te) / 5.0

    # Exact OOF OLS non-negative blend weights (zero overfitting!)
    A = np.column_stack([oof_lgb, oof_cat])
    w, _, _, _ = np.linalg.lstsq(A, res_tr, rcond=None)
    w = np.clip(w, 0.0, 1.2)
    oof_blend = w[0] * oof_lgb + w[1] * oof_cat
    te_blend = w[0] * te_lgb + w[1] * te_cat
    oof_r2 = float(1.0 - np.var(res_tr - oof_blend) / max(np.var(res_tr), 1e-12))
    r2_lgb = float(1.0 - np.var(res_tr - oof_lgb) / max(np.var(res_tr), 1e-12))
    r2_cat = float(1.0 - np.var(res_tr - oof_cat) / max(np.var(res_tr), 1e-12))
    stats = {
        "w_lgb": round(float(w[0]), 4),
        "w_cat": round(float(w[1]), 4),
        "oof_r2_lgb_pct": round(100.0 * r2_lgb, 2),
        "oof_r2_cat_pct": round(100.0 * r2_cat, 2),
        "oof_r2_blend_pct": round(100.0 * oof_r2, 2),
        "spatial_block_cv": spatial_block_cv,
    }
    return oof_blend, te_blend, stats


def _eval_fair_lgbm_v4(
    df: "pd.DataFrame",
    tr_mask: "np.ndarray",
    eval_masks: list[tuple[str, "np.ndarray"]],
    *,
    seed: int = 20261212,
) -> dict[str, Any]:
    """100% Fair Apples-to-Apples Pure LightGBM & TE-LightGBM retrained on identical enriched v4 features!"""
    import lightgbm as lgb
    import numpy as np
    import pandas as pd

    y_all = df["log_latest_net"].to_numpy(dtype=np.float64)
    X_all = _prepare_full_ml_v4(df)
    X_tr = X_all.loc[tr_mask].to_numpy(dtype=np.float32)
    y_tr = y_all[tr_mask]

    def _metrics(yt: np.ndarray, yp: np.ndarray) -> dict[str, Any]:
        err = yt - yp
        ape = np.abs(np.exp(yp) - np.exp(yt)) / np.exp(yt) * 100.0
        return {
            "n_test": int(len(yt)),
            "rmse_log": float(np.sqrt(np.mean(err ** 2))),
            "mae_log": float(np.mean(np.abs(err))),
            "mdape_pct": float(np.median(ape)),
            "r2": float(1.0 - np.var(err) / max(np.var(yt), 1e-12)),
        }

    lgb_kw = dict(
        n_estimators=1000,
        learning_rate=0.04,
        num_leaves=191,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
    )
    m_pure = lgb.LGBMRegressor(**lgb_kw)
    m_pure.fit(X_tr, y_tr)
    res_pure = {nm: _metrics(y_all[mm], m_pure.predict(X_all.loc[mm].to_numpy(dtype=np.float32))) for nm, mm in eval_masks}

    # OOF Target-Encoded LightGBM (building + line + unit smoothed OOF residual TE)
    b_tr = df.loc[tr_mask, "bldg_idx"].to_numpy(dtype=np.int64)
    l_tr = df.loc[tr_mask, "line_idx"].to_numpy(dtype=np.int64)
    u_tr = df.loc[tr_mask, "unit_idx"].to_numpy(dtype=np.int64)
    folds = (b_tr * 2654435761) % 5
    base_oof = np.empty(len(y_tr), dtype=np.float64)
    for f in range(5):
        va = folds == f
        mf = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.06, num_leaves=127, min_child_samples=60, n_jobs=-1, random_state=seed + f, verbose=-1)
        mf.fit(X_tr[~va], y_tr[~va])
        base_oof[va] = mf.predict(X_tr[va])
    r_oof = y_tr - base_oof

    # Smooth OOF target encodings strictly within training
    def _oof_te_col(ids_tr: np.ndarray, ids_all: np.ndarray, prior_k: float) -> tuple[np.ndarray, np.ndarray]:
        df_t = pd.DataFrame({"id": ids_tr, "r": r_oof})
        agg = df_t.groupby("id")["r"].agg(["sum", "count"])
        te_map = (agg["sum"] / (agg["count"] + prior_k)).to_dict()
        # LOO on train
        tot_s = df_t["id"].map(agg["sum"]).to_numpy(dtype=np.float64)
        tot_c = df_t["id"].map(agg["count"]).to_numpy(dtype=np.float64)
        tr_loo = ((tot_s - r_oof) / np.maximum(tot_c - 1.0 + prior_k, 1.0)).astype(np.float32)
        all_te = pd.Series(ids_all).map(te_map).fillna(0.0).to_numpy(dtype=np.float32)
        return tr_loo, all_te

    b_te_tr, b_te_all = _oof_te_col(b_tr, df["bldg_idx"].to_numpy(dtype=np.int64), 3.0)
    l_te_tr, l_te_all = _oof_te_col(l_tr, df["line_idx"].to_numpy(dtype=np.int64), 4.0)
    u_te_tr, u_te_all = _oof_te_col(u_tr, df["unit_idx"].to_numpy(dtype=np.int64), 2.0)

    X_tr_te = np.column_stack([X_tr, b_te_tr, l_te_tr, u_te_tr])
    m_te = lgb.LGBMRegressor(**lgb_kw)
    m_te.fit(X_tr_te, y_tr)
    res_te = {}
    for nm, mm in eval_masks:
        X_m = np.column_stack([X_all.loc[mm].to_numpy(dtype=np.float32), b_te_all[mm], l_te_all[mm], u_te_all[mm]])
        res_te[nm] = _metrics(y_all[mm], m_te.predict(X_m))

    return {"M5_fair_lgbm_pure_v4": res_pure, "M5_fair_lgbm_te_v4": res_te}


@app.function(image=image, gpu="H100", cpu=12, memory=98304, timeout=5400, volumes={"/vol": vol})
def run_m5_chain_gpu(chain_id: int, n_warmup: int = 200, n_samples: int = 350) -> dict[str, Any]:
    """Run ONE independent MCMC chain of M5a (PLUTO Capital + School Dist + Street Corridors + 16 SVC GPs + 3-Level SCM)."""
    import numpy as np

    from scm_nyc.models.collapsed_bayes_3level import Collapsed3LevelHierarchicalSCM, Sampler3LevelConfig
    from scm_nyc.models.design_v5 import fit_design_artifact_v5, transform_design_matrix_v5

    t0 = time.time()
    df = _load_v4()
    all_mask = np.ones(len(df), dtype=bool)
    art5 = fit_design_artifact_v5(df, all_mask)
    Z, H = transform_design_matrix_v5(df, art5, is_training=True)
    y = df["log_latest_net"].to_numpy(dtype=np.float64)
    b_idx = df["bldg_idx"].to_numpy(dtype=np.int64)
    l_idx = df["line_idx"].to_numpy(dtype=np.int64)
    u_idx = df["unit_idx"].to_numpy(dtype=np.int64)
    print(f"[M5a Chain {chain_id}] Built Z: N={len(df):,}, P={Z.shape[1]}, Q={H.shape[1]} in {time.time()-t0:.1f}s")

    scm = Collapsed3LevelHierarchicalSCM(
        Z, y, H, b_idx, l_idx, u_idx, art5.prior_groups, art5.col_names, art5.h_col_names, device="cuda"
    )
    cfg = Sampler3LevelConfig(n_warmup=n_warmup, n_samples=n_samples, n_chunks=40, print_every=50)
    res = scm.fit_chain(cfg, chain_id=chain_id)

    out_p = Path(f"/vol/outputs/m5_chain_{chain_id}.npz")
    np.savez_compressed(
        out_p,
        phi_draws=res["phi_draws"].astype(np.float32),
        gamma_draws=res["gamma_draws"].astype(np.float32),
        hyper_draws=res["hyper_draws"].astype(np.float32),
        alpha_b_mean=res["alpha_b_mean"].astype(np.float32),
        alpha_b_sd=res["alpha_b_sd"].astype(np.float32),
        alpha_l_mean=res["alpha_l_mean"].astype(np.float32),
        alpha_l_sd=res["alpha_l_sd"].astype(np.float32),
        alpha_u_mean=res["alpha_u_mean"].astype(np.float32),
        orig_bldg_ids=res["orig_bldg_ids"],
        orig_line_ids=res["orig_line_ids"],
        orig_unit_ids=res["orig_unit_ids"],
        col_names=np.array(art5.col_names),
        h_col_names=np.array(["gamma_0"] + art5.h_col_names),
        n_active_lines=np.array([res["n_active_lines"]]),
    )
    vol.commit()
    print(f"[M5a Chain {chain_id}] Saved {out_p} in {time.time()-t0:.1f}s")
    return {"chain_id": chain_id, "wall_sec": round(time.time() - t0, 1), "P": int(Z.shape[1])}


@app.function(image=image, cpu=16, memory=98304, timeout=2400, volumes={"/vol": vol})
def aggregate_m5_and_run_studies(n_chains: int = 4) -> dict[str, Any]:
    """Pool 4 M5a chains, compute Split-Rhat/ESS, exact 15-layer VD, 6 2D SVC Posterior Uncertainty Maps,
    AND run Frontier Studies 10–13 (Congestion Pricing, School Dist DiDisc, Good Cause Eviction,
    L-Train Cancellation, Unmasking alpha_b via HPD/311/Storefronts, & Dynamic Search Elasticity)!"""
    import numpy as np
    import pandas as pd

    from scm_nyc.causal.frontier_studies_v5 import run_all_frontier_studies_v5
    from scm_nyc.models.collapsed_bayes import compute_split_rhat_ess
    from scm_nyc.models.collapsed_bayes_3level import fit_spatial_nngp_kriging
    from scm_nyc.models.design import _matern32_basis
    from scm_nyc.models.design_v5 import fit_design_artifact_v5, transform_design_matrix_v5

    t0 = time.time()
    vol.reload()
    df = _load_v4()
    df_bldgs = pd.read_parquet("/vol/data/mbq_buildings_enriched.parquet")
    mn_mech = pd.read_parquet("/vol/data/mn_mechanisms_bldg.parquet")
    all_mask = np.ones(len(df), dtype=bool)
    art5 = fit_design_artifact_v5(df, all_mask)
    Z, H = transform_design_matrix_v5(df, art5, is_training=True)
    y = df["log_latest_net"].to_numpy(dtype=np.float64)
    b_idx = df["bldg_idx"].to_numpy(dtype=np.int64)
    l_idx = df["line_idx"].to_numpy(dtype=np.int64)
    u_idx = df["unit_idx"].to_numpy(dtype=np.int64)

    loaded = [np.load(f"/vol/outputs/m5_chain_{c}.npz", allow_pickle=True) for c in range(n_chains)]
    phi_chains = np.stack([z["phi_draws"].astype(np.float64) for z in loaded], axis=0)
    gam_chains = np.stack([z["gamma_draws"].astype(np.float64) for z in loaded], axis=0)
    hyp_chains = np.stack([z["hyper_draws"].astype(np.float64) for z in loaded], axis=0)

    rhat_phi, ess_phi = compute_split_rhat_ess(phi_chains)
    rhat_hyp, ess_hyp = compute_split_rhat_ess(hyp_chains[:, :, :8])

    phi_all = phi_chains.reshape(-1, Z.shape[1])
    hyp_all = hyp_chains.reshape(-1, hyp_chains.shape[2])

    ab_mean = np.mean([z["alpha_b_mean"].astype(np.float64) for z in loaded], axis=0)
    ab_sd = np.sqrt(np.mean([z["alpha_b_sd"].astype(np.float64) ** 2 for z in loaded], axis=0) + np.var([z["alpha_b_mean"].astype(np.float64) for z in loaded], axis=0))
    al_mean = np.mean([z["alpha_l_mean"].astype(np.float64) for z in loaded], axis=0)
    au_mean = np.mean([z["alpha_u_mean"].astype(np.float64) for z in loaded], axis=0)
    orig_b = loaded[0]["orig_bldg_ids"]
    orig_l = loaded[0]["orig_line_ids"]
    orig_u = loaded[0]["orig_unit_ids"]
    n_act_lines = int(loaded[0]["n_active_lines"][0])

    b_xy_map = df[["bldg_idx", "x_km", "y_km"]].drop_duplicates("bldg_idx").set_index("bldg_idx")
    krig = fit_spatial_nngp_kriging(b_xy_map.loc[orig_b][["x_km", "y_km"]].to_numpy(dtype=np.float64), ab_mean, ab_sd, n_neighbors=20, n_tune_sample=15000)

    phi_mean = phi_all.mean(axis=0).astype(np.float32)
    b_map = {int(bid): i for i, bid in enumerate(orig_b)}
    l_map = {int(lid): i for i, lid in enumerate(orig_l)}
    u_map = {int(uid): i for i, uid in enumerate(orig_u)}
    ab_row = ab_mean[[b_map[int(b)] for b in b_idx]]
    al_row = al_mean[[l_map[int(l)] for l in l_idx]]
    au_row = au_mean[[u_map[int(u)] for u in u_idx]]
    mu_fixed = (Z @ phi_mean).astype(np.float64)
    rstar_full = mu_fixed + ab_row + al_row + au_row
    eps_row = y - rstar_full

    layer_defs = [
        ("Macro & Temporal (Trend, Season, Policy, Tier×Time)", lambda nm, g: g in ("intercept_macro_breaks", "monthly_trend", "boro_bed_time", "bldg_tier_time", "seasonality")),
        ("Location, 4-Scale Spatial GP (Aniso), Precincts & Street Corridors", lambda nm, g: g in ("neighborhood_re", "spatial_gp_coarse", "spatial_gp_medium", "spatial_gp_micro", "spatial_gp_manhattan_grid_aniso", "police_precinct_re", "street_corridor_re", "school_district_main_re") or nm.startswith("urban_")),
        ("School District × Family (2BR+) Interaction Layer", lambda nm, g: g == "school_district_family_re"),
        ("Spatiotemporal 4-Era WFH & Gentrification Drift GP", lambda nm, g: g == "spatiotemporal_drift_gp"),
        ("Spatially-Varying Structural Slopes (16 SVC 2D GPs)", lambda nm, g: g.startswith("svc_gp__")),
        ("Building Capital, PLUTO Classes/Zoning/Geometry & Regulation", lambda nm, g: g in ("pluto_bldg_class_re", "pluto_zoning_re", "pluto_physical_capital_v5") or nm.startswith("bldg_") or nm.startswith("reg_")),
        ("Unit Physical Capital (Beds, Baths, Rooms, Sqft, Floor, Exposure)", lambda nm, g: nm.startswith("unit_") or nm.startswith("floor_")),
        ("Time-Varying Upgrades, Finishes & Lease Regimes", lambda nm, g: nm.startswith("tv_")),
        ("Hierarchical CATE Heterogeneity", lambda nm, g: g == "cate_heterogeneity"),
        ("Mundlak CRE Confounding Projections", lambda nm, g: nm.startswith("mundlak_")),
    ]
    y_c = y - y.mean()
    var_y = float(np.var(y))
    vd_layers = []
    assigned = np.zeros(Z.shape[1], dtype=bool)
    for lbl, fn in layer_defs:
        idxs = [i for i, nm in enumerate(art5.col_names) if (not assigned[i]) and fn(nm, art5.col_groups[nm])]
        assigned[idxs] = True
        comp = (Z[:, idxs] @ phi_mean[idxs]).astype(np.float64) if idxs else np.zeros(len(df))
        vd_layers.append({
            "layer": lbl, "n_cols": len(idxs),
            "sd_log": round(float(np.std(comp)), 4),
            "variance_share_pct": round(100.0 * float(np.mean((comp - comp.mean()) * y_c)) / var_y, 2),
        })
    for lbl, arr in [
        ("Unobserved Building Quality (α_b)", ab_row),
        ("Architectural Stack / Line Quality (α_ℓ)", al_row),
        ("Unobserved Unit Quality (α_u)", au_row),
        ("Asking-Price & Search Friction (ε_i)", eps_row),
    ]:
        vd_layers.append({
            "layer": lbl, "n_cols": 1,
            "sd_log": round(float(np.std(arr)), 4),
            "variance_share_pct": round(100.0 * float(np.mean((arr - arr.mean()) * y_c)) / var_y, 2),
        })

    # 6 2D NYC SVC Maps WITH FULL POSTERIOR UNCERTAINTY (mean, sd, prob_gt_0 across 350 thinned draws!)
    g = df_bldgs[["x_km", "y_km", "latitude", "longitude", "boro", "neighbourhood"]].copy()
    g["gx"] = np.round(g["x_km"] * 2.2) / 2.2
    g["gy"] = np.round(g["y_km"] * 2.2) / 2.2
    cells = g.groupby(["gx", "gy"], as_index=False).agg(
        lat=("latitude", "mean"), lon=("longitude", "mean"),
        n_bldgs=("boro", "size"),
        boro=("boro", lambda s: s.mode().iloc[0]),
        hood=("neighbourhood", lambda s: s.mode().iloc[0]),
    )
    cells = cells[cells["n_bldgs"] >= 5].reset_index(drop=True)
    cxy = cells[["gx", "gy"]].to_numpy(dtype=np.float32)
    art4 = art5.base_v4
    Phi_svc_c = _matern32_basis(cxy, art4.knots_svc, lengthscale=2.5, whitener=art4.whitener_svc).astype(np.float64)
    idx_map = {nm: i for i, nm in enumerate(art5.col_names)}
    K_svc = len(art4.knots_svc)
    draw_sub = phi_all[::4]  # 350 draws for crisp posterior SD & Pr(>0)
    is_bk_c = (cells["boro"].to_numpy() == "BK").astype(np.float64)[None, :]
    is_qn_c = (cells["boro"].to_numpy() == "QN").astype(np.float64)[None, :]

    def _svc_draws(prefix: str, base_key: str, bk_key: str | None = None, qn_key: str | None = None) -> np.ndarray:
        col_idxs = [idx_map[f"{prefix}_{k:02d}"] for k in range(K_svc)]
        W = draw_sub[:, col_idxs]  # (S, K)
        vals = W @ Phi_svc_c.T + draw_sub[:, idx_map[base_key]][:, None]  # (S, C)
        if bk_key and bk_key in idx_map:
            vals += draw_sub[:, idx_map[bk_key]][:, None] * is_bk_c
        if qn_key and qn_key in idx_map:
            vals += draw_sub[:, idx_map[qn_key]][:, None] * is_qn_c
        return vals

    d_doorman = _svc_draws("svc_doorman", "bldg_doorman_full", "cate_doorman__x_bk", "cate_doorman__x_qn")
    d_bed2 = _svc_draws("svc_bed2", "unit_bed_2", "unit_bed_2_x_bk", "unit_bed_2_x_qn")
    d_sqft = _svc_draws("svc_sqft", "unit_log_sqft_resid_wb", "cate_sqft__x_bk", "cate_sqft__x_qn")
    d_new_pre = _svc_draws("svc_newdev", "bldg_era_2015_plus", "bldg_era_2015p_x_bk", "bldg_era_2015p_x_qn") - (
        draw_sub[:, [idx_map[f"svc_prewar_{k:02d}"] for k in range(K_svc)]] @ Phi_svc_c.T
    )
    d_wd = _svc_draws("svc_laundry_wb", "tv_in_unit_laundry__within_bldg", "cate_wd__x_bk", "cate_wd__x_qn")
    d_fl10 = draw_sub[:, [idx_map[f"svc_high_floor10p_{k:02d}"] for k in range(K_svc)]] @ Phi_svc_c.T + draw_sub[:, idx_map["floor_el_11_15"]][:, None]

    for nm, arr, is_pct in [
        ("svc_doorman", d_doorman, True),
        ("svc_bed2", d_bed2, True),
        ("svc_sqft", d_sqft, False),
        ("svc_newdev_vs_prewar", d_new_pre, True),
        ("svc_laundry_wb", d_wd, True),
        ("svc_high_floor", d_fl10, True),
    ]:
        if is_pct:
            pct_a = (np.exp(arr) - 1.0) * 100.0
            cells[f"{nm}_pct"] = np.round(pct_a.mean(axis=0), 2)
            cells[f"{nm}_sd"] = np.round(pct_a.std(axis=0), 2)
            cells[f"{nm}_ppos"] = np.round(np.mean(arr > 0.0, axis=0), 3)
        else:
            cells[f"{nm}_elast"] = np.round(arr.mean(axis=0), 3)
            cells[f"{nm}_sd"] = np.round(arr.std(axis=0), 3)
            cells[f"{nm}_ppos"] = np.round(np.mean(arr > 0.0, axis=0), 3)

    causal_idxs = [i for i, nm in enumerate(art5.col_names) if art5.col_groups[nm] in ("causal_structural_effects", "cate_heterogeneity", "pluto_physical_capital_v5")]
    hyp_names = ["sigma_0", "tau_u", "tau_l", "tau_b", "nu_eps", "nu_u", "nu_l", "nu_b"]
    param_summary = {
        nm: {
            "group": art5.col_groups[nm],
            "mean": float(phi_all[:, i].mean()),
            "sd": float(phi_all[:, i].std()),
            "ci95_lo": float(np.quantile(phi_all[:, i], 0.025)),
            "ci95_hi": float(np.quantile(phi_all[:, i], 0.975)),
            "pct_mean": float((math.exp(float(phi_all[:, i].mean())) - 1.0) * 100.0),
            "rhat": float(rhat_phi[i]),
            "ess": float(ess_phi[i]),
        }
        for i, nm in enumerate(art5.col_names)
    }

    res_m5 = {
        "model": "M5a_pluto_svc16_aniso_3level_scm",
        "n_obs": int(len(df)),
        "n_bldgs": int(len(orig_b)),
        "n_active_arch_lines": n_act_lines,
        "n_units": int(len(orig_u)),
        "n_params_fixed_spatial_svc": int(Z.shape[1]),
        "total_hierarchical_params": int(Z.shape[1] + len(orig_b) + n_act_lines + len(orig_u)),
        "convergence": {
            "n_chains": n_chains,
            "total_post_draws": int(len(phi_all)),
            "max_rhat_causal_and_cate": float(np.max(rhat_phi[causal_idxs])),
            "max_rhat_all_phi": float(np.max(rhat_phi)),
            "p99_rhat_all_phi": float(np.quantile(rhat_phi, 0.99)),
            "min_ess_causal": float(np.min(ess_phi[causal_idxs])),
            "median_ess_causal": float(np.median(ess_phi[causal_idxs])),
        },
        "hyperparameters": {
            nm: {"mean": float(hyp_all[:, i].mean()), "sd": float(hyp_all[:, i].std()), "rhat": float(rhat_hyp[i]), "ess": float(ess_hyp[i])}
            for i, nm in enumerate(hyp_names)
        },
        "spatial_nngp_kriging_full": {
            "lengthscale_m": round(krig.lengthscale_km * 1000.0, 1),
            "lobo_spatial_r2_pct": round(100.0 * krig.lobo_r2, 2),
        },
        "variance_decomposition": {
            "total_log_rent_sd": float(np.std(y)),
            "r2_in_sample_fixed_plus_3level_re": float(1.0 - np.var(eps_row) / var_y),
            "r2_in_sample_fixed_only": float(1.0 - np.var(y - mu_fixed) / var_y),
            "layers": vd_layers,
        },
        "svc_spatial_maps": {
            "n_cells": int(len(cells)),
            "cells": cells.drop(columns=["gx", "gy"]).to_dict(orient="records"),
        },
        "parameters": param_summary,
        "wall_sec": round(time.time() - t0, 1),
    }

    Path("/vol/outputs/scm_M5_pluto_svc16_3level.json").write_text(json.dumps(res_m5, indent=2))
    keep_c = [i for i, nm in enumerate(art5.col_names) if art5.col_groups[nm] in ("intercept_macro_breaks", "causal_structural_effects", "cate_heterogeneity", "pluto_physical_capital_v5")]
    np.savez_compressed(
        "/vol/outputs/causal_draws_M5_pluto_svc16_3level.npz",
        col_names=np.array([art5.col_names[i] for i in keep_c]),
        draws=phi_all[:, keep_c].astype(np.float32),
        hyper_draws=hyp_all[:, :8].astype(np.float32),
    )

    # Run Frontier Studies 10–13 using M5a's EXACT posterior alpha_b & structural R*!
    bldg_alpha_map = {int(bid): float(val) for bid, val in zip(orig_b, ab_mean)}
    studies_v5 = run_all_frontier_studies_v5(df, mn_mech, bldg_alpha_map=bldg_alpha_map, rstar_log=rstar_full)
    Path("/vol/outputs/frontier_studies_v5.json").write_text(json.dumps(studies_v5, indent=2, default=float))
    vol.commit()

    print(f"[M5a Agg + Studies 10-13] DONE in {time.time()-t0:.1f}s | P={Z.shape[1]} | Fixed R²={100*res_m5['variance_decomposition']['r2_in_sample_fixed_only']:.2f}% | max_rhat={res_m5['convergence']['max_rhat_causal_and_cate']:.4f}")
    return {"status": "ok", "P": int(Z.shape[1]), "convergence": res_m5["convergence"], "fixed_r2": res_m5["variance_decomposition"]["r2_in_sample_fixed_only"]}


@app.function(image=image, gpu="H100", cpu=16, memory=98304, timeout=5400, volumes={"/vol": vol})
def run_m5_oos_split_gpu(exp_name: str, n_chains: int = 2, n_warmup: int = 180, n_samples: int = 220) -> dict[str, Any]:
    """Dedicated H100 evaluation of ONE holdout experiment (`expA`, `expB_oot2026`, or `expC_spatial`) for:
      1. M5a: Pure Joint Bayesian 3-Level SCM (PLUTO + School Dist + Street Corridors + 16 SVC + Aniso GP)
      2. M5b: Orthogonalized Static-Context + Multi-Scale Spatial-Peer Robinson 3-Level SCM
      3. M5_fair_lgbm_pure_v4 & M5_fair_lgbm_te_v4: Retrained Apples-to-Apples LightGBM on identical v4 panel!
    """
    import numpy as np

    from scm_nyc.modal_app_v3 import _rw2_forecast_2026_offsets
    from scm_nyc.models.collapsed_bayes_3level import (
        Collapsed3LevelHierarchicalSCM,
        Sampler3LevelConfig,
        evaluate_posterior_predictive_3level,
        fit_spatial_nngp_kriging,
    )
    from scm_nyc.models.design_v5 import fit_design_artifact_v5, transform_design_matrix_v5

    t0 = time.time()
    df = _load_v4()
    y_all = df["log_latest_net"].to_numpy(dtype=np.float64)
    b_all = df["bldg_idx"].to_numpy(dtype=np.int64)
    l_all = df["line_idx"].to_numpy(dtype=np.int64)
    u_all = df["unit_idx"].to_numpy(dtype=np.int64)
    xy_all = np.column_stack([df["x_km"].to_numpy(dtype=np.float64), df["y_km"].to_numpy(dtype=np.float64)])
    sh_line = df["has_shared_arch_line"].to_numpy(dtype=np.float32)

    if exp_name == "expA":
        m_oob = df["is_oob_lot"].to_numpy() == 1
        m_oou = df["is_oou_within_bldg"].to_numpy() == 1
        m_wuf = df["is_within_unit_future"].to_numpy() == 1
        tr_mask = ~(m_oob | m_oou | m_wuf)
        tr_lu = df.loc[tr_mask, ["line_idx", "unit_idx"]].drop_duplicates()
        l_cnts = tr_lu.groupby("line_idx").size()
        seen_active_lines = set(l_cnts[l_cnts >= 2].index.to_numpy())
        m_oou_sl = m_oou & df["line_idx"].isin(seen_active_lines).to_numpy()
        m_oou_ul = m_oou & (~df["line_idx"].isin(seen_active_lines).to_numpy())
        eval_masks = [
            ("oob_unseen_buildings", m_oob),
            ("oou_within_building", m_oou),
            ("oou_seen_arch_line", m_oou_sl),
            ("oou_unseen_arch_line", m_oou_ul),
            ("within_unit_future", m_wuf),
        ]
        is_oot = False
        sp_cv = False
    elif exp_name == "expB_oot2026":
        tr_mask = df["is_oot_2026"].to_numpy() == 0
        te_all = ~tr_mask
        seen_u = set(df.loc[tr_mask, "unit_idx"].unique())
        seen_b = set(df.loc[tr_mask, "bldg_idx"].unique())
        m_su = te_all & df["unit_idx"].isin(seen_u).to_numpy()
        m_sb = te_all & df["bldg_idx"].isin(seen_b).to_numpy() & (~m_su)
        m_ub = te_all & (~df["bldg_idx"].isin(seen_b).to_numpy())
        eval_masks = [("all_2026", te_all), ("2026_seen_unit", m_su), ("2026_seen_bldg_new_unit", m_sb), ("2026_unseen_bldg", m_ub)]
        is_oot = True
        sp_cv = False
    elif exp_name == "expC_spatial":
        te_sp = df["is_oob_spatial_block"].to_numpy() == 1
        tr_mask = ~te_sp
        eval_masks = [("oob_spatial_block", te_sp)]
        is_oot = False
        sp_cv = True
    else:
        raise ValueError(exp_name)

    print(f"[M5 OOS {exp_name}] Building design_v5 on N_train={int(tr_mask.sum()):,}...")
    art5 = fit_design_artifact_v5(df, tr_mask)
    df_tr = df.loc[tr_mask]
    Z_tr, H_tr = transform_design_matrix_v5(df_tr, art5, is_training=True)

    # ---- 1. Pure Bayesian M5a ----
    scm_a = Collapsed3LevelHierarchicalSCM(
        Z_tr, y_all[tr_mask], H_tr, b_all[tr_mask], l_all[tr_mask], u_all[tr_mask],
        art5.prior_groups, art5.col_names, art5.h_col_names, device="cuda"
    )
    cfg = Sampler3LevelConfig(n_warmup=n_warmup, n_samples=n_samples, n_chunks=40, print_every=100)
    ch_a = [scm_a.fit_chain(cfg, chain_id=c) for c in range(n_chains)]
    phi_a = np.concatenate([r["phi_draws"] for r in ch_a], axis=0)
    gam_a = np.concatenate([r["gamma_draws"] for r in ch_a], axis=0)
    hyp_a = np.concatenate([r["hyper_draws"] for r in ch_a], axis=0)
    ab_ma = np.mean([r["alpha_b_mean"] for r in ch_a], axis=0)
    ab_sa = np.sqrt(np.mean([r["alpha_b_sd"] ** 2 for r in ch_a], axis=0) + np.var([r["alpha_b_mean"] for r in ch_a], axis=0))
    al_ma = np.mean([r["alpha_l_mean"] for r in ch_a], axis=0)
    al_sa = np.sqrt(np.mean([r["alpha_l_sd"] ** 2 for r in ch_a], axis=0) + np.var([r["alpha_l_mean"] for r in ch_a], axis=0))
    al_act = ch_a[0]["alpha_l_active"]
    au_ma = np.mean([r["alpha_u_mean"] for r in ch_a], axis=0)
    au_sa = np.sqrt(np.mean([r["alpha_u_sd"] ** 2 for r in ch_a], axis=0) + np.var([r["alpha_u_mean"] for r in ch_a], axis=0))

    b_xy_tr = df_tr[["bldg_idx", "x_km", "y_km"]].drop_duplicates("bldg_idx").set_index("bldg_idx")
    krig_a = fit_spatial_nngp_kriging(b_xy_tr.loc[scm_a.orig_bldg_ids][["x_km", "y_km"]].to_numpy(dtype=np.float64), ab_ma, ab_sa, n_neighbors=20, n_tune_sample=12000)

    te_union = np.zeros(len(df), dtype=bool)
    for _, mm in eval_masks:
        te_union |= mm
    df_te_u = df.loc[te_union]
    Z_te_u, H_te_u = transform_design_matrix_v5(df_te_u, art5, is_training=False)
    u_pos_map = np.full(len(df), -1, dtype=np.int64)
    u_pos_map[te_union] = np.arange(int(te_union.sum()))

    out_a: dict[str, Any] = {}
    for sp_nm, sp_m in eval_masks:
        rel = u_pos_map[sp_m]
        draw_idxs = np.linspace(0, len(phi_a) - 1, min(180, len(phi_a)), dtype=int)
        extra_off = _rw2_forecast_2026_offsets(phi_a, art5.col_names, df.loc[sp_m, "month_idx"].to_numpy(dtype=np.int32), draw_idxs) if is_oot else None
        out_a[sp_nm] = evaluate_posterior_predictive_3level(
            Z_te_u[rel], H_te_u[rel], y_all[sp_m], b_all[sp_m], l_all[sp_m], u_all[sp_m],
            phi_draws=phi_a, gamma_draws=gam_a, hyper_draws=hyp_a,
            alpha_b_mean=ab_ma, alpha_b_sd=ab_sa, alpha_l_mean=al_ma, alpha_l_sd=al_sa, alpha_l_active=al_act,
            alpha_u_mean=au_ma, alpha_u_sd=au_sa,
            orig_bldg_ids=scm_a.orig_bldg_ids, orig_line_ids=scm_a.orig_line_ids, orig_unit_ids=scm_a.orig_unit_ids,
            xy_test=xy_all[sp_m], kriging_model=krig_a, has_shared_line_test=sh_line[sp_m],
            n_mc_draws=len(draw_idxs), extra_pred_offset_draws=extra_off,
        )
        print(f"  [M5a {exp_name} | {sp_nm:22s}] RMSE={out_a[sp_nm]['rmse_log']:.4f} MdAPE={out_a[sp_nm]['mdape_pct']:.2f}% R²={out_a[sp_nm]['r2']:.4f} ELPD={out_a[sp_nm]['elpd_mean']:+.4f} Cov95={100*out_a[sp_nm]['cov95']:.1f}%")

    # ---- 2. Orthogonalized Static-Context + Spatial-Peer Robinson 3-Level SCM (M5b) ----
    import gc, torch
    del scm_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[M5b {exp_name}] Building Static-Context + Multi-Scale Spatial-Peer 2-Family Robinson Residualizer (sp_cv={sp_cv})...")
    phi_a_mean = phi_a.mean(axis=0).astype(np.float32)
    mu_tr = (Z_tr @ phi_a_mean).astype(np.float64)
    oof_ctx_tr, oof_ctx_te_u, ctx_stats = _build_oof_robinson_v5(df_tr, y_all[tr_mask], df_te_u, mu_tr, spatial_block_cv=sp_cv)
    print(f"  [M5b {exp_name}] Robinson OOF stats: {ctx_stats}")

    scm_b = Collapsed3LevelHierarchicalSCM(
        Z_tr, y_all[tr_mask] - oof_ctx_tr, H_tr, b_all[tr_mask], l_all[tr_mask], u_all[tr_mask],
        art5.prior_groups, art5.col_names, art5.h_col_names, device="cuda"
    )
    ch_b = scm_b.fit_chain(Sampler3LevelConfig(n_warmup=150, n_samples=200, n_chunks=40, print_every=100), chain_id=7)
    krig_b = fit_spatial_nngp_kriging(
        b_xy_tr.loc[scm_b.orig_bldg_ids][["x_km", "y_km"]].to_numpy(dtype=np.float64),
        ch_b["alpha_b_mean"], ch_b["alpha_b_sd"], n_neighbors=20, n_tune_sample=12000,
    )

    out_b: dict[str, Any] = {"oof_context_stats": ctx_stats}
    for sp_nm, sp_m in eval_masks:
        rel = u_pos_map[sp_m]
        draw_idxs = np.linspace(0, len(ch_b["phi_draws"]) - 1, min(180, len(ch_b["phi_draws"])), dtype=int)
        extra_off = _rw2_forecast_2026_offsets(ch_b["phi_draws"], art5.col_names, df.loc[sp_m, "month_idx"].to_numpy(dtype=np.int32), draw_idxs) if is_oot else np.zeros((int(sp_m.sum()), len(draw_idxs)), dtype=np.float64)
        extra_off = extra_off + oof_ctx_te_u[rel, None]
        out_b[sp_nm] = evaluate_posterior_predictive_3level(
            Z_te_u[rel], H_te_u[rel], y_all[sp_m], b_all[sp_m], l_all[sp_m], u_all[sp_m],
            phi_draws=ch_b["phi_draws"], gamma_draws=ch_b["gamma_draws"], hyper_draws=ch_b["hyper_draws"],
            alpha_b_mean=ch_b["alpha_b_mean"], alpha_b_sd=ch_b["alpha_b_sd"],
            alpha_l_mean=ch_b["alpha_l_mean"], alpha_l_sd=ch_b["alpha_l_sd"], alpha_l_active=ch_b["alpha_l_active"],
            alpha_u_mean=ch_b["alpha_u_mean"], alpha_u_sd=ch_b["alpha_u_sd"],
            orig_bldg_ids=scm_b.orig_bldg_ids, orig_line_ids=scm_b.orig_line_ids, orig_unit_ids=scm_b.orig_unit_ids,
            xy_test=xy_all[sp_m], kriging_model=krig_b, has_shared_line_test=sh_line[sp_m],
            n_mc_draws=len(draw_idxs), extra_pred_offset_draws=extra_off,
        )
        print(f"  [M5b {exp_name} | {sp_nm:22s}] RMSE={out_b[sp_nm]['rmse_log']:.4f} MdAPE={out_b[sp_nm]['mdape_pct']:.2f}% R²={out_b[sp_nm]['r2']:.4f} ELPD={out_b[sp_nm]['elpd_mean']:+.4f} Cov95={100*out_b[sp_nm]['cov95']:.1f}%")

    # ---- 3. 100% Fair Apples-to-Apples Retrained LightGBM v4 Benchmark ----
    print(f"[Fair LGBM v4 {exp_name}] Retraining Pure & OOF-TE LightGBM on identical enriched v4 panel...")
    fair_lgbm = _eval_fair_lgbm_v4(df, tr_mask, eval_masks)
    for m_k, sp_dict in fair_lgbm.items():
        for sp_nm, met in sp_dict.items():
            print(f"  [{m_k:20s} | {sp_nm:22s}] RMSE={met['rmse_log']:.4f} MdAPE={met['mdape_pct']:.2f}% R²={met['r2']:.4f}")

    res = {
        "exp_name": exp_name,
        "M5a_pure_bayesian_pluto_svc16_3level": out_a,
        "M5b_orthogonal_spatial_robinson_3level": out_b,
        **fair_lgbm,
        "wall_sec": round(time.time() - t0, 1),
    }
    Path(f"/vol/outputs/oos_m5_{exp_name}.json").write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


@app.local_entrypoint()
def main() -> None:
    print("Launching 7 PARALLEL Iteration-5 Frontier H100 containers on Modal (4x Full M5a + 3x OOS M5a/M5b/Fair-LGBM)...")
    f_chains = [run_m5_chain_gpu.spawn(c) for c in range(4)]
    f_expA = run_m5_oos_split_gpu.spawn("expA")
    f_expB = run_m5_oos_split_gpu.spawn("expB_oot2026")
    f_expC = run_m5_oos_split_gpu.spawn("expC_spatial")

    chain_meta = [f.get() for f in f_chains]
    print("=== All 4 M5a H100 Chains DONE ===", chain_meta)
    agg = aggregate_m5_and_run_studies.remote(n_chains=4)
    print("=== M5a Full Aggregated + Studies 10-13 DONE ===", json.dumps(agg, indent=2))

    for nm, fut in [("ExpA", f_expA), ("ExpB OOT2026", f_expB), ("ExpC SpatialBlock", f_expC)]:
        r = fut.get()
        print(f"=== M5 OOS {nm} DONE ({r['wall_sec']}s) ===")
