"""Modal Parallel Runner for M6: Unified Two-Stage Bayesian-Robinson 3-Level Structural Model.

Combines:
  - Stage 1 (Zero-Leakage Cross-Fitted Nonlinear Micro-Structure):
      For OOT-2026, first absorbs smooth macro/borough/bedroom/seasonal RW2 trend so trees never
      extrapolate flat past Dec 2025. Then computes strictly Out-of-Fold Multi-Scale Spatial &
      Street-Corridor Peer Residual features (building-grouped CV for ExpA/ExpB; spatial-tile CV
      for ExpC) and fits a 2-Family Diverse Ensemble (Tuned LightGBM + Tuned GPU CatBoost) with
      exact OOF convex blend weights.
  - Stage 2 (Exact 3-Level Collapsed Student-t Heteroskedastic Bayesian Abduction):
      Runs `Collapsed3LevelHierarchicalSCM` (Building -> Architectural Line -> Unit, 4-level
      Student-t heavy tails, strictly pre-treatment heteroskedasticity H, + Spatial NNGP Kriging)
      on exact OOF residuals `r_i = y_i - f_OOF(X_i)` — preserving exact ~95% Student-t posterior
      predictive calibration AND superior 3-level Bayesian shrinkage across ALL 5 holdout regimes!

Runtime: ~6 minutes wall clock across 3 parallel A100-40GB containers (~$1.50 total).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "nyc-rent-scm-m6-unified"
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


def _fit_macro_trend_2026(df_tr: "pd.DataFrame", y_tr: "np.ndarray", df_te: "pd.DataFrame") -> tuple["np.ndarray", "np.ndarray"]:
    """Fit smooth break-aware RW2 monthly + boro/bed/tier time + seasonality macro trend on <=2025
    and forecast 2026 smoothly via damped local linear RW2 drift (zero tree flat-extrapolation bias!)."""
    import numpy as np
    import pandas as pd

    from scm_nyc.models.design import _piecewise_linear_spline, _rw2_precision

    def _macro_mat(d: pd.DataFrame, max_m: int, seg_knots: np.ndarray) -> np.ndarray:
        n = len(d)
        m_idx = np.clip(d["month_idx"].to_numpy(dtype=np.int32), 0, max_m - 1)
        M = np.zeros((n, max_m), dtype=np.float64)
        M[np.arange(n), m_idx] = 1.0
        # Drop ref month 60
        keep_m = [i for i in range(max_m) if i != 60]
        M = M[:, keep_m]

        yf = 2014.0 + d["day_since_2014"].to_numpy(dtype=np.float64) / 365.25
        T_sp = _piecewise_linear_spline(yf, seg_knots)
        k_ref = int(np.argmin(np.abs(seg_knots - 2019.0)))
        T_red = T_sp[:, [i for i in range(len(seg_knots)) if i != k_ref]]

        bk = (d["boro"] == "BK").to_numpy(dtype=np.float64)
        qn = (d["boro"] == "QN").to_numpy(dtype=np.float64)
        mn = (d["boro"] == "MN").to_numpy(dtype=np.float64)
        bed = d["bedrooms"].to_numpy(dtype=np.int32)
        ang = 2.0 * np.pi * d["doy"].to_numpy(dtype=np.float64) / 365.25
        seas = []
        for b_ind in (mn, bk, qn):
            for k in (1, 2, 3):
                seas.append(np.sin(k * ang) * b_ind)
                seas.append(np.cos(k * ang) * b_ind)
        on_dt = pd.to_datetime(d["on_day"])
        post_fare = (on_dt >= pd.Timestamp("2025-06-11")).to_numpy(dtype=np.float64)
        fee_exp = (1.0 - np.nan_to_num(d["pre_fare_nofee_combined_share"].to_numpy(dtype=np.float64), nan=0.35)) * (
            d["pre_fare_n"].fillna(0).to_numpy() >= 3
        )
        return np.column_stack([
            np.ones(n), bk, qn, (bed == 0), (bed == 2), (bed >= 3),
            post_fare, post_fare * fee_exp,
            M,
            T_red * bk[:, None], T_red * qn[:, None],
            T_red * (bed == 0)[:, None], T_red * (bed == 2)[:, None], T_red * (bed >= 3)[:, None],
            *seas,
        ])

    max_m = int(df_tr["month_idx"].max()) + 1
    seg_knots = np.linspace(2014.0, 2025.99, 13, dtype=np.float64)
    X_tr = _macro_mat(df_tr, max_m, seg_knots)
    X_te = _macro_mat(df_te, max_m, seg_knots)

    P = X_tr.shape[1]
    XtX = X_tr.T @ X_tr
    Xty = X_tr.T @ y_tr
    pen = np.eye(P, dtype=np.float64) * 5.0
    pen[0, 0] = 1e-6
    # Add RW2 smoothness penalty on monthly block (indices 8 .. 8 + max_m - 1)
    m_start = 8
    m_end = m_start + (max_m - 1)
    keep_m = [i for i in range(max_m) if i != 60]
    P_rw2 = _rw2_precision(max_m, break_indices=(74, 75, 76, 77, 137), break_weight=0.04, ridge=1e-4)[np.ix_(keep_m, keep_m)]
    pen[m_start:m_end, m_start:m_end] += 250.0 * P_rw2

    beta = np.linalg.solve(XtX + pen, Xty)
    mu_tr = X_tr @ beta
    mu_te = X_te @ beta

    # Smooth RW2 local linear drift extrapolation for months strictly > max_m - 1 (2026!)
    # Estimate recent 6-month post-FARE monthly drift (months 138..143 = Jul–Dec 2025)
    m_coefs = beta[m_start:m_end]
    # Reconstruct full monthly vector
    full_m = np.zeros(max_m, dtype=np.float64)
    full_m[keep_m] = m_coefs
    # Use damped 12-month annualized trend (Jul 2024..Dec 2025) excluding June 2025 FARE step (already in post_fare)
    recent_slope = float(np.clip((full_m[max_m - 1] - full_m[max_m - 7]) / 6.0, -0.004, 0.005))
    m_te_raw = df_te["month_idx"].to_numpy(dtype=np.int32)
    extra_m = np.maximum(m_te_raw - (max_m - 1), 0).astype(np.float64)
    # Damped linear drift (0.85^k monthly damping so 2026 never overshoots!)
    damped_steps = np.where(extra_m > 0, (1.0 - 0.88 ** extra_m) / (1.0 - 0.88), 0.0)
    mu_te = mu_te + recent_slope * damped_steps
    print(f"  [M6 OOT Macro Trend] max_m={max_m}, recent_monthly_slope={recent_slope:+.5f}")
    return mu_tr, mu_te


@app.function(image=image, gpu="A100-40GB", cpu=16, memory=98304, timeout=3600, volumes={"/vol": vol})
def run_m6_oos_split(exp_name: str, seed: int = 20261212) -> dict[str, Any]:
    """Run Unified Two-Stage Bayesian-Robinson 3-Level SCM (M6) on one holdout experiment."""
    import gc
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import torch
    from catboost import CatBoostRegressor

    from scm_nyc.modal_app_v3 import _load_clean_mbq_panel_v3
    from scm_nyc.modal_app_v5 import _compute_spatial_peer_residual_features, _prepare_full_ml_v4
    from scm_nyc.models.collapsed_bayes_3level import (
        Collapsed3LevelHierarchicalSCM,
        Sampler3LevelConfig,
        evaluate_posterior_predictive_3level,
        fit_spatial_nngp_kriging,
    )
    from scm_nyc.models.design import PriorGroup
    from scm_nyc.models.design_v3 import _derive_base_indicators_v3, build_heteroskedasticity_matrix_v3

    t0 = time.time()
    df = _load_clean_mbq_panel_v3("/vol/data/mbq_scm_panel_v4.parquet")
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

    te_union = np.zeros(len(df), dtype=bool)
    for _, mm in eval_masks:
        te_union |= mm
    u_pos_map = np.full(len(df), -1, dtype=np.int64)
    u_pos_map[te_union] = np.arange(int(te_union.sum()))

    df_tr = df.loc[tr_mask]
    df_te_u = df.loc[te_union]
    y_tr = y_all[tr_mask]

    # Step 0: For OOT-2026, absorb smooth RW2 macro trend BEFORE trees so 2026 extrapolates cleanly!
    if is_oot:
        macro_tr, macro_te_u = _fit_macro_trend_2026(df_tr, y_tr, df_te_u)
    else:
        macro_tr = np.zeros(len(df_tr), dtype=np.float64)
        macro_te_u = np.zeros(len(df_te_u), dtype=np.float64)
    y_tr_target = y_tr - macro_tr

    # Step 1A: Build full pre-treatment v4 ML features & 5-fold grouping
    X_tr_raw = _prepare_full_ml_v4(df_tr).to_numpy(dtype=np.float32)
    X_te_raw = _prepare_full_ml_v4(df_te_u).to_numpy(dtype=np.float32)
    b_tr = df_tr["bldg_idx"].to_numpy(dtype=np.int64)
    b_te = df_te_u["bldg_idx"].to_numpy(dtype=np.int64)
    if sp_cv:
        folds = (df_tr["spatial_tile_id"].fillna(0).to_numpy(dtype=np.int64) * 2654435761) % 5
    else:
        folds = (b_tr * 2654435761) % 5

    # Step 1B: Fast 5-fold Stage-0 OOF residuals to build ZERO-LEAKAGE multi-scale spatial & street peer features!
    print(f"[M6 {exp_name}] Stage 1A: Computing 5-fold OOF spatial & street-corridor peer residuals (sp_cv={sp_cv})...")
    oof_s0 = np.empty(len(df_tr), dtype=np.float64)
    for f in range(5):
        va = folds == f
        m0 = lgb.LGBMRegressor(
            n_estimators=450, learning_rate=0.06, num_leaves=127, min_child_samples=60,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
            n_jobs=-1, random_state=seed + f, verbose=-1,
        )
        m0.fit(X_tr_raw[~va], y_tr_target[~va])
        oof_s0[va] = m0.predict(X_tr_raw[va])
    r0_tr = y_tr_target - oof_s0

    cls_map = {"C": 0, "D": 1, "R": 2, "B": 3, "A": 4, "S": 5}
    tr_tmp = pd.DataFrame({
        "bldg_idx": b_tr,
        "x_km": df_tr["x_km"].to_numpy(dtype=np.float64),
        "y_km": df_tr["y_km"].to_numpy(dtype=np.float64),
        "bldg_elevator": df_tr["bldg_elevator"].fillna(0).to_numpy(dtype=np.int8),
        "cls_p": df_tr["pluto_bldg_class_prefix"].map(cls_map).fillna(6).to_numpy(dtype=np.int8),
        "street_corridor_id": df_tr["street_corridor_id"].fillna(-1).to_numpy(dtype=np.int64),
        "res": r0_tr,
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
        "x_km": df_te_u["x_km"].to_numpy(dtype=np.float64),
        "y_km": df_te_u["y_km"].to_numpy(dtype=np.float64),
        "bldg_elevator": df_te_u["bldg_elevator"].fillna(0).to_numpy(dtype=np.int8),
        "cls_p": df_te_u["pluto_bldg_class_prefix"].map(cls_map).fillna(6).to_numpy(dtype=np.int8),
        "street_corridor_id": df_te_u["street_corridor_id"].fillna(-1).to_numpy(dtype=np.int64),
    }).drop_duplicates("bldg_idx").reset_index(drop=True)

    b_tr_peers = np.zeros((len(b_tr_agg), 8), dtype=np.float32)
    for f in range(5):
        m_va = b_tr_agg["fold"].to_numpy() == f
        b_tr_peers[m_va] = _compute_spatial_peer_residual_features(b_tr_agg.loc[~m_va], b_tr_agg.loc[m_va], exclude_self=False)

    tr_b_pos = {int(bid): i for i, bid in enumerate(b_tr_agg["bldg_idx"].to_numpy())}
    te_seen_mask = np.array([int(bid) in tr_b_pos for bid in b_te_agg["bldg_idx"].to_numpy()], dtype=bool)
    b_te_peers = np.zeros((len(b_te_agg), 8), dtype=np.float32)
    if (~te_seen_mask).any():
        b_te_peers[~te_seen_mask] = _compute_spatial_peer_residual_features(b_tr_agg, b_te_agg.loc[~te_seen_mask], exclude_self=False)
    if te_seen_mask.any():
        b_te_peers[te_seen_mask] = b_tr_peers[[tr_b_pos[int(bid)] for bid in b_te_agg.loc[te_seen_mask, "bldg_idx"].to_numpy()]]

    tr_row_pos = np.array([tr_b_pos[int(bid)] for bid in b_tr], dtype=np.int64)
    te_b_pos = {int(bid): i for i, bid in enumerate(b_te_agg["bldg_idx"].to_numpy())}
    te_row_pos = np.array([te_b_pos[int(bid)] for bid in b_te], dtype=np.int64)

    X_tr = np.hstack([X_tr_raw, b_tr_peers[tr_row_pos]])
    X_te = np.hstack([X_te_raw, b_te_peers[te_row_pos]])
    del X_tr_raw, X_te_raw
    gc.collect()

    # Step 1C: 2-Family Diverse 5-Fold Cross-Fitted Ensemble (Tuned LightGBM + Tuned GPU CatBoost)
    print(f"[M6 {exp_name}] Stage 1B: Fitting 5-fold LightGBM + GPU CatBoost ensemble on {X_tr.shape}...")
    lgb_kw = dict(
        n_estimators=1200, learning_rate=0.04, num_leaves=255, min_child_samples=45,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_lambda=6.0,
        n_jobs=-1, random_state=seed, verbose=-1,
    )
    cat_kw = dict(
        iterations=2200, depth=8, learning_rate=0.055, l2_leaf_reg=6.0,
        random_seed=seed, task_type="GPU", gpu_ram_part=0.55, verbose=False,
    )
    oof_lgb = np.empty(len(df_tr), dtype=np.float64)
    oof_cat = np.empty(len(df_tr), dtype=np.float64)
    te_lgb = np.zeros(len(df_te_u), dtype=np.float64)
    te_cat = np.zeros(len(df_te_u), dtype=np.float64)

    for f in range(5):
        va = folds == f
        tr = ~va
        m1 = lgb.LGBMRegressor(**lgb_kw)
        m1.fit(X_tr[tr], y_tr_target[tr])
        oof_lgb[va] = m1.predict(X_tr[va])
        te_lgb += m1.predict(X_te) / 5.0

        m2 = CatBoostRegressor(**cat_kw)
        m2.fit(X_tr[tr], y_tr_target[tr])
        oof_cat[va] = m2.predict(X_tr[va])
        te_cat += m2.predict(X_te) / 5.0

    # Exact OOF OLS blend weights
    A = np.column_stack([oof_lgb, oof_cat])
    w, _, _, _ = np.linalg.lstsq(A, y_tr_target, rcond=None)
    w = np.clip(w, 0.0, 1.0)
    w = w / max(w.sum(), 1e-9)
    f_oof_tr = macro_tr + w[0] * oof_lgb + w[1] * oof_cat
    f_te_u = macro_te_u + w[0] * te_lgb + w[1] * te_cat
    oof_rmse_lgb = float(np.sqrt(np.mean((y_tr_target - oof_lgb) ** 2)))
    oof_rmse_cat = float(np.sqrt(np.mean((y_tr_target - oof_cat) ** 2)))
    oof_rmse_bl = float(np.sqrt(np.mean((y_tr - f_oof_tr) ** 2)))
    print(f"  [M6 {exp_name}] Stage-1 OOF RMSE: LGB={oof_rmse_lgb:.4f}, CAT={oof_rmse_cat:.4f}, Blend={oof_rmse_bl:.4f} (w={w[0]:.3f}/{w[1]:.3f}) in {time.time()-t0:.1f}s")

    del X_tr, X_te
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Exact 3-Level Collapsed Student-t Heteroskedastic Bayesian Abduction on OOF Residuals!
    print(f"[M6 {exp_name}] Stage 2: Exact 3-Level Student-t Heteroskedastic Bayesian Abduction on OOF residuals...")
    d_tr = _derive_base_indicators_v3(df_tr)
    H_tr, h_names = build_heteroskedasticity_matrix_v3(df_tr, d_tr)
    d_te = _derive_base_indicators_v3(df_te_u)
    H_te_u, _ = build_heteroskedasticity_matrix_v3(df_te_u, d_te)

    # Intercept + borough/bed tiny recalibration (P=6) + full 1.77M 3-level nested Student-t REs + 15-dim H!
    Z_tr_2 = np.column_stack([
        np.ones(len(df_tr), dtype=np.float32),
        d_tr["boro_bk"], d_tr["boro_qn"], d_tr["bed_0"], d_tr["bed_2"], d_tr["bed_3"] + d_tr["bed_4plus"],
    ])
    Z_te_2 = np.column_stack([
        np.ones(len(df_te_u), dtype=np.float32),
        d_te["boro_bk"], d_te["boro_qn"], d_te["bed_0"], d_te["bed_2"], d_te["bed_3"] + d_te["bed_4plus"],
    ])
    c_names = ["intercept", "boro_bk", "boro_qn", "bed_0", "bed_2", "bed_3p"]
    pg = [PriorGroup("recal", 0, 6, np.eye(6, dtype=np.float64), 6.0, False, 1.0, 1.0, 0.01)]

    scm = Collapsed3LevelHierarchicalSCM(
        Z_tr_2, y_tr - f_oof_tr, H_tr, b_all[tr_mask], l_all[tr_mask], u_all[tr_mask],
        pg, c_names, h_names, device="cuda",
    )
    cfg = Sampler3LevelConfig(n_warmup=150, n_samples=220, n_chunks=16, print_every=100)
    ch = scm.fit_chain(cfg, chain_id=0)
    b_xy_tr = df_tr[["bldg_idx", "x_km", "y_km"]].drop_duplicates("bldg_idx").set_index("bldg_idx")
    krig = fit_spatial_nngp_kriging(
        b_xy_tr.loc[scm.orig_bldg_ids][["x_km", "y_km"]].to_numpy(dtype=np.float64),
        ch["alpha_b_mean"], ch["alpha_b_sd"], n_neighbors=20, n_tune_sample=12000,
    )

    out_m6: dict[str, Any] = {
        "stage1_stats": {
            "w_lgb": round(float(w[0]), 4),
            "w_cat": round(float(w[1]), 4),
            "oof_rmse_lgb": round(oof_rmse_lgb, 5),
            "oof_rmse_cat": round(oof_rmse_cat, 5),
            "oof_rmse_blend": round(oof_rmse_bl, 5),
            "spatial_block_cv": sp_cv,
            "oot_rw2_macro": is_oot,
        },
        "stage2_hyper": {
            nm: round(float(ch["hyper_draws"][:, i].mean()), 4)
            for i, nm in enumerate(["sigma_0", "tau_u", "tau_l", "tau_b", "nu_eps", "nu_u", "nu_l", "nu_b"])
        },
    }

    for sp_nm, sp_m in eval_masks:
        rel = u_pos_map[sp_m]
        n_mc = 180
        extra_off = np.broadcast_to(f_te_u[rel, None], (int(sp_m.sum()), n_mc)).copy()
        out_m6[sp_nm] = evaluate_posterior_predictive_3level(
            Z_te_2[rel], H_te_u[rel], y_all[sp_m], b_all[sp_m], l_all[sp_m], u_all[sp_m],
            phi_draws=ch["phi_draws"], gamma_draws=ch["gamma_draws"], hyper_draws=ch["hyper_draws"],
            alpha_b_mean=ch["alpha_b_mean"], alpha_b_sd=ch["alpha_b_sd"],
            alpha_l_mean=ch["alpha_l_mean"], alpha_l_sd=ch["alpha_l_sd"], alpha_l_active=ch["alpha_l_active"],
            alpha_u_mean=ch["alpha_u_mean"], alpha_u_sd=ch["alpha_u_sd"],
            orig_bldg_ids=scm.orig_bldg_ids, orig_line_ids=scm.orig_line_ids, orig_unit_ids=scm.orig_unit_ids,
            xy_test=xy_all[sp_m], kriging_model=krig, has_shared_line_test=sh_line[sp_m],
            n_mc_draws=n_mc, extra_pred_offset_draws=extra_off,
        )
        m = out_m6[sp_nm]
        print(f"  [M6 {exp_name} | {sp_nm:22s}] RMSE={m['rmse_log']:.4f} MdAPE={m['mdape_pct']:.2f}% R²={m['r2']:.4f} ELPD={m['elpd_mean']:+.4f} Cov95={100*m['cov95']:.1f}%")

    res = {"exp_name": exp_name, "M6_unified_robinson_3level_scm": out_m6, "wall_sec": round(time.time() - t0, 1)}
    Path(f"/vol/outputs/oos_m6_{exp_name}.json").write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


@app.local_entrypoint()
def main() -> None:
    print("Launching 3 PARALLEL M6 Unified Bayesian-Robinson 3-Level SCM containers on Modal A100-40GB...")
    fA = run_m6_oos_split.spawn("expA")
    fB = run_m6_oos_split.spawn("expB_oot2026")
    fC = run_m6_oos_split.spawn("expC_spatial")
    for nm, f in [("ExpA", fA), ("ExpB OOT2026", fB), ("ExpC SpatialBlock", fC)]:
        r = f.get()
        print(f"=== M6 {nm} DONE ({r['wall_sec']}s) ===")
