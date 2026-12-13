"""Modal Massively Parallel Orchestration for Iteration-4 Frontier SCM (M4a SVC-Aniso + M4b Semi-Parametric).

Parallelizes across 8 containers simultaneously (~22 min wall time total!):
  - 4x H100-80GB: 4 independent MCMC chains of M4a (SVC-GP + Manhattan-Grid Anisotropic GP + 3-Level Collapsed SCM)
  - 3x H100-80GB: Dedicated Exp A (OOB/OOU/WUF), Exp B (OOT-2026), Exp C (28 Spatial Blocks) for BOTH M4a & M4b
  - 1x 32-core CPU: Fixed 3-Tier Cross-Fitted Panel-DML (Within-Unit + Within-Building with demeaned confounders)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "nyc-rent-scm-v4-svc-frontier"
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
    )
    .add_local_python_source("scm_nyc")
)


def _load_v3():
    from scm_nyc.modal_app_v3 import _load_clean_mbq_panel_v3

    return _load_clean_mbq_panel_v3("/vol/data/mbq_scm_panel_v3.parquet")


def _build_oof_robinson_context(
    df_tr: "pd.DataFrame",
    y_tr: "np.ndarray",
    df_te: "pd.DataFrame",
    mu_fixed_tr: "np.ndarray",
    mu_fixed_te: "np.ndarray",
    *,
    seed: int = 20261212,
) -> tuple["np.ndarray", "np.ndarray", dict[str, float]]:
    """5-Fold Building-Grouped Cross-Fitted LightGBM Residualizer on Fixed-Effect Residuals (Zero Leakage!).

    Learns residual nonlinear spatial x building x size interactions `r_i = y_i - Z_i phi_fixed`
    strictly via 5-fold building-grouped CV inside `train_mask`, producing strictly out-of-fold
    nonlinear context predictions for training rows (so Bayesian random effects & uncertainty
    never overfit!) and ensemble-averaged predictions for test rows.
    """
    import lightgbm as lgb
    import numpy as np

    from scm_nyc.causal.dml_and_ml_benchmark import _prepare_ml_frame

    X_tr = _prepare_ml_frame(df_tr).to_numpy(dtype=np.float32)
    X_te = _prepare_ml_frame(df_te).to_numpy(dtype=np.float32)
    res_tr = (y_tr - mu_fixed_tr).astype(np.float64)
    b_tr = df_tr["bldg_idx"].to_numpy(dtype=np.int64)
    folds = (b_tr * 2654435761) % 5

    lgb_kw = dict(
        n_estimators=550,
        learning_rate=0.045,
        num_leaves=127,
        min_child_samples=70,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=8.0,
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
    )

    oof_tr = np.empty(len(df_tr), dtype=np.float64)
    pred_te_sum = np.zeros(len(df_te), dtype=np.float64)
    for f in range(5):
        va = folds == f
        tr = ~va
        m = lgb.LGBMRegressor(**lgb_kw)
        m.fit(X_tr[tr], res_tr[tr])
        oof_tr[va] = m.predict(X_tr[va])
        pred_te_sum += m.predict(X_te) / 5.0

    # Shrink OOF gain strictly by OOF OLS slope alpha* so zero overfitting occurs
    alpha_oof = float(np.dot(oof_tr, res_tr) / max(np.dot(oof_tr, oof_tr), 1e-12))
    alpha_oof = float(np.clip(alpha_oof, 0.0, 1.0))
    oof_r2 = float(1.0 - np.var(res_tr - alpha_oof * oof_tr) / max(np.var(res_tr), 1e-12))
    stats = {"alpha_oof": round(alpha_oof, 4), "oof_residual_r2_pct": round(100.0 * oof_r2, 2)}
    return (alpha_oof * oof_tr).astype(np.float64), (alpha_oof * pred_te_sum).astype(np.float64), stats


@app.function(image=image, gpu="H100", cpu=12, memory=98304, timeout=5400, volumes={"/vol": vol})
def run_m4_chain_gpu(chain_id: int, n_warmup: int = 200, n_samples: int = 350) -> dict[str, Any]:
    """Run ONE independent MCMC chain of M4a (SVC-GP + Anisotropic Manhattan Grid GP + 3-Level SCM) on dedicated H100."""
    import numpy as np

    from scm_nyc.models.collapsed_bayes_3level import Collapsed3LevelHierarchicalSCM, Sampler3LevelConfig
    from scm_nyc.models.design_v4 import fit_design_artifact_v4, transform_design_matrix_v4

    t0 = time.time()
    df = _load_v3()
    all_mask = np.ones(len(df), dtype=bool)
    art4 = fit_design_artifact_v4(df, all_mask)
    Z, H = transform_design_matrix_v4(df, art4, is_training=True)
    y = df["log_latest_net"].to_numpy(dtype=np.float64)
    b_idx = df["bldg_idx"].to_numpy(dtype=np.int64)
    l_idx = df["line_idx"].to_numpy(dtype=np.int64)
    u_idx = df["unit_idx"].to_numpy(dtype=np.int64)
    print(f"[M4a Chain {chain_id}] Built Z: N={len(df):,}, P={Z.shape[1]}, Q={H.shape[1]} in {time.time()-t0:.1f}s")

    scm = Collapsed3LevelHierarchicalSCM(
        Z, y, H, b_idx, l_idx, u_idx, art4.prior_groups, art4.col_names, art4.h_col_names, device="cuda"
    )
    cfg = Sampler3LevelConfig(n_warmup=n_warmup, n_samples=n_samples, n_chunks=36, print_every=50)
    res = scm.fit_chain(cfg, chain_id=chain_id)

    out_p = Path(f"/vol/outputs/m4_chain_{chain_id}.npz")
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
        col_names=np.array(art4.col_names),
        h_col_names=np.array(["gamma_0"] + art4.h_col_names),
        n_active_lines=np.array([res["n_active_lines"]]),
    )
    vol.commit()
    print(f"[M4a Chain {chain_id}] Saved {out_p} in {time.time()-t0:.1f}s")
    return {"chain_id": chain_id, "wall_sec": round(time.time() - t0, 1), "P": int(Z.shape[1])}


@app.function(image=image, cpu=16, memory=98304, timeout=1800, volumes={"/vol": vol})
def aggregate_m4_full(n_chains: int = 4) -> dict[str, Any]:
    """Pool 4 parallel M4a chains, compute Split-Rhat/ESS, exact 14-layer VD, and 2D SVC maps across NYC."""
    import numpy as np
    import pandas as pd

    from scm_nyc.models.collapsed_bayes import compute_split_rhat_ess
    from scm_nyc.models.collapsed_bayes_3level import fit_spatial_nngp_kriging
    from scm_nyc.models.design import _matern32_basis
    from scm_nyc.models.design_v4 import fit_design_artifact_v4, transform_design_matrix_v4

    t0 = time.time()
    vol.reload()
    df = _load_v3()
    df_bldgs = pd.read_parquet("/vol/data/mbq_buildings_enriched.parquet")
    all_mask = np.ones(len(df), dtype=bool)
    art4 = fit_design_artifact_v4(df, all_mask)
    Z, H = transform_design_matrix_v4(df, art4, is_training=True)
    y = df["log_latest_net"].to_numpy(dtype=np.float64)
    b_idx = df["bldg_idx"].to_numpy(dtype=np.int64)
    l_idx = df["line_idx"].to_numpy(dtype=np.int64)
    u_idx = df["unit_idx"].to_numpy(dtype=np.int64)

    loaded = [np.load(f"/vol/outputs/m4_chain_{c}.npz", allow_pickle=True) for c in range(n_chains)]
    phi_chains = np.stack([z["phi_draws"].astype(np.float64) for z in loaded], axis=0)
    gam_chains = np.stack([z["gamma_draws"].astype(np.float64) for z in loaded], axis=0)
    hyp_chains = np.stack([z["hyper_draws"].astype(np.float64) for z in loaded], axis=0)

    rhat_phi, ess_phi = compute_split_rhat_ess(phi_chains)
    rhat_hyp, ess_hyp = compute_split_rhat_ess(hyp_chains[:, :, :8])
    rhat_gam, ess_gam = compute_split_rhat_ess(gam_chains)

    phi_all = phi_chains.reshape(-1, Z.shape[1])
    gam_all = gam_chains.reshape(-1, gam_chains.shape[2])
    hyp_all = hyp_chains.reshape(-1, hyp_chains.shape[2])

    ab_mean = np.mean([z["alpha_b_mean"].astype(np.float64) for z in loaded], axis=0)
    ab_sd = np.sqrt(np.mean([z["alpha_b_sd"].astype(np.float64) ** 2 for z in loaded], axis=0) + np.var([z["alpha_b_mean"].astype(np.float64) for z in loaded], axis=0))
    al_mean = np.mean([z["alpha_l_mean"].astype(np.float64) for z in loaded], axis=0)
    au_mean = np.mean([z["alpha_u_mean"].astype(np.float64) for z in loaded], axis=0)
    orig_b = loaded[0]["orig_bldg_ids"]
    orig_l = loaded[0]["orig_line_ids"]
    orig_u = loaded[0]["orig_unit_ids"]
    n_act_lines = int(loaded[0]["n_active_lines"][0])

    # Spatial NNGP Kriging diagnostics
    b_xy_map = df[["bldg_idx", "x_km", "y_km"]].drop_duplicates("bldg_idx").set_index("bldg_idx")
    krig = fit_spatial_nngp_kriging(b_xy_map.loc[orig_b][["x_km", "y_km"]].to_numpy(dtype=np.float64), ab_mean, ab_sd, n_neighbors=20, n_tune_sample=15000)

    # Exact DAG Variance Decomposition
    phi_mean = phi_all.mean(axis=0).astype(np.float32)
    b_map = {int(bid): i for i, bid in enumerate(orig_b)}
    l_map = {int(lid): i for i, lid in enumerate(orig_l)}
    u_map = {int(uid): i for i, uid in enumerate(orig_u)}
    ab_row = ab_mean[[b_map[int(b)] for b in b_idx]]
    al_row = al_mean[[l_map[int(l)] for l in l_idx]]
    au_row = au_mean[[u_map[int(u)] for u in u_idx]]
    mu_fixed = (Z @ phi_mean).astype(np.float64)
    eps_row = y - (mu_fixed + ab_row + al_row + au_row)

    layer_defs = [
        ("Macro & Temporal (Trend, Season, Policy, Tier×Time)", lambda nm, g: g in ("intercept_macro_breaks", "monthly_trend", "boro_bed_time", "bldg_tier_time", "seasonality")),
        ("Location & 4-Scale Spatial GP (incl. Manhattan-Grid Aniso)", lambda nm, g: g in ("neighborhood_re", "spatial_gp_coarse", "spatial_gp_medium", "spatial_gp_micro", "spatial_gp_manhattan_grid_aniso") or nm.startswith("urban_")),
        ("Spatiotemporal 4-Era WFH & Gentrification Drift GP", lambda nm, g: g == "spatiotemporal_drift_gp"),
        ("Spatially-Varying Structural Slopes (11 SVC 2D GPs)", lambda nm, g: g.startswith("svc_gp__")),
        ("Building Capital, Nonlinear Splines, Synergies & Regulation", lambda nm, g: nm.startswith("bldg_") or nm.startswith("reg_")),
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
        idxs = [i for i, nm in enumerate(art4.col_names) if (not assigned[i]) and fn(nm, art4.col_groups[nm])]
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

    # Extract 2D NYC Spatially-Varying Coefficient (SVC) Maps across populated ~450m cells!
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
    Phi_svc_c = _matern32_basis(cxy, art4.knots_svc, lengthscale=2.5, whitener=art4.whitener_svc)
    idx_map = {nm: i for i, nm in enumerate(art4.col_names)}
    K_svc = len(art4.knots_svc)

    def _eval_svc(prefix: str, base_key: str, bk_key: str | None = None, qn_key: str | None = None) -> np.ndarray:
        w = np.array([phi_mean[idx_map[f"{prefix}_{k:02d}"]] for k in range(K_svc)], dtype=np.float64)
        vals = Phi_svc_c @ w + float(phi_mean[idx_map[base_key]])
        if bk_key and bk_key in idx_map:
            vals += np.where(cells["boro"] == "BK", float(phi_mean[idx_map[bk_key]]), 0.0)
        if qn_key and qn_key in idx_map:
            vals += np.where(cells["boro"] == "QN", float(phi_mean[idx_map[qn_key]]), 0.0)
        return vals

    # New Dev 2015+ vs Pre-War (1920-45) spatial surface!
    svc_newdev_vs_prewar = _eval_svc("svc_newdev", "bldg_era_2015_plus", "bldg_era_2015p_x_bk", "bldg_era_2015p_x_qn") - (
        Phi_svc_c @ np.array([phi_mean[idx_map[f"svc_prewar_{k:02d}"]] for k in range(K_svc)], dtype=np.float64)
    )
    svc_bed2 = _eval_svc("svc_bed2", "unit_bed_2", "unit_bed_2_x_bk", "unit_bed_2_x_qn")
    svc_doorman = _eval_svc("svc_doorman", "bldg_doorman_full", "cate_doorman__x_bk", "cate_doorman__x_qn")
    svc_sqft = _eval_svc("svc_sqft", "unit_log_sqft_resid_wb", "cate_sqft__x_bk", "cate_sqft__x_qn")

    cells["svc_newdev_vs_prewar_pct"] = np.round((np.exp(svc_newdev_vs_prewar) - 1.0) * 100.0, 2)
    cells["svc_bed2_pct"] = np.round((np.exp(svc_bed2) - 1.0) * 100.0, 2)
    cells["svc_doorman_pct"] = np.round((np.exp(svc_doorman) - 1.0) * 100.0, 2)
    cells["svc_sqft_elast"] = np.round(svc_sqft, 3)

    causal_idxs = [i for i, nm in enumerate(art4.col_names) if art4.col_groups[nm] in ("causal_structural_effects", "cate_heterogeneity")]
    hyp_names = ["sigma_0", "tau_u", "tau_l", "tau_b", "nu_eps", "nu_u", "nu_l", "nu_b"]
    param_summary = {
        nm: {
            "group": art4.col_groups[nm],
            "mean": float(phi_all[:, i].mean()),
            "sd": float(phi_all[:, i].std()),
            "ci95_lo": float(np.quantile(phi_all[:, i], 0.025)),
            "ci95_hi": float(np.quantile(phi_all[:, i], 0.975)),
            "pct_mean": float((math.exp(float(phi_all[:, i].mean())) - 1.0) * 100.0),
            "rhat": float(rhat_phi[i]),
            "ess": float(ess_phi[i]),
        }
        for i, nm in enumerate(art4.col_names)
    }

    res = {
        "model": "M4a_svc_aniso_3level_scm",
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
            "cells": cells[["lat", "lon", "boro", "hood", "n_bldgs", "svc_newdev_vs_prewar_pct", "svc_bed2_pct", "svc_doorman_pct", "svc_sqft_elast"]].to_dict(orient="records"),
        },
        "parameters": param_summary,
        "wall_sec": round(time.time() - t0, 1),
    }

    Path("/vol/outputs/scm_M4_svc_aniso_3level.json").write_text(json.dumps(res, indent=2))
    keep_c = [i for i, nm in enumerate(art4.col_names) if art4.col_groups[nm] in ("intercept_macro_breaks", "causal_structural_effects", "cate_heterogeneity")]
    np.savez_compressed(
        "/vol/outputs/causal_draws_M4_svc_aniso_3level.npz",
        col_names=np.array([art4.col_names[i] for i in keep_c]),
        draws=phi_all[:, keep_c].astype(np.float32),
        hyper_draws=hyp_all[:, :8].astype(np.float32),
    )
    vol.commit()
    print(f"[M4a Agg] Done in {res['wall_sec']}s | P={Z.shape[1]} | Fixed R²={100*res['variance_decomposition']['r2_in_sample_fixed_only']:.2f}% | max_rhat={res['convergence']['max_rhat_causal_and_cate']:.4f}")
    return {"status": "ok", "P": int(Z.shape[1]), "convergence": res["convergence"], "fixed_r2": res["variance_decomposition"]["r2_in_sample_fixed_only"]}


@app.function(image=image, gpu="H100", cpu=16, memory=98304, timeout=5400, volumes={"/vol": vol})
def run_m4_oos_split_gpu(exp_name: str, n_chains: int = 2, n_warmup: int = 180, n_samples: int = 220) -> dict[str, Any]:
    """Dedicated H100 evaluation of ONE holdout experiment (`expA`, `expB_oot2026`, or `expC_spatial`)
    for BOTH Pure Bayesian M4a (SVC + Anisotropic GP) AND Semi-Parametric M4b (Robinson OOF Context + 3-Level SCM)!
    """
    import numpy as np

    from scm_nyc.models.collapsed_bayes_3level import (
        Collapsed3LevelHierarchicalSCM,
        Sampler3LevelConfig,
        evaluate_posterior_predictive_3level,
        fit_spatial_nngp_kriging,
    )
    from scm_nyc.models.design_v4 import fit_design_artifact_v4, transform_design_matrix_v4
    from scm_nyc.modal_app_v3 import _rw2_forecast_2026_offsets

    t0 = time.time()
    df = _load_v3()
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
        # Identify lines with >=2 training units for Seen-Line vs Unseen-Line OOU breakdown!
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
    elif exp_name == "expC_spatial":
        te_sp = df["is_oob_spatial_block"].to_numpy() == 1
        tr_mask = ~te_sp
        eval_masks = [("oob_spatial_block", te_sp)]
        is_oot = False
    else:
        raise ValueError(exp_name)

    print(f"[M4 OOS {exp_name}] Building design_v4 on N_train={int(tr_mask.sum()):,}...")
    art4 = fit_design_artifact_v4(df, tr_mask)
    df_tr = df.loc[tr_mask]
    Z_tr, H_tr = transform_design_matrix_v4(df_tr, art4, is_training=True)

    # ---- STAGE 1: Pure Joint Bayesian M4a (SVC + Anisotropic GP + 3-Level Collapsed SCM) ----
    scm_a = Collapsed3LevelHierarchicalSCM(
        Z_tr, y_all[tr_mask], H_tr, b_all[tr_mask], l_all[tr_mask], u_all[tr_mask],
        art4.prior_groups, art4.col_names, art4.h_col_names, device="cuda"
    )
    cfg = Sampler3LevelConfig(n_warmup=n_warmup, n_samples=n_samples, n_chunks=36, print_every=100)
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

    out_a: dict[str, Any] = {}
    te_union = np.zeros(len(df), dtype=bool)
    for _, mm in eval_masks:
        te_union |= mm
    df_te_u = df.loc[te_union]
    Z_te_u, H_te_u = transform_design_matrix_v4(df_te_u, art4, is_training=False)

    # Precompute union-relative slices for fast multi-split eval
    u_pos_map = np.full(len(df), -1, dtype=np.int64)
    u_pos_map[te_union] = np.arange(int(te_union.sum()))

    for sp_nm, sp_m in eval_masks:
        rel = u_pos_map[sp_m]
        draw_idxs = np.linspace(0, len(phi_a) - 1, min(180, len(phi_a)), dtype=int)
        extra_off = _rw2_forecast_2026_offsets(phi_a, art4.col_names, df.loc[sp_m, "month_idx"].to_numpy(dtype=np.int32), draw_idxs) if is_oot else None
        out_a[sp_nm] = evaluate_posterior_predictive_3level(
            Z_te_u[rel], H_te_u[rel], y_all[sp_m], b_all[sp_m], l_all[sp_m], u_all[sp_m],
            phi_draws=phi_a, gamma_draws=gam_a, hyper_draws=hyp_a,
            alpha_b_mean=ab_ma, alpha_b_sd=ab_sa, alpha_l_mean=al_ma, alpha_l_sd=al_sa, alpha_l_active=al_act,
            alpha_u_mean=au_ma, alpha_u_sd=au_sa,
            orig_bldg_ids=scm_a.orig_bldg_ids, orig_line_ids=scm_a.orig_line_ids, orig_unit_ids=scm_a.orig_unit_ids,
            xy_test=xy_all[sp_m], kriging_model=krig_a, has_shared_line_test=sh_line[sp_m],
            n_mc_draws=len(draw_idxs), extra_pred_offset_draws=extra_off,
        )
        print(f"  [M4a {exp_name} | {sp_nm:22s}] RMSE={out_a[sp_nm]['rmse_log']:.4f} MdAPE={out_a[sp_nm]['mdape_pct']:.2f}% R²={out_a[sp_nm]['r2']:.4f} ELPD={out_a[sp_nm]['elpd_mean']:+.4f} Cov95={100*out_a[sp_nm]['cov95']:.1f}%")

    # ---- STAGE 2: Semi-Parametric M4b (5-Fold Building-Grouped OOF Residualizer + Exact 3-Level Bayesian Calibration!) ----
    print(f"[M4b {exp_name}] Building 5-fold building-grouped OOF Robinson nonlinear residual surface...")
    phi_a_mean = phi_a.mean(axis=0).astype(np.float32)
    mu_tr = (Z_tr @ phi_a_mean).astype(np.float64)
    mu_te_u = (Z_te_u @ phi_a_mean).astype(np.float64)
    oof_ctx_tr, oof_ctx_te_u, ctx_stats = _build_oof_robinson_context(df_tr, y_all[tr_mask], df_te_u, mu_tr, mu_te_u)
    print(f"  [M4b {exp_name}] OOF nonlinear residual capture: {ctx_stats}")

    # Refit exact 3-level Bayesian REs + heavy tails + calibrated sigma on y_adj = y - oof_ctx (fast 1-chain 300 iters!)
    # Keeps exact 95% Student-t posterior calibration AND exact 3-level Building->Line->Unit abduction on top of the nonlinear context!
    scm_b = Collapsed3LevelHierarchicalSCM(
        Z_tr, y_all[tr_mask] - oof_ctx_tr, H_tr, b_all[tr_mask], l_all[tr_mask], u_all[tr_mask],
        art4.prior_groups, art4.col_names, art4.h_col_names, device="cuda"
    )
    ch_b = scm_b.fit_chain(Sampler3LevelConfig(n_warmup=150, n_samples=200, n_chunks=36, print_every=100), chain_id=7)
    krig_b = fit_spatial_nngp_kriging(
        b_xy_tr.loc[scm_b.orig_bldg_ids][["x_km", "y_km"]].to_numpy(dtype=np.float64),
        ch_b["alpha_b_mean"], ch_b["alpha_b_sd"], n_neighbors=20, n_tune_sample=12000,
    )

    out_b: dict[str, Any] = {"oof_context_stats": ctx_stats}
    for sp_nm, sp_m in eval_masks:
        rel = u_pos_map[sp_m]
        draw_idxs = np.linspace(0, len(ch_b["phi_draws"]) - 1, min(180, len(ch_b["phi_draws"])), dtype=int)
        extra_off = _rw2_forecast_2026_offsets(ch_b["phi_draws"], art4.col_names, df.loc[sp_m, "month_idx"].to_numpy(dtype=np.int32), draw_idxs) if is_oot else np.zeros((int(sp_m.sum()), len(draw_idxs)), dtype=np.float64)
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
        print(f"  [M4b {exp_name} | {sp_nm:22s}] RMSE={out_b[sp_nm]['rmse_log']:.4f} MdAPE={out_b[sp_nm]['mdape_pct']:.2f}% R²={out_b[sp_nm]['r2']:.4f} ELPD={out_b[sp_nm]['elpd_mean']:+.4f} Cov95={100*out_b[sp_nm]['cov95']:.1f}%")

    res = {
        "exp_name": exp_name,
        "M4a_pure_bayesian_svc_aniso_3level": out_a,
        "M4b_semiparametric_robinson_3level": out_b,
        "wall_sec": round(time.time() - t0, 1),
    }
    Path(f"/vol/outputs/oos_m4_{exp_name}.json").write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


@app.function(image=image, cpu=32, memory=98304, timeout=2400, volumes={"/vol": vol})
def run_panel_dml_v4_cpu() -> dict[str, Any]:
    from scm_nyc.causal.panel_dml_v4 import run_panel_dml_v4

    df = _load_v3()
    res = run_panel_dml_v4(df, n_subsample=500000)
    Path("/vol/outputs/panel_dml_v4.json").write_text(json.dumps(res, indent=2))
    vol.commit()
    return {"status": "ok", "elapsed_sec": res["elapsed_sec"]}


@app.local_entrypoint()
def main() -> None:
    print("Launching 8 PARALLEL Iteration-4 Frontier containers on Modal (7x H100 + 32-core CPU)...")
    f_chains = [run_m4_chain_gpu.spawn(c) for c in range(4)]
    f_expA = run_m4_oos_split_gpu.spawn("expA")
    f_expB = run_m4_oos_split_gpu.spawn("expB_oot2026")
    f_expC = run_m4_oos_split_gpu.spawn("expC_spatial")
    f_dml4 = run_panel_dml_v4_cpu.spawn()

    print("=== Panel-DML v4 (CPU) ===", f_dml4.get())
    chain_meta = [f.get() for f in f_chains]
    print("=== All 4 M4a H100 Chains DONE ===", chain_meta)
    agg = aggregate_m4_full.remote(n_chains=4)
    print("=== M4a Full Aggregated ===", json.dumps(agg, indent=2))

    for nm, fut in [("ExpA", f_expA), ("ExpB OOT2026", f_expB), ("ExpC SpatialBlock", f_expC)]:
        r = fut.get()
        print(f"=== M4 OOS {nm} DONE ({r['wall_sec']}s) ===")
