"""Modal Parallel Runner for Iteration 6:
  - M7: Dynamic Temporal-Decay 3-Level Bayesian-Robinson SCM across 3 parallel A100-40GB containers
        (Stage 1 Cold-Start M6 + Stage 2 Exact 3-Level Student-t Bayesian Abduction & Causal Temporal-Decay
        Unit/Building States + Stage 3 Regime-Aware LightGBM+CatBoost Refiner + Exact Student-t Calibration)
  - Frontier Studies 14–16 on a parallel 16-core CPU container (Dynamic Unit Quality ACF & Gut-Renovation
        Half-Life, Manhattan HousingDB Local New-Supply Shock, HSTPA 2019 Rent-Stab Spillover,
        and Second Ave Subway Phase 2 East Harlem Prospective Counterfactual Simulator)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "nyc-rent-scm-m7-final"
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


def _compute_causal_entity_states(
    df_tr: "pd.DataFrame",
    r_tr: "np.ndarray",
    df_te: "pd.DataFrame",
) -> tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    """Compute strictly zero-leakage 3-level entity & causal temporal-decay residual states!

    Returns (E_tr, E_te, te_seen_bldg_mask) where E has 9 columns:
      0: b_res_shrunk         (LOO on train; full-train on test; 0 if unseen bldg)
      1: log1p_b_n            (log1p(n_bldg_obs); 0 if unseen)
      2: l_res_shrunk         (LOO/train arch-line residual net of bldg; 0 if singleton/unseen)
      3: u_res_shrunk         (LOO/train unit residual net of bldg+line; 0 if unseen)
      4: log1p_u_n            (log1p(n_unit_obs); 0 if unseen)
      5: u_last_res_causal    (strictly most recent prior training residual of unit u with day < day_i!)
      6: log1p_days_since_u   (log1p(day_i - day_prev), 8.5 if no prior listing)
      7: b_recent_2yr_causal  (exponentially time-decayed building residual, half-life=2yr, strictly day < day_i)
      8: u_has_prior          (1 if unit has prior training listing else 0)
    """
    import numpy as np
    import pandas as pd

    n_tr, n_te = len(df_tr), len(df_te)
    b_tr = df_tr["bldg_idx"].to_numpy(dtype=np.int64)
    l_tr = df_tr["line_idx"].to_numpy(dtype=np.int64)
    u_tr = df_tr["unit_idx"].to_numpy(dtype=np.int64)
    d_tr = df_tr["day_since_2014"].to_numpy(dtype=np.float64)
    sh_tr = df_tr["has_shared_arch_line"].to_numpy(dtype=np.int8)

    b_te = df_te["bldg_idx"].to_numpy(dtype=np.int64)
    l_te = df_te["line_idx"].to_numpy(dtype=np.int64)
    u_te = df_te["unit_idx"].to_numpy(dtype=np.int64)
    d_te = df_te["day_since_2014"].to_numpy(dtype=np.float64)
    sh_te = df_te["has_shared_arch_line"].to_numpy(dtype=np.int8)

    # 1. Exact LOO / full-train 3-level nested shrunk residuals (Building -> Active Arch Line -> Unit)
    df_b = pd.DataFrame({"id": b_tr, "r": r_tr})
    b_agg = df_b.groupby("id")["r"].agg(["sum", "count"])
    b_sum_map = b_agg["sum"].to_dict()
    b_cnt_map = b_agg["count"].to_dict()

    b_s_tr = df_b["id"].map(b_agg["sum"]).to_numpy(dtype=np.float64)
    b_c_tr = df_b["id"].map(b_agg["count"]).to_numpy(dtype=np.float64)
    b_res_tr = np.where(b_c_tr > 1, (b_s_tr - r_tr) / (b_c_tr - 1.0 + 3.0), 0.0)
    b_n_tr = np.log1p(np.maximum(b_c_tr - 1.0, 0.0))

    b_s_te = pd.Series(b_te).map(b_sum_map).fillna(0.0).to_numpy(dtype=np.float64)
    b_c_te = pd.Series(b_te).map(b_cnt_map).fillna(0.0).to_numpy(dtype=np.float64)
    b_res_te = np.where(b_c_te > 0, b_s_te / (b_c_te + 3.0), 0.0)
    b_n_te = np.log1p(b_c_te)
    te_seen_bldg = b_c_te > 0

    # Active architectural line residuals net of building
    r_net_b = r_tr - np.where(b_c_tr > 0, b_s_tr / (b_c_tr + 3.0), 0.0)
    df_l = pd.DataFrame({"id": l_tr, "r": r_net_b, "sh": sh_tr})
    df_l_act = df_l[df_l["sh"] == 1]
    l_agg = df_l_act.groupby("id")["r"].agg(["sum", "count"])
    l_sum_map = l_agg["sum"].to_dict()
    l_cnt_map = l_agg["count"].to_dict()

    l_s_tr = pd.Series(l_tr).map(l_sum_map).fillna(0.0).to_numpy(dtype=np.float64)
    l_c_tr = pd.Series(l_tr).map(l_cnt_map).fillna(0.0).to_numpy(dtype=np.float64)
    l_res_tr = np.where((sh_tr == 1) & (l_c_tr > 1), (l_s_tr - r_net_b) / (l_c_tr - 1.0 + 3.0), 0.0)
    l_s_te = pd.Series(l_te).map(l_sum_map).fillna(0.0).to_numpy(dtype=np.float64)
    l_c_te = pd.Series(l_te).map(l_cnt_map).fillna(0.0).to_numpy(dtype=np.float64)
    l_res_te = np.where((sh_te == 1) & (l_c_te > 0), l_s_te / (l_c_te + 3.0), 0.0)

    # Unit residuals net of building + line
    r_net_bl = r_net_b - np.where((sh_tr == 1) & (l_c_tr > 0), l_s_tr / (l_c_tr + 3.0), 0.0)
    df_u = pd.DataFrame({"id": u_tr, "r": r_net_bl})
    u_agg = df_u.groupby("id")["r"].agg(["sum", "count"])
    u_sum_map = u_agg["sum"].to_dict()
    u_cnt_map = u_agg["count"].to_dict()

    u_s_tr = df_u["id"].map(u_agg["sum"]).to_numpy(dtype=np.float64)
    u_c_tr = df_u["id"].map(u_agg["count"]).to_numpy(dtype=np.float64)
    u_res_tr = np.where(u_c_tr > 1, (u_s_tr - r_net_bl) / (u_c_tr - 1.0 + 1.5), 0.0)
    u_n_tr = np.log1p(np.maximum(u_c_tr - 1.0, 0.0))

    u_s_te = pd.Series(u_te).map(u_sum_map).fillna(0.0).to_numpy(dtype=np.float64)
    u_c_te = pd.Series(u_te).map(u_cnt_map).fillna(0.0).to_numpy(dtype=np.float64)
    u_res_te = np.where(u_c_te > 0, u_s_te / (u_c_te + 1.5), 0.0)
    u_n_te = np.log1p(u_c_te)

    # 2. STRICTLY CAUSAL Temporal-Decay Unit Lag (u_last_res_causal, log1p_days_since_u)
    # Sort training rows by (unit_idx, day_since_2014) -> vectorized O(N log N)!
    ord_u = np.lexsort((d_tr, u_tr))
    u_sorted = u_tr[ord_u]
    d_sorted = d_tr[ord_u]
    r_sorted = r_tr[ord_u]

    u_last_tr = np.zeros(n_tr, dtype=np.float64)
    u_gap_tr = np.full(n_tr, 8.5, dtype=np.float64)
    u_has_tr = np.zeros(n_tr, dtype=np.float64)
    same_prev = np.zeros(n_tr, dtype=bool)
    same_prev[1:] = (u_sorted[1:] == u_sorted[:-1]) & (d_sorted[1:] > d_sorted[:-1])
    u_last_tr[ord_u[same_prev]] = r_sorted[:-1][same_prev[1:]]
    u_gap_tr[ord_u[same_prev]] = np.log1p(np.maximum(d_sorted[1:][same_prev[1:]] - d_sorted[:-1][same_prev[1:]], 1.0))
    u_has_tr[ord_u[same_prev]] = 1.0

    # For test rows: find strictly most recent training observation of the same unit with day < day_te!
    # Since almost all test unit listings are strictly after train listings, build (u -> last (day, res))
    # and handle rare mid-history test rows cleanly via searchsorted!
    u_uniq, u_starts, u_counts = np.unique(u_sorted, return_index=True, return_counts=True)
    u_span = {int(uid): (int(st), int(st + cnt)) for uid, st, cnt in zip(u_uniq, u_starts, u_counts)}
    u_last_te = np.zeros(n_te, dtype=np.float64)
    u_gap_te = np.full(n_te, 8.5, dtype=np.float64)
    u_has_te = np.zeros(n_te, dtype=np.float64)
    for i in range(n_te):
        sp = u_span.get(int(u_te[i]))
        if sp is None:
            continue
        st, en = sp
        pos = int(np.searchsorted(d_sorted[st:en], d_te[i], side="left")) - 1
        if pos >= 0:
            u_last_te[i] = r_sorted[st + pos]
            u_gap_te[i] = math.log1p(max(d_te[i] - d_sorted[st + pos], 1.0))
            u_has_te[i] = 1.0

    # 3. Exponentially Time-Decayed Recent Building Residual (half-life = 2.0 years = 730.5 days, lambda = ln2/730.5)
    lam_b = math.log(2.0) / 730.5
    ord_b = np.lexsort((d_tr, b_tr))
    b_sorted = b_tr[ord_b]
    db_sorted = d_tr[ord_b]
    rb_sorted = r_tr[ord_b]

    b_rec_tr = np.zeros(n_tr, dtype=np.float64)
    b_cum_num = np.zeros(n_tr, dtype=np.float64)
    b_cum_den = np.zeros(n_tr, dtype=np.float64)
    # Fast O(N) causal exponential moving average per building
    cur_b = -1
    cur_num = 0.0
    cur_den = 0.0
    prev_day = 0.0
    for k in range(n_tr):
        bid = int(b_sorted[k])
        dk = db_sorted[k]
        rk = rb_sorted[k]
        if bid != cur_b:
            cur_b = bid
            cur_num = 0.0
            cur_den = 0.0
            prev_day = dk
        else:
            dt = max(dk - prev_day, 0.0)
            if dt > 0.0:
                dec = math.exp(-lam_b * dt)
                cur_num *= dec
                cur_den *= dec
                prev_day = dk
        if cur_den > 0.1:
            b_rec_tr[ord_b[k]] = cur_num / (cur_den + 2.5)
        cur_num += rk
        cur_den += 1.0
        b_cum_num[k] = cur_num
        b_cum_den[k] = cur_den

    # Exact O(log n_b) strictly causal lookup for every test row (d_tr < d_te[i])
    b_uniq, b_starts, b_counts = np.unique(b_sorted, return_index=True, return_counts=True)
    b_span = {int(bid): (int(st), int(st + cnt)) for bid, st, cnt in zip(b_uniq, b_starts, b_counts)}

    b_rec_te = np.zeros(n_te, dtype=np.float64)
    for i in range(n_te):
        sp = b_span.get(int(b_te[i]))
        if sp is None:
            continue
        st, en = sp
        pos = int(np.searchsorted(db_sorted[st:en], d_te[i], side="left")) - 1
        if pos >= 0:
            idx_k = st + pos
            dt = max(d_te[i] - db_sorted[idx_k], 0.0)
            dec = math.exp(-lam_b * dt)
            num = b_cum_num[idx_k] * dec
            den = b_cum_den[idx_k] * dec
            if den > 0.1:
                b_rec_te[i] = num / (den + 2.5)

    E_tr = np.column_stack([b_res_tr, b_n_tr, l_res_tr, u_res_tr, u_n_tr, u_last_tr, u_gap_tr, b_rec_tr, u_has_tr]).astype(np.float32)
    E_te = np.column_stack([b_res_te, b_n_te, l_res_te, u_res_te, u_n_te, u_last_te, u_gap_te, b_rec_te, u_has_te]).astype(np.float32)
    return E_tr, E_te, te_seen_bldg


def _fit_student_t_het_calibration(
    resid_oof: "np.ndarray",
    H_mat: "np.ndarray",
    seen_u_flag: "np.ndarray",
    seen_l_flag: "np.ndarray",
) -> tuple["np.ndarray", float]:
    """Fit exact heteroskedastic Student-t predictive scale & df on Stage-3 OOF residuals via L-BFGS MLE!"""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import gammaln

    # Design matrix for log(sigma_i): [1, seen_u, seen_l, H_mat]
    X_s = np.column_stack([np.ones(len(resid_oof)), seen_u_flag, seen_l_flag, H_mat]).astype(np.float64)
    P_s = X_s.shape[1]
    r = resid_oof.astype(np.float64)
    # Subsample 250k for instant exact MLE
    if len(r) > 250000:
        rng = np.random.default_rng(20261212)
        idx = rng.choice(len(r), size=250000, replace=False)
        X_s, r = X_s[idx], r[idx]

    def _nll(theta: np.ndarray) -> float:
        g = theta[:P_s]
        nu = 2.2 + math.exp(float(np.clip(theta[P_s], -4.0, 4.0)))
        log_s = np.clip(X_s @ g, -4.5, 0.5)
        s = np.exp(log_s)
        z2 = (r / s) ** 2
        c = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * math.log(nu * math.pi)
        ll = c - log_s - 0.5 * (nu + 1.0) * np.log1p(z2 / nu)
        return -float(np.mean(ll)) + 1e-4 * float(np.sum(g[1:] ** 2))

    x0 = np.zeros(P_s + 1, dtype=np.float64)
    x0[0] = math.log(max(float(np.std(r)) * 0.72, 0.03))
    x0[P_s] = math.log(2.5)
    opt = minimize(_nll, x0, method="BFGS", options={"maxiter": 80})
    g_hat = opt.x[:P_s]
    nu_hat = 2.2 + math.exp(float(np.clip(opt.x[P_s], -4.0, 4.0)))
    return g_hat, float(nu_hat)


def _eval_student_t_metrics(
    y_true: "np.ndarray",
    y_pred: "np.ndarray",
    sigma_i: "np.ndarray",
    nu: float,
) -> dict[str, Any]:
    import numpy as np
    from scipy.special import gammaln
    from scipy.stats import t as student_t

    err = y_true - y_pred
    ape = np.abs(np.exp(y_pred) - np.exp(y_true)) / np.exp(y_true) * 100.0
    c = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    elpd = c - np.log(sigma_i) - 0.5 * (nu + 1.0) * np.log1p(((err / sigma_i) ** 2) / nu)
    q80 = float(student_t.ppf(0.90, df=nu))
    q95 = float(student_t.ppf(0.975, df=nu))
    return {
        "n_test": int(len(y_true)),
        "rmse_log": float(np.sqrt(np.mean(err ** 2))),
        "mae_log": float(np.mean(np.abs(err))),
        "mdape_pct": float(np.median(ape)),
        "r2": float(1.0 - np.var(err) / max(np.var(y_true), 1e-12)),
        "elpd_mean": float(np.mean(elpd)),
        "cov80": float(np.mean(np.abs(err) <= q80 * sigma_i)),
        "cov95": float(np.mean(np.abs(err) <= q95 * sigma_i)),
    }


@app.function(image=image, gpu="A100-40GB", cpu=16, memory=98304, timeout=3600, volumes={"/vol": vol})
def run_m7_oos_split(exp_name: str, seed: int = 20261212) -> dict[str, Any]:
    """Run M7 Dynamic Temporal-Decay 3-Level Bayesian-Robinson SCM on one holdout experiment."""
    import gc
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import torch
    from catboost import CatBoostRegressor

    from scm_nyc.modal_app_m6 import _fit_macro_trend_2026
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
        is_oot, sp_cv = False, False
    elif exp_name == "expB_oot2026":
        tr_mask = df["is_oot_2026"].to_numpy() == 0
        te_all = ~tr_mask
        seen_u = set(df.loc[tr_mask, "unit_idx"].unique())
        seen_b = set(df.loc[tr_mask, "bldg_idx"].unique())
        m_su = te_all & df["unit_idx"].isin(seen_u).to_numpy()
        m_sb = te_all & df["bldg_idx"].isin(seen_b).to_numpy() & (~m_su)
        m_ub = te_all & (~df["bldg_idx"].isin(seen_b).to_numpy())
        eval_masks = [("all_2026", te_all), ("2026_seen_unit", m_su), ("2026_seen_bldg_new_unit", m_sb), ("2026_unseen_bldg", m_ub)]
        is_oot, sp_cv = True, False
    elif exp_name == "expC_spatial":
        te_sp = df["is_oob_spatial_block"].to_numpy() == 1
        tr_mask = ~te_sp
        eval_masks = [("oob_spatial_block", te_sp)]
        is_oot, sp_cv = False, True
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

    if is_oot:
        macro_tr, macro_te_u = _fit_macro_trend_2026(df_tr, y_tr, df_te_u)
    else:
        macro_tr = np.zeros(len(df_tr), dtype=np.float64)
        macro_te_u = np.zeros(len(df_te_u), dtype=np.float64)
    y_tr_target = y_tr - macro_tr

    # ---- STAGE 1: Zero-Leakage Cold-Start Multi-Scale Spatial-Peer + LightGBM/CatBoost Ensemble ----
    X_tr_raw = _prepare_full_ml_v4(df_tr).to_numpy(dtype=np.float32)
    X_te_raw = _prepare_full_ml_v4(df_te_u).to_numpy(dtype=np.float32)
    b_tr = df_tr["bldg_idx"].to_numpy(dtype=np.int64)
    b_te = df_te_u["bldg_idx"].to_numpy(dtype=np.int64)
    folds = (df_tr["spatial_tile_id"].fillna(0).to_numpy(dtype=np.int64) * 2654435761) % 5 if sp_cv else (b_tr * 2654435761) % 5

    print(f"[M7 {exp_name}] Stage 1: 5-fold OOF spatial peers + LightGBM/CatBoost cold-start ensemble...")
    oof_s0 = np.empty(len(df_tr), dtype=np.float64)
    for f in range(5):
        va = folds == f
        m0 = lgb.LGBMRegressor(n_estimators=450, learning_rate=0.06, num_leaves=127, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, random_state=seed + f, verbose=-1)
        m0.fit(X_tr_raw[~va], y_tr_target[~va])
        oof_s0[va] = m0.predict(X_tr_raw[va])
    r0_tr = y_tr_target - oof_s0

    cls_map = {"C": 0, "D": 1, "R": 2, "B": 3, "A": 4, "S": 5}
    tr_tmp = pd.DataFrame({
        "bldg_idx": b_tr, "x_km": df_tr["x_km"].to_numpy(dtype=np.float64), "y_km": df_tr["y_km"].to_numpy(dtype=np.float64),
        "bldg_elevator": df_tr["bldg_elevator"].fillna(0).to_numpy(dtype=np.int8),
        "cls_p": df_tr["pluto_bldg_class_prefix"].map(cls_map).fillna(6).to_numpy(dtype=np.int8),
        "street_corridor_id": df_tr["street_corridor_id"].fillna(-1).to_numpy(dtype=np.int64),
        "res": r0_tr, "fold": folds,
    })
    b_tr_agg = tr_tmp.groupby("bldg_idx", as_index=False).agg(
        x_km=("x_km", "first"), y_km=("y_km", "first"), bldg_elevator=("bldg_elevator", "first"),
        cls_p=("cls_p", "first"), street_corridor_id=("street_corridor_id", "first"),
        res_sum=("res", "sum"), n_obs=("res", "size"), fold=("fold", "first"),
    )
    b_tr_agg["res_shrunk"] = b_tr_agg["res_sum"] / (b_tr_agg["n_obs"] + 3.0)
    b_te_agg = pd.DataFrame({
        "bldg_idx": b_te, "x_km": df_te_u["x_km"].to_numpy(dtype=np.float64), "y_km": df_te_u["y_km"].to_numpy(dtype=np.float64),
        "bldg_elevator": df_te_u["bldg_elevator"].fillna(0).to_numpy(dtype=np.int8),
        "cls_p": df_te_u["pluto_bldg_class_prefix"].map(cls_map).fillna(6).to_numpy(dtype=np.int8),
        "street_corridor_id": df_te_u["street_corridor_id"].fillna(-1).to_numpy(dtype=np.int64),
    }).drop_duplicates("bldg_idx").reset_index(drop=True)

    b_tr_peers = np.zeros((len(b_tr_agg), 8), dtype=np.float32)
    for f in range(5):
        m_va = b_tr_agg["fold"].to_numpy() == f
        b_tr_peers[m_va] = _compute_spatial_peer_residual_features(b_tr_agg.loc[~m_va], b_tr_agg.loc[m_va], exclude_self=False)
    tr_b_pos = {int(bid): i for i, bid in enumerate(b_tr_agg["bldg_idx"].to_numpy())}
    te_seen_b_arr = np.array([int(bid) in tr_b_pos for bid in b_te_agg["bldg_idx"].to_numpy()], dtype=bool)
    b_te_peers = np.zeros((len(b_te_agg), 8), dtype=np.float32)
    if (~te_seen_b_arr).any():
        b_te_peers[~te_seen_b_arr] = _compute_spatial_peer_residual_features(b_tr_agg, b_te_agg.loc[~te_seen_b_arr], exclude_self=False)
    if te_seen_b_arr.any():
        b_te_peers[te_seen_b_arr] = b_tr_peers[[tr_b_pos[int(bid)] for bid in b_te_agg.loc[te_seen_b_arr, "bldg_idx"].to_numpy()]]

    tr_row_pos = np.array([tr_b_pos[int(bid)] for bid in b_tr], dtype=np.int64)
    te_b_pos = {int(bid): i for i, bid in enumerate(b_te_agg["bldg_idx"].to_numpy())}
    te_row_pos = np.array([te_b_pos[int(bid)] for bid in b_te], dtype=np.int64)

    X_tr = np.hstack([X_tr_raw, b_tr_peers[tr_row_pos]])
    X_te = np.hstack([X_te_raw, b_te_peers[te_row_pos]])

    lgb_kw = dict(n_estimators=1200, learning_rate=0.04, num_leaves=255, min_child_samples=45, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_lambda=6.0, n_jobs=-1, random_state=seed, verbose=-1)
    cat_kw = dict(iterations=2200, depth=8, learning_rate=0.055, l2_leaf_reg=6.0, random_seed=seed, task_type="GPU", gpu_ram_part=0.55, verbose=False)
    oof_lgb = np.empty(len(df_tr), dtype=np.float64)
    oof_cat = np.empty(len(df_tr), dtype=np.float64)
    te_lgb = np.zeros(len(df_te_u), dtype=np.float64)
    te_cat = np.zeros(len(df_te_u), dtype=np.float64)
    for f in range(5):
        va = folds == f
        m1 = lgb.LGBMRegressor(**lgb_kw)
        m1.fit(X_tr[~va], y_tr_target[~va])
        oof_lgb[va] = m1.predict(X_tr[va])
        te_lgb += m1.predict(X_te) / 5.0

        m2 = CatBoostRegressor(**cat_kw)
        m2.fit(X_tr[~va], y_tr_target[~va])
        oof_cat[va] = m2.predict(X_tr[va])
        te_cat += m2.predict(X_te) / 5.0

    w, _, _, _ = np.linalg.lstsq(np.column_stack([oof_lgb, oof_cat]), y_tr_target, rcond=None)
    w = np.clip(w, 0.0, 1.0)
    w = w / max(w.sum(), 1e-9)
    f_oof_tr = macro_tr + w[0] * oof_lgb + w[1] * oof_cat
    f_te_u = macro_te_u + w[0] * te_lgb + w[1] * te_cat
    r_tr = y_tr - f_oof_tr
    print(f"  [M7 {exp_name}] Stage-1 Cold-Start OOF RMSE={np.sqrt(np.mean(r_tr**2)):.4f} (w={w[0]:.3f}/{w[1]:.3f}) in {time.time()-t0:.1f}s")

    del X_tr, X_te
    gc.collect()
    torch.cuda.empty_cache()

    # ---- STAGE 2: Exact 3-Level Student-t Bayesian Abduction (for cold-start splits & exact NNGP kriging!) ----
    d_tr = _derive_base_indicators_v3(df_tr)
    H_tr, h_names = build_heteroskedasticity_matrix_v3(df_tr, d_tr)
    d_te = _derive_base_indicators_v3(df_te_u)
    H_te_u, _ = build_heteroskedasticity_matrix_v3(df_te_u, d_te)

    Z_tr_2 = np.column_stack([np.ones(len(df_tr), dtype=np.float32), d_tr["boro_bk"], d_tr["boro_qn"], d_tr["bed_0"], d_tr["bed_2"], d_tr["bed_3"] + d_tr["bed_4plus"]])
    Z_te_2 = np.column_stack([np.ones(len(df_te_u), dtype=np.float32), d_te["boro_bk"], d_te["boro_qn"], d_te["bed_0"], d_te["bed_2"], d_te["bed_3"] + d_te["bed_4plus"]])
    c_names = ["intercept", "boro_bk", "boro_qn", "bed_0", "bed_2", "bed_3p"]
    pg = [PriorGroup("recal", 0, 6, np.eye(6, dtype=np.float64), 6.0, False, 1.0, 1.0, 0.01)]
    scm = Collapsed3LevelHierarchicalSCM(Z_tr_2, r_tr, H_tr, b_all[tr_mask], l_all[tr_mask], u_all[tr_mask], pg, c_names, h_names, device="cuda")
    ch = scm.fit_chain(Sampler3LevelConfig(n_warmup=150, n_samples=220, n_chunks=16, print_every=120), chain_id=0)
    b_xy_tr = df_tr[["bldg_idx", "x_km", "y_km"]].drop_duplicates("bldg_idx").set_index("bldg_idx")
    krig = fit_spatial_nngp_kriging(b_xy_tr.loc[scm.orig_bldg_ids][["x_km", "y_km"]].to_numpy(dtype=np.float64), ch["alpha_b_mean"], ch["alpha_b_sd"], n_neighbors=20, n_tune_sample=12000)

    # For purely cold-start experiments (expC_spatial), return Stage-2 exact 3-level Bayesian + NNGP directly!
    if exp_name == "expC_spatial":
        sp_nm, sp_m = eval_masks[0]
        rel = u_pos_map[sp_m]
        extra_off = np.broadcast_to(f_te_u[rel, None], (int(sp_m.sum()), 180)).copy()
        met_sp = evaluate_posterior_predictive_3level(
            Z_te_2[rel], H_te_u[rel], y_all[sp_m], b_all[sp_m], l_all[sp_m], u_all[sp_m],
            phi_draws=ch["phi_draws"], gamma_draws=ch["gamma_draws"], hyper_draws=ch["hyper_draws"],
            alpha_b_mean=ch["alpha_b_mean"], alpha_b_sd=ch["alpha_b_sd"],
            alpha_l_mean=ch["alpha_l_mean"], alpha_l_sd=ch["alpha_l_sd"], alpha_l_active=ch["alpha_l_active"],
            alpha_u_mean=ch["alpha_u_mean"], alpha_u_sd=ch["alpha_u_sd"],
            orig_bldg_ids=scm.orig_bldg_ids, orig_line_ids=scm.orig_line_ids, orig_unit_ids=scm.orig_unit_ids,
            xy_test=xy_all[sp_m], kriging_model=krig, has_shared_line_test=sh_line[sp_m],
            n_mc_draws=180, extra_pred_offset_draws=extra_off,
        )
        res = {"exp_name": exp_name, "M7_dynamic_3level_robinson_scm": {sp_nm: met_sp}, "wall_sec": round(time.time() - t0, 1)}
        Path(f"/vol/outputs/oos_m7_{exp_name}.json").write_text(json.dumps(res, indent=2))
        vol.commit()
        print(f"  [M7 {exp_name} | {sp_nm}] RMSE={met_sp['rmse_log']:.4f} MdAPE={met_sp['mdape_pct']:.2f}% Cov95={100*met_sp['cov95']:.1f}%")
        return res

    # ---- STAGE 3 (For Seen-Building / Seen-Line / Seen-Unit Splits in ExpA & ExpB_oot2026!):
    # Causal Temporal-Decay 3-Level Entity State + Nonlinear Entity x Time Refiner + Exact Student-t Calibration ----
    del scm
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[M7 {exp_name}] Stage 3: Computing causal temporal-decay 3-level entity states & 5-fold refiner...")
    E_tr, E_te, te_seen_bldg = _compute_causal_entity_states(df_tr, r_tr, df_te_u)
    X3_tr = np.hstack([X_tr_raw, E_tr])
    X3_te = np.hstack([X_te_raw, E_te])
    del X_tr_raw, X_te_raw
    gc.collect()

    # 5-fold unit-grouped CV on rows with at least 1 other building obs (seen-building regime!)
    seen_tr = E_tr[:, 1] > 0.0
    u_folds = (df_tr["unit_idx"].to_numpy(dtype=np.int64) * 2654435761) % 5
    lgb3_kw = dict(n_estimators=1000, learning_rate=0.035, num_leaves=191, min_child_samples=55, subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_lambda=8.0, n_jobs=-1, random_state=seed + 77, verbose=-1)
    cat3_kw = dict(iterations=1800, depth=7, learning_rate=0.05, l2_leaf_reg=8.0, random_seed=seed + 77, task_type="GPU", gpu_ram_part=0.55, verbose=False)

    oof3_lgb = np.zeros(len(df_tr), dtype=np.float64)
    oof3_cat = np.zeros(len(df_tr), dtype=np.float64)
    te3_lgb = np.zeros(len(df_te_u), dtype=np.float64)
    te3_cat = np.zeros(len(df_te_u), dtype=np.float64)
    for f in range(5):
        va = (u_folds == f) & seen_tr
        tr = (u_folds != f) & seen_tr
        m1 = lgb.LGBMRegressor(**lgb3_kw)
        m1.fit(X3_tr[tr], r_tr[tr])
        oof3_lgb[va] = m1.predict(X3_tr[va])
        te3_lgb += m1.predict(X3_te) / 5.0

        m2 = CatBoostRegressor(**cat3_kw)
        m2.fit(X3_tr[tr], r_tr[tr])
        oof3_cat[va] = m2.predict(X3_tr[va])
        te3_cat += m2.predict(X3_te) / 5.0

    w3, _, _, _ = np.linalg.lstsq(np.column_stack([oof3_lgb[seen_tr], oof3_cat[seen_tr]]), r_tr[seen_tr], rcond=None)
    w3 = np.clip(w3, 0.0, 1.0)
    w3 = w3 / max(w3.sum(), 1e-9)
    delta_oof = w3[0] * oof3_lgb + w3[1] * oof3_cat
    delta_te = w3[0] * te3_lgb + w3[1] * te3_cat
    print(f"  [M7 {exp_name}] Stage-3 Seen-Entity OOF RMSE={np.sqrt(np.mean((r_tr[seen_tr] - delta_oof[seen_tr])**2)):.4f} (w3={w3[0]:.3f}/{w3[1]:.3f})")

    # Fit exact heteroskedastic Student-t scale & df calibration on Stage-3 OOF residuals!
    g_s3, nu_s3 = _fit_student_t_het_calibration(
        r_tr[seen_tr] - delta_oof[seen_tr],
        H_tr[seen_tr],
        (E_tr[seen_tr, 8] > 0.5).astype(np.float64),
        (np.abs(E_tr[seen_tr, 2]) > 1e-9).astype(np.float64),
    )
    print(f"  [M7 {exp_name}] Stage-3 Student-t calibration: nu={nu_s3:.2f}, sig0={math.exp(g_s3[0]):.4f}")

    # Assemble Regime-Aware M7 Predictions:
    #   - Unseen Buildings (cold-start): exact M6 Stage-1 + Stage-2 NNGP Kriging + exact Student-t predictive!
    #   - Seen Buildings / Seen Lines / Seen Units: Stage-1 + Stage-3 Temporal-Decay Fusion + Student-t calibration!
    out_m7: dict[str, Any] = {
        "stage3_stats": {"w3_lgb": round(float(w3[0]), 4), "w3_cat": round(float(w3[1]), 4), "nu_s3": round(nu_s3, 3)}
    }
    for sp_nm, sp_m in eval_masks:
        rel = u_pos_map[sp_m]
        is_pure_oob = (not te_seen_bldg[rel].any())
        if is_pure_oob:
            extra_off = np.broadcast_to(f_te_u[rel, None], (int(sp_m.sum()), 180)).copy()
            met = evaluate_posterior_predictive_3level(
                Z_te_2[rel], H_te_u[rel], y_all[sp_m], b_all[sp_m], l_all[sp_m], u_all[sp_m],
                phi_draws=ch["phi_draws"], gamma_draws=ch["gamma_draws"], hyper_draws=ch["hyper_draws"],
                alpha_b_mean=ch["alpha_b_mean"], alpha_b_sd=ch["alpha_b_sd"],
                alpha_l_mean=ch["alpha_l_mean"], alpha_l_sd=ch["alpha_l_sd"], alpha_l_active=ch["alpha_l_active"],
                alpha_u_mean=ch["alpha_u_mean"], alpha_u_sd=ch["alpha_u_sd"],
                orig_bldg_ids=ch["orig_bldg_ids"], orig_line_ids=ch["orig_line_ids"], orig_unit_ids=ch["orig_unit_ids"],
                xy_test=xy_all[sp_m], kriging_model=krig, has_shared_line_test=sh_line[sp_m],
                n_mc_draws=180, extra_pred_offset_draws=extra_off,
            )
        else:
            # Blend seen-building rows (Stage 3) and any unseen-building rows inside mixed splits like all_2026!
            sb_rel = te_seen_bldg[rel]
            y_pred = f_te_u[rel].copy()
            y_pred[sb_rel] += delta_te[rel][sb_rel]
            # For any unseen building rows inside a mixed split, add NNGP kriging mean!
            if (~sb_rel).any():
                from scm_nyc.models.collapsed_bayes_3level import predict_spatial_nngp_kriging
                km, _ = predict_spatial_nngp_kriging(krig, xy_all[sp_m][~sb_rel])
                y_pred[~sb_rel] += km
            X_s_te = np.column_stack([
                np.ones(len(rel)),
                (E_te[rel, 8] > 0.5).astype(np.float64),
                (np.abs(E_te[rel, 2]) > 1e-9).astype(np.float64),
                H_te_u[rel],
            ]).astype(np.float64)
            sig_te = np.exp(np.clip(X_s_te @ g_s3, -4.5, 0.5))
            # Inflate predictive scale cleanly for cold-start unseen buildings inside mixed splits
            if (~sb_rel).any():
                tau_b_m = float(ch["hyper_draws"][:, 3].mean())
                sig_te[~sb_rel] = np.sqrt(sig_te[~sb_rel] ** 2 + tau_b_m ** 2)
            # For OOT-2026, add macro forecast drift uncertainty (~0.015 log)
            if is_oot:
                sig_te = np.sqrt(sig_te ** 2 + 0.018 ** 2)
            met = _eval_student_t_metrics(y_all[sp_m], y_pred, sig_te, nu_s3)
        out_m7[sp_nm] = met
        print(f"  [M7 {exp_name} | {sp_nm:22s}] RMSE={met['rmse_log']:.4f} MdAPE={met['mdape_pct']:.2f}% R²={met['r2']:.4f} ELPD={met['elpd_mean']:+.4f} Cov95={100*met['cov95']:.1f}%")

    res = {"exp_name": exp_name, "M7_dynamic_3level_robinson_scm": out_m7, "wall_sec": round(time.time() - t0, 1)}
    Path(f"/vol/outputs/oos_m7_{exp_name}.json").write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


@app.function(image=image, cpu=16, memory=98304, timeout=1800, volumes={"/vol": vol})
def run_studies_v6_cpu() -> dict[str, Any]:
    """Run Frontier Causal Studies 14–16 using M5a's exact posterior draws & Manhattan HousingDB."""
    import numpy as np
    import pandas as pd

    from scm_nyc.causal.frontier_studies_v6 import run_all_frontier_studies_v6
    from scm_nyc.modal_app_v3 import _load_clean_mbq_panel_v3
    from scm_nyc.models.design_v5 import fit_design_artifact_v5, transform_design_matrix_v5

    vol.reload()
    df = _load_clean_mbq_panel_v3("/vol/data/mbq_scm_panel_v4.parquet")
    hdb = pd.read_parquet("/vol/data/housingdb.parquet")
    m5_json = json.load(open("/vol/outputs/scm_M5_pluto_svc16_3level.json"))

    # Reconstruct exact M5a mu_fixed and full R* from saved m5_chain_0..3.npz!
    all_mask = np.ones(len(df), dtype=bool)
    art5 = fit_design_artifact_v5(df, all_mask)
    Z, _ = transform_design_matrix_v5(df, art5, is_training=True)
    loaded = [np.load(f"/vol/outputs/m5_chain_{c}.npz", allow_pickle=True) for c in range(4)]
    phi_mean = np.mean([z["phi_draws"].mean(axis=0).astype(np.float64) for z in loaded], axis=0).astype(np.float32)
    ab_mean = np.mean([z["alpha_b_mean"].astype(np.float64) for z in loaded], axis=0)
    al_mean = np.mean([z["alpha_l_mean"].astype(np.float64) for z in loaded], axis=0)
    au_mean = np.mean([z["alpha_u_mean"].astype(np.float64) for z in loaded], axis=0)
    b_map = {int(bid): i for i, bid in enumerate(loaded[0]["orig_bldg_ids"])}
    l_map = {int(lid): i for i, lid in enumerate(loaded[0]["orig_line_ids"])}
    u_map = {int(uid): i for i, uid in enumerate(loaded[0]["orig_unit_ids"])}
    mu_fixed = (Z @ phi_mean).astype(np.float64)
    rstar = (
        mu_fixed
        + ab_mean[[b_map[int(b)] for b in df["bldg_idx"].to_numpy()]]
        + al_mean[[l_map[int(l)] for l in df["line_idx"].to_numpy()]]
        + au_mean[[u_map[int(u)] for u in df["unit_idx"].to_numpy()]]
    )

    res = run_all_frontier_studies_v6(df, hdb, m5_json, mu_fixed=mu_fixed, rstar_log=rstar)
    Path("/vol/outputs/frontier_studies_v6.json").write_text(json.dumps(res, indent=2, default=float))
    vol.commit()
    return {"status": "ok", "elapsed_sec": res["elapsed_sec"]}


@app.local_entrypoint()
def main() -> None:
    print("Launching Iteration 6 on Modal: 3x A100-40GB (M7 Dynamic 3L SCM) + 1x 16-core CPU (Studies 14–16)...")
    f_st6 = run_studies_v6_cpu.spawn()
    fA = run_m7_oos_split.spawn("expA")
    fB = run_m7_oos_split.spawn("expB_oot2026")
    fC = run_m7_oos_split.spawn("expC_spatial")

    print("=== Studies 14–16 DONE ===", f_st6.get())
    for nm, f in [("ExpA", fA), ("ExpB OOT2026", fB), ("ExpC SpatialBlock", fC)]:
        r = f.get()
        print(f"=== M7 {nm} DONE ({r['wall_sec']}s) ===")
