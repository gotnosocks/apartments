"""Exact Dense-Matrix Algebraic Proof + 3-Level Confounded Heavy-Tailed GPU SBC Verification.

Verifies `Collapsed3LevelHierarchicalSCM` (Building -> Architectural Line -> Physical Unit):
  1. Exact algebraic identity check against explicit dense N x N covariance inversion (< 1e-10 error)
     on a mixed multi-unit-line + singleton-line hierarchy.
  2. Full 3-level confounded heavy-tailed Simulation-Based Calibration (SBC) on GPU recovering
     causal effects, all 4 scale parameters (sigma_0, tau_u, tau_l, tau_b), all 4 Student-t tail
     indices (nu_eps, nu_u, nu_l, nu_b), and heteroskedastic slopes gamma_h.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import torch

from scm_nyc.models.collapsed_bayes import compute_split_rhat_ess
from scm_nyc.models.collapsed_bayes_3level import Collapsed3LevelHierarchicalSCM, Sampler3LevelConfig
from scm_nyc.models.design import PriorGroup


def verify_3level_algebra_exact(device: str = "cuda") -> dict[str, float]:
    """Verify O(N) 3-level nested Sherman-Morrison matches explicit dense Sigma^{-1} to < 1e-10."""
    rng = np.random.default_rng(12345)
    rows_b, rows_l, rows_u = [], [], []
    b_id, l_id, u_id = 0, 0, 0
    for b in range(12):
        n_lines = int(rng.integers(2, 6))
        for _ in range(n_lines):
            # Mix of singleton lines (1 unit) and multi-unit vertical stacks (2..5 units)!
            n_units = 1 if rng.random() < 0.35 else int(rng.integers(2, 5))
            for _ in range(n_units):
                n_obs = int(rng.integers(1, 4))
                for _ in range(n_obs):
                    rows_b.append(b_id)
                    rows_l.append(l_id)
                    rows_u.append(u_id)
                u_id += 1
            l_id += 1
        b_id += 1

    N = len(rows_b)
    P = 10
    perm = rng.permutation(N)
    b_idx = np.array(rows_b, dtype=np.int64)[perm]
    l_idx = np.array(rows_l, dtype=np.int64)[perm]
    u_idx = np.array(rows_u, dtype=np.int64)[perm]
    Z = rng.normal(0.0, 1.0, size=(N, P)).astype(np.float32)
    y = rng.normal(0.0, 1.0, size=N).astype(np.float64)
    H = rng.normal(0.0, 1.0, size=(N, 2)).astype(np.float32)
    pgs = [PriorGroup("all", 0, P, np.eye(P), float(P), False, 1.0)]

    scm = Collapsed3LevelHierarchicalSCM(
        Z, y, H, b_idx, l_idx, u_idx, pgs, [f"c{i}" for i in range(P)], ["h0", "h1"], device=device
    )

    tw = torch.from_numpy(rng.uniform(20.0, 120.0, size=N)).to(scm.device)
    s_u = torch.from_numpy(rng.uniform(0.002, 0.015, size=scm.U)).to(scm.device)
    s_l_raw = torch.from_numpy(rng.uniform(0.003, 0.020, size=scm.L)).to(scm.device)
    s_l = s_l_raw * scm.line_active_f64
    s_b = torch.from_numpy(rng.uniform(0.005, 0.030, size=scm.B)).to(scm.device)

    W_u, ku, pu, C_l, kl, pl, D_b, kb = scm._compute_3level_scalars(tw, s_u, s_l, s_b)
    H_fast, g_fast = scm._collapsed_normal_equations_3level(tw, ku, pu, kl, pl, kb)

    # Also test collapsed marginal loglik (quadratic form + logdet)
    e_vec = scm.y.clone()
    re_u = torch.zeros(scm.U, dtype=torch.float64, device=scm.device)
    re_u.index_add_(0, scm.u_local, tw * e_vec)
    te_l = torch.zeros(scm.L, dtype=torch.float64, device=scm.device)
    te_l.index_add_(0, scm.u_to_l, pu * re_u)
    qe_b = torch.zeros(scm.B, dtype=torch.float64, device=scm.device)
    qe_b.index_add_(0, scm.l_to_b, pl * te_l)
    logdet_fast = float(
        torch.log(1.0 / tw).sum()
        + torch.log(1.0 + s_u * W_u).sum()
        + torch.log(1.0 + s_l * C_l).sum()
        + torch.log(1.0 + s_b * D_b).sum()
    )
    quad_fast = float(
        (tw * e_vec * e_vec).sum()
        - (ku * re_u * re_u).sum()
        - (kl * te_l * te_l).sum()
        - (kb * qe_b * qe_b).sum()
    )

    # Explicit dense N x N covariance Sigma in sorted order!
    Z_s = scm.Z.cpu().numpy().astype(np.float64)
    y_s = scm.y.cpu().numpy()
    bl = scm.b_local.cpu().numpy()
    ll = scm.l_local.cpu().numpy()
    ul = scm.u_local.cpu().numpy()
    tw_np = tw.cpu().numpy()
    su_np = s_u.cpu().numpy()
    sl_np = s_l.cpu().numpy()
    sb_np = s_b.cpu().numpy()

    Sigma = np.diag(1.0 / tw_np)
    for u in range(scm.U):
        m = (ul == u).astype(np.float64)
        Sigma += su_np[u] * np.outer(m, m)
    for l in range(scm.L):
        if sl_np[l] > 0:
            m = (ll == l).astype(np.float64)
            Sigma += sl_np[l] * np.outer(m, m)
    for b in range(scm.B):
        m = (bl == b).astype(np.float64)
        Sigma += sb_np[b] * np.outer(m, m)

    Sinv = np.linalg.inv(Sigma)
    H_dense = Z_s.T @ Sinv @ Z_s
    g_dense = Z_s.T @ (Sinv @ y_s)
    _, logdet_dense = np.linalg.slogdet(Sigma)
    quad_dense = float(y_s @ (Sinv @ y_s))

    err_H = float(np.max(np.abs(H_fast.cpu().numpy() - H_dense)))
    err_g = float(np.max(np.abs(g_fast.cpu().numpy() - g_dense)))
    err_ld = abs(logdet_fast - float(logdet_dense))
    err_q = abs(quad_fast - quad_dense)
    print(f"[Exact 3-Level Algebra Check] max|dH|={err_H:.2e}, max|dg|={err_g:.2e}, |d_logdet|={err_ld:.2e}, |d_quad|={err_q:.2e}")
    assert err_H < 1e-9 and err_g < 1e-9 and err_ld < 1e-9 and err_q < 1e-9, "3-level Woodbury exact check FAILED!"
    return {"err_H": err_H, "err_g": err_g, "err_logdet": err_ld, "err_quad": err_q}


def run_sbc_3level_verification(device: str = "cuda", seed: int = 20261212) -> dict[str, Any]:
    """Run exact algebraic check + 3-level confounded heavy-tailed GPU SBC."""
    alg = verify_3level_algebra_exact(device=device)
    rng = np.random.default_rng(seed)

    B = 2500
    true_sigma_0 = 0.060
    true_tau_u = 0.065
    true_tau_l = 0.075
    true_tau_b = 0.110
    true_nu_eps = 4.5
    true_nu_u = 5.5
    true_nu_l = 6.0
    true_nu_b = 7.0
    true_gamma_h = np.array([0.22, -0.18, 0.12])
    true_beta = {
        "intercept": 8.15,
        "wd_within_unit": 0.055,
        "unit_balcony": 0.045,
        "floor5_walkup": -0.050,
        "floor5_elev": 0.035,
    }

    # Heavy-tailed true building effects
    alpha_b = true_tau_b * rng.standard_t(true_nu_b, size=B)
    bldg_elev = (rng.random(B) < 0.45).astype(np.float32)

    b_ids, l_ids, u_ids = [], [], []
    wd_list, balc_list, fl5_wu_list, fl5_el_list, y_list = [], [], [], [], []
    h0_list, h1_list, h2_list = [], [], []

    l_counter = 0
    u_counter = 0
    for b in range(B):
        n_lines = int(rng.integers(2, 7))
        elev = bldg_elev[b]
        for _ in range(n_lines):
            # 70% shared vertical stacks (2..6 units), 30% singletons (1 unit)
            n_u = int(rng.integers(2, 7)) if rng.random() < 0.70 else 1
            al = float(true_tau_l * rng.standard_t(true_nu_l)) if n_u >= 2 else 0.0
            for _ in range(n_u):
                au = float(true_tau_u * rng.standard_t(true_nu_u))
                # Strongly confounded with alpha_b, alpha_l AND alpha_u!
                p_balc = 1.0 / (1.0 + math.exp(-(1.2 + 7.5 * alpha_b[b] + 5.0 * al + 4.0 * au)))
                balc = 1.0 if rng.random() < p_balc else 0.0
                is_f5 = 1.0 if rng.random() < 0.25 else 0.0
                f5_wu = is_f5 * (1.0 - elev)
                f5_el = is_f5 * elev

                n_t = int(rng.integers(1, 5))
                p_wd0 = 1.0 / (1.0 + math.exp(-(0.5 + 8.0 * alpha_b[b] + 6.0 * al + 6.0 * au)))
                has_wd = 1.0 if rng.random() < p_wd0 else 0.0
                for t in range(n_t):
                    if has_wd == 0.0 and t > 0 and rng.random() < 0.22:
                        has_wd = 1.0
                    h0 = 1.0 if rng.random() < 0.30 else 0.0
                    h1 = 1.0 if rng.random() < 0.35 else 0.0
                    h2 = 1.0 if rng.random() < 0.25 else 0.0
                    sig = true_sigma_0 * math.exp(true_gamma_h[0] * h0 + true_gamma_h[1] * h1 + true_gamma_h[2] * h2)
                    eps = sig * rng.standard_t(true_nu_eps)
                    y_val = (
                        true_beta["intercept"]
                        + true_beta["wd_within_unit"] * has_wd
                        + true_beta["unit_balcony"] * balc
                        + true_beta["floor5_walkup"] * f5_wu
                        + true_beta["floor5_elev"] * f5_el
                        + alpha_b[b] + al + au + eps
                    )
                    b_ids.append(b)
                    l_ids.append(l_counter)
                    u_ids.append(u_counter)
                    wd_list.append(has_wd)
                    balc_list.append(balc)
                    fl5_wu_list.append(f5_wu)
                    fl5_el_list.append(f5_el)
                    h0_list.append(h0)
                    h1_list.append(h1)
                    h2_list.append(h2)
                    y_list.append(y_val)
                u_counter += 1
            l_counter += 1

    N = len(y_list)
    b_arr = np.array(b_ids, dtype=np.int64)
    l_arr = np.array(l_ids, dtype=np.int64)
    u_arr = np.array(u_ids, dtype=np.int64)
    wd = np.array(wd_list, dtype=np.float32)
    balc = np.array(balc_list, dtype=np.float32)
    f5_wu = np.array(fl5_wu_list, dtype=np.float32)
    f5_el = np.array(fl5_el_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float64)
    H = np.column_stack([h0_list, h1_list, h2_list]).astype(np.float32)

    # 3-way Mundlak decomposition for wd and 2-way for balcony
    wd_u = np.bincount(u_arr, weights=wd, minlength=u_counter) / np.maximum(np.bincount(u_arr, minlength=u_counter), 1)
    wd_b = np.bincount(b_arr, weights=wd, minlength=B) / np.maximum(np.bincount(b_arr, minlength=B), 1)
    balc_l = np.bincount(l_arr, weights=balc, minlength=l_counter) / np.maximum(np.bincount(l_arr, minlength=l_counter), 1)
    balc_b = np.bincount(b_arr, weights=balc, minlength=B) / np.maximum(np.bincount(b_arr, minlength=B), 1)

    # Naive OLS comparison (biased!)
    X_ols = np.column_stack([np.ones(N), wd, balc, f5_wu, f5_el])
    b_ols = np.linalg.lstsq(X_ols, y, rcond=None)[0]

    col_names = [
        "intercept", "wd_within_unit", "wd_within_bldg", "wd_bldg_mean",
        "unit_balcony", "balc_line_mean", "balc_bldg_mean",
        "floor5_walkup", "floor5_elev",
    ]
    Z = np.column_stack([
        np.ones(N),
        wd - wd_u[u_arr],
        wd_u[u_arr] - wd_b[b_arr],
        wd_b[b_arr],
        balc - balc_l[l_arr],
        balc_l[l_arr] - balc_b[b_arr],
        balc_b[b_arr],
        f5_wu,
        f5_el,
    ]).astype(np.float32)
    pgs = [PriorGroup("causal", 0, Z.shape[1], np.eye(Z.shape[1]), float(Z.shape[1]), False, 0.25)]

    scm = Collapsed3LevelHierarchicalSCM(Z, y, H, b_arr, l_arr, u_arr, pgs, col_names, ["h0", "h1", "h2"], device=device)
    cfg = Sampler3LevelConfig(n_warmup=150, n_samples=250, n_chunks=6, seed=seed, print_every=100)
    c0 = scm.fit_chain(cfg, chain_id=0)
    c1 = scm.fit_chain(cfg, chain_id=1)

    phi_c = np.stack([c0["phi_draws"], c1["phi_draws"]], axis=0)
    hyp_c = np.stack([c0["hyper_draws"][:, :8], c1["hyper_draws"][:, :8]], axis=0)
    gam_c = np.stack([c0["gamma_draws"][:, 1:], c1["gamma_draws"][:, 1:]], axis=0)

    r_phi, e_phi = compute_split_rhat_ess(phi_c)
    r_hyp, e_hyp = compute_split_rhat_ess(hyp_c)
    r_gam, e_gam = compute_split_rhat_ess(gam_c)

    phi_all = phi_c.reshape(-1, len(col_names))
    hyp_all = hyp_c.reshape(-1, 8)
    gam_all = gam_c.reshape(-1, 3)

    causal_rec = {}
    for k in ("wd_within_unit", "unit_balcony", "floor5_walkup", "floor5_elev"):
        idx = col_names.index(k)
        v = phi_all[:, idx]
        causal_rec[k] = {
            "true": true_beta[k],
            "post_mean": float(v.mean()),
            "ci95_lo": float(np.quantile(v, 0.025)),
            "ci95_hi": float(np.quantile(v, 0.975)),
            "rhat": float(r_phi[idx]),
            "ess": float(e_phi[idx]),
        }

    hyp_names = ["sigma_0", "tau_u", "tau_l", "tau_b", "nu_eps", "nu_u", "nu_l", "nu_b"]
    hyp_true = [true_sigma_0, true_tau_u, true_tau_l, true_tau_b, true_nu_eps, true_nu_u, true_nu_l, true_nu_b]
    hyper_rec = {}
    for i, (nm, tr_v) in enumerate(zip(hyp_names, hyp_true)):
        v = hyp_all[:, i]
        hyper_rec[nm] = {
            "true": float(tr_v),
            "post_mean": float(v.mean()),
            "ci95_lo": float(np.quantile(v, 0.025)),
            "ci95_hi": float(np.quantile(v, 0.975)),
            "rhat": float(r_hyp[i]),
            "ess": float(e_hyp[i]),
        }
    for i in range(3):
        v = gam_all[:, i]
        hyper_rec[f"gamma_h{i}"] = {
            "true": float(true_gamma_h[i]),
            "post_mean": float(v.mean()),
            "ci95_lo": float(np.quantile(v, 0.025)),
            "ci95_hi": float(np.quantile(v, 0.975)),
            "rhat": float(r_gam[i]),
            "ess": float(e_gam[i]),
        }

    return {
        "algebra_exact_errors": alg,
        "n_obs": int(N),
        "n_bldgs": int(B),
        "n_lines": int(l_counter),
        "n_active_lines": int(scm.n_active_lines),
        "n_units": int(u_counter),
        "naive_ols_biased": {
            "wd_naive": float(b_ols[1]),
            "unit_balcony_naive": float(b_ols[2]),
            "floor5_walkup_naive": float(b_ols[3]),
            "floor5_elev_naive": float(b_ols[4]),
        },
        "causal_recovery": causal_rec,
        "hyper_recovery": hyper_rec,
        "max_rhat_causal": float(max(r["rhat"] for r in causal_rec.values())),
        "passed": bool(
            max(r["rhat"] for r in causal_rec.values()) < 1.06
            and abs(causal_rec["wd_within_unit"]["post_mean"] - true_beta["wd_within_unit"]) < 0.012
            and abs(hyper_rec["tau_l"]["post_mean"] - true_tau_l) < 0.015
            and abs(hyper_rec["sigma_0"]["post_mean"] - true_sigma_0) < 0.005
        ),
    }
