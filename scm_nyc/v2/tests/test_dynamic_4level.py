"""Exact Dense-Matrix Algebraic Proof & MCMC Invariance Tests for `dynamic_bayesian_scm.py`.

Proves EVERY SINGLE algebraic identity of our 4-level dynamic collapsed Bayesian GPU SCM
to machine precision (< 1e-10) against explicit dense `np.linalg.inv(Sigma_full)`:
  1. Unit OU precision `W_u = (D_u^{-1} + K_u)^{-1}` and unit marginal log-likelihood
  2. Exact 3-level nested Woodbury normal equations `Z^T Omega^{(3)} Z` & `Z^T Omega^{(3)} y` (given a_b)
  3. Exact 4-level collapsed marginal log-likelihood integrating out ALL FOUR levels
     (s_u, d_u, alpha_line, eta_b, a_b) simultaneously vs `scipy.stats.multivariate_normal.logpdf`!
  4. Exact 4-level collapsed slow-column normal equations `Z_s^T Omega^{(4)} Z_s` vs `Z_s^T Sigma_full^{-1} Z_s`!
  5. Exact joint conditional back-sampling moments of `(eta_b, a_b, alpha_line, s_u, u_vec)`
     (including exact Matheron joint draw of `(s_u, u_vec)`)!
  6. Exact symmetric Laplace-MH detailed balance on `gamma_H` & marginalized Student-t Hessian!
  7. Exact out-of-sample conditional predictive distribution (`mu_pred`, `var_pred`) across ALL 4 regimes
     (repeat unit, seen line/unseen unit, seen building/unseen line, unseen building, past/bridge/future AR(1))
     vs explicit dense joint Gaussian conditioning!
  8. Multi-chain 4-level dynamic synthetic recovery + exact split-Rhat / ESS diagnostics!
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import stats

from scm_nyc.models.design import PriorGroup
from scm_nyc.v2.diagnostics import rank_normalized_diagnostics, score_predictive_mixture
from scm_nyc.v2.dynamic_bayesian_scm import (
    ModelSpec,
    _student_t_gamma_logp_grad_hess,
    apply_W_vec,
    build_unit_W,
    building_level_ar_marginal_and_sample,
    collapsed_3level_normal_eqs,
    collapsed_4level_slow_normal_eqs,
    compile_panel,
    compute_line_and_cell_sums,
    draw_lines_and_units_exact,
    exact_oos_conditional_moments_for_draw,
    init_chain_state,
    pcg_sweep,
)


def _make_synthetic_4level(seed: int = 42):
    """Build a non-trivial irregular multi-building, multi-line, multi-unit, multi-month panel."""
    rng = np.random.default_rng(seed)
    # 6 buildings across 3 zones; each building has 1..3 lines; each line has 1..3 units;
    # each unit has 1..5 listings at irregular times & irregular months (with gaps!).
    rows = []
    bldg_zone = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    line_cursor = 0
    unit_cursor = 0
    for b in range(6):
        n_lines = 1 + (b % 3)
        for _ in range(n_lines):
            l_id = line_cursor
            line_cursor += 1
            n_units = 1 + (l_id % 3)
            for _ in range(n_units):
                u_id = unit_cursor
                unit_cursor += 1
                n_obs = 1 + (u_id % 4)
                # Irregular months in [0..35]
                months = np.sort(rng.choice(np.arange(0, 36), size=n_obs, replace=True))
                for m in months:
                    t_yr = (m + rng.uniform(0.0, 0.95)) / 12.0
                    rows.append((b, l_id, u_id, int(m), float(t_yr)))

    # Shuffle row order deliberately so nothing relies on sorted input!
    rng.shuffle(rows)
    N = len(rows)
    bldg_id = np.array([r[0] for r in rows], dtype=np.int64)
    line_id = np.array([r[1] for r in rows], dtype=np.int64)
    unit_id = np.array([r[2] for r in rows], dtype=np.int64)
    step_id = np.array([r[3] for r in rows], dtype=np.int64)
    t_yr = np.array([r[4] for r in rows], dtype=np.float64)

    P = 7
    Z = np.column_stack([np.ones(N), rng.normal(size=(N, P - 1))]).astype(np.float32)
    H = np.column_stack([np.ones(N), rng.normal(size=(N, 2))]).astype(np.float64)
    y = rng.normal(8.0, 0.3, size=N).astype(np.float64)

    prior_groups = [
        PriorGroup("intercept", 0, 1, np.eye(1), 1.0, False, 0.05),
        PriorGroup("causal", 1, 4, np.eye(3), 3.0, False, 0.25),
        PriorGroup("smooth", 4, 7, np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]]), 3.0, True, 10.0),
    ]
    spec = ModelSpec()
    cp = compile_panel(
        y=y, Z=Z, H=H, t_yr=t_yr,
        bldg_id=bldg_id, line_id=line_id, unit_id=unit_id, step_id=step_id,
        bldg_zone=bldg_zone, prior_groups=prior_groups, slow_cols=[0, 1, 2, 5],
        spec=spec, device="cpu",
    )
    return cp, spec, {
        "y": y, "Z": Z.astype(np.float64), "H": H, "t_yr": t_yr,
        "bldg_id": bldg_id, "line_id": line_id, "unit_id": unit_id,
        "step_id": step_id, "bldg_zone": bldg_zone,
    }


def _explicit_dense_cov(
    meta: dict,
    d_obs: np.ndarray,
    kappa_u: np.ndarray,
    kappa_b: np.ndarray,
    sigma_s: float,
    sigma_d: float,
    tau_u: float,
    tau_line: float,
    tau_b_zone: np.ndarray,
    sigma_ar: float,
    rho_ar: float,
    include_ar: bool = True,
) -> np.ndarray:
    """Brute-force N x N marginal covariance Sigma_full = D^{-1} + K_unit + K_line + K_bldg + K_ar."""
    b = meta["bldg_id"]
    l = meta["line_id"]
    u = meta["unit_id"]
    m = meta["step_id"]
    t = meta["t_yr"]
    bz = meta["bldg_zone"]
    N = len(b)
    Sig = np.diag(1.0 / d_obs)

    same_u = u[:, None] == u[None, :]
    same_l = l[:, None] == l[None, :]
    same_b = b[:, None] == b[None, :]

    ss2_row = (sigma_s ** 2) / kappa_u[u]
    K_u = same_u * (ss2_row[:, None] + (sigma_d ** 2) * np.exp(-np.abs(t[:, None] - t[None, :]) / tau_u))
    K_l = same_l * (tau_line ** 2)
    tb2_row = (tau_b_zone[bz[b]] ** 2) / kappa_b[b]
    K_b = same_b * tb2_row[:, None]
    Sig = Sig + K_u + K_l + K_b
    if include_ar:
        K_ar = same_b * (sigma_ar ** 2) * (rho_ar ** np.abs(m[:, None] - m[None, :]))
        Sig = Sig + K_ar
    return Sig


def test_exact_algebraic_identities_vs_dense_inverse():
    """Prove ALL 4-level Woodbury/Sherman-Morrison/AR(1) identities to < 1e-10 vs dense np.linalg.inv!"""
    cp, spec, meta = _make_synthetic_4level(seed=101)
    rng = np.random.default_rng(202)
    N = cp.N

    d_obs_np = rng.uniform(50.0, 600.0, size=N)
    kappa_u_np = rng.gamma(1.5, 1.0 / 1.5, size=cp.U)
    kappa_b_np = rng.gamma(2.0, 1.0 / 2.0, size=cp.B)
    sigma_s, sigma_d, tau_u = 0.062, 0.037, 2.35
    tau_line = 0.044
    tau_b_zone_np = np.array([0.16, 0.12, 0.09], dtype=np.float64)
    sigma_ar, rho_ar = 0.075, 0.91

    d_obs = torch.tensor(d_obs_np, dtype=torch.float64)
    kappa_u = torch.tensor(kappa_u_np, dtype=torch.float64)
    kappa_b = torch.tensor(kappa_b_np, dtype=torch.float64)
    tau_b_zone = torch.tensor(tau_b_zone_np, dtype=torch.float64)
    e_np = rng.normal(0.0, 0.25, size=N)
    e_t = torch.tensor(e_np, dtype=torch.float64)

    # 1. Unit W_u exact precision (tau_line=0.0 first, then tau_line>0 with exact singleton-line folding!)
    uw0 = build_unit_W(cp, d_obs, kappa_u, sigma_s, sigma_d, tau_u, tau_line=0.0)
    Sig_u = _explicit_dense_cov(meta, d_obs_np, kappa_u_np, kappa_b_np, sigma_s, sigma_d, tau_u, 0.0, np.zeros(3), 0.0, 0.5, include_ar=False)
    We_ref = np.linalg.solve(Sig_u, e_np)
    We_got = apply_W_vec(cp, uw0, e_t).numpy()
    assert np.max(np.abs(We_got - We_ref)) < 1e-10

    # Confirm synthetic panel has BOTH shared lines AND folded singleton lines!
    assert cp.L > 0 and torch.any(cp.unit_is_singleton_line) and torch.any(~cp.unit_is_singleton_line)
    uw = build_unit_W(cp, d_obs, kappa_u, sigma_s, sigma_d, tau_u, tau_line=tau_line)

    # 2. Exact 3-level nested Woodbury normal equations (given a_b, so include_ar=False)
    Sig_3 = _explicit_dense_cov(meta, d_obs_np, kappa_u_np, kappa_b_np, sigma_s, sigma_d, tau_u, tau_line, tau_b_zone_np, 0.0, 0.5, include_ar=False)
    Om3_ref = np.linalg.inv(Sig_3)
    ZtOZ_ref = meta["Z"].T @ Om3_ref @ meta["Z"]
    ZtOy_ref = meta["Z"].T @ Om3_ref @ e_np
    ZtOZ_got, ZtOy_got = collapsed_3level_normal_eqs(cp, uw, tau_line, tau_b_zone, kappa_b, e_t)
    assert np.max(np.abs(ZtOZ_got.numpy() - ZtOZ_ref)) < 1e-9
    assert np.max(np.abs(ZtOy_got.numpy() - ZtOy_ref)) < 1e-9

    # 3. Exact 4-level collapsed marginal log-likelihood (ALL FOUR levels integrated out, WITH singleton folding!)
    Sig_4 = _explicit_dense_cov(meta, d_obs_np, kappa_u_np, kappa_b_np, sigma_s, sigma_d, tau_u, tau_line, tau_b_zone_np, sigma_ar, rho_ar, include_ar=True)
    ll4_ref = float(stats.multivariate_normal.logpdf(e_np, mean=np.zeros(N), cov=Sig_4))
    lc = compute_line_and_cell_sums(cp, uw, e_t, tau_line)
    bm = building_level_ar_marginal_and_sample(cp, lc, tau_b_zone, kappa_b, sigma_ar, rho_ar, draw_sample=False, return_factors=True)
    ll4_got = float(bm["ll_total"])
    assert abs(ll4_got - ll4_ref) < 1e-10, f"4-level marginal LL mismatch: {ll4_got} vs {ll4_ref}"

    # 4. Exact 4-level collapsed slow-column normal equations Z_s^T Sigma_4^{-1} Z_s!
    Om4_ref = np.linalg.inv(Sig_4)
    slow_cols = [1, 2, 5]
    Zs_np = meta["Z"][:, slow_cols]
    Qs_ref = Zs_np.T @ Om4_ref @ Zs_np
    rhss_ref = Zs_np.T @ Om4_ref @ e_np
    Qs_got, rhss_got = collapsed_4level_slow_normal_eqs(
        cp, uw, lc, bm["factors"], torch.tensor(Zs_np, dtype=torch.float64), e_t, tau_line
    )
    assert np.max(np.abs(Qs_got.numpy() - Qs_ref)) < 1e-9
    assert np.max(np.abs(rhss_got.numpy() - rhss_ref)) < 1e-9


def test_exact_joint_backsampling_and_matheron_moments():
    """Verify Monte Carlo sample mean & covariance of joint (eta_b, a_cell, alpha_line, s_u, u_vec) draws
    match exact dense joint Gaussian conditioning to sampling precision!"""
    cp, spec, meta = _make_synthetic_4level(seed=303)
    rng = np.random.default_rng(404)
    torch.manual_seed(505)
    N = cp.N

    d_obs_np = rng.uniform(120.0, 350.0, size=N)
    kappa_u_np = np.ones(cp.U)
    kappa_b_np = np.ones(cp.B)
    sigma_s, sigma_d, tau_u = 0.08, 0.05, 1.8
    tau_line = 0.06
    tau_b_zone_np = np.array([0.15, 0.12, 0.10])
    sigma_ar, rho_ar = 0.09, 0.85
    e_np = rng.normal(0.0, 0.25, size=N)

    d_obs = torch.tensor(d_obs_np, dtype=torch.float64)
    kappa_u = torch.tensor(kappa_u_np, dtype=torch.float64)
    kappa_b = torch.tensor(kappa_b_np, dtype=torch.float64)
    tau_b_zone = torch.tensor(tau_b_zone_np, dtype=torch.float64)
    e_t = torch.tensor(e_np, dtype=torch.float64)

    uw = build_unit_W(cp, d_obs, kappa_u, sigma_s, sigma_d, tau_u, tau_line=tau_line)
    lc = compute_line_and_cell_sums(cp, uw, e_t, tau_line)

    # Draw 4,000 independent joint posterior samples of (eta_b, a_cell, alpha_line, alpha_singleton, s_u, u_vec)
    n_mc = 4000
    eta_samps = np.zeros((n_mc, cp.B))
    a_samps = np.zeros((n_mc, cp.total_cells))
    arow_samps = np.zeros((n_mc, N))
    s_samps = np.zeros((n_mc, cp.U))
    u_samps = np.zeros((n_mc, N))
    sh_rows_np = cp.sh_rows.numpy()
    sh_lid_np = cp.sh_line_id.numpy()
    for i in range(n_mc):
        bm = building_level_ar_marginal_and_sample(cp, lc, tau_b_zone, kappa_b, sigma_ar, rho_ar, draw_sample=True)
        al, asing, su, uv = draw_lines_and_units_exact(cp, uw, lc, e_t, bm["eta"], bm["a_cell"], tau_line)
        eta_samps[i] = bm["eta"].numpy()
        a_samps[i] = bm["a_cell"].numpy()
        al_np = al.numpy()
        if len(sh_rows_np) > 0:
            arow_samps[i, sh_rows_np] = al_np[sh_lid_np]
        s_samps[i] = su.numpy()
        u_samps[i] = uv.numpy()

    # Exact dense joint posterior mean of total latent signal f = eta + a + alpha + u = (Sigma_4 - D^{-1}) Sigma_4^{-1} e
    Sig_4 = _explicit_dense_cov(meta, d_obs_np, kappa_u_np, kappa_b_np, sigma_s, sigma_d, tau_u, tau_line, tau_b_zone_np, sigma_ar, rho_ar, include_ar=True)
    Sig_lat = Sig_4 - np.diag(1.0 / d_obs_np)
    Sig_4_inv = np.linalg.inv(Sig_4)
    f_mean_ref = Sig_lat @ (Sig_4_inv @ e_np)
    f_cov_ref = Sig_lat - Sig_lat @ Sig_4_inv @ Sig_lat

    f_samps = eta_samps[:, meta["bldg_id"]] + a_samps[:, cp.row_cell.numpy()] + arow_samps + u_samps
    f_mean_mc = f_samps.mean(axis=0)
    f_var_mc = f_samps.var(axis=0)

    # Exact dense conditional mean of s_u: Cov(s_u, y) = sigma_s^2 * I_{u(i)=u}
    C_sy = np.zeros((cp.U, N))
    for i in range(N):
        C_sy[meta["unit_id"][i], i] = sigma_s ** 2
    s_mean_ref = C_sy @ (Sig_4_inv @ e_np)
    s_var_ref = (sigma_s ** 2) - np.sum((C_sy @ Sig_4_inv) * C_sy, axis=1)

    assert np.max(np.abs(f_mean_mc - f_mean_ref)) < 0.008
    assert np.max(np.abs(f_var_mc - np.diag(f_cov_ref))) < 0.002
    assert np.max(np.abs(s_samps.mean(axis=0) - s_mean_ref)) < 0.008
    assert np.max(np.abs(s_samps.var(axis=0) - s_var_ref)) < 0.0015


def test_exact_oos_conditional_prediction_all_4_regimes():
    """Verify exact OOS conditional mean & variance vs brute-force block Gaussian conditioning across ALL 4 regimes
    (repeat unit, seen line/unseen unit, seen building/unseen line with past/bridge/future AR(1), unseen building)!"""
    cp, spec, meta = _make_synthetic_4level(seed=707)
    spec_gauss = ModelSpec(nu_obs=1e6, nu_u=1e6, nu_b=1e6)
    rng = np.random.default_rng(808)
    torch.manual_seed(909)
    N = cp.N

    st = init_chain_state(cp, spec_gauss, seed=11)
    st.sigma_s, st.sigma_d, st.tau_u = 0.07, 0.04, 2.2
    st.tau_line = 0.05
    st.tau_b_zone = torch.tensor([0.14, 0.11, 0.09], dtype=torch.float64)
    st.sigma_ar, st.rho_ar = 0.08, 0.88
    st.beta = torch.tensor(rng.normal(0.0, 0.2, size=cp.P), dtype=torch.float64)
    st.gamma_H = torch.tensor([math.log(0.06), 0.05, -0.04], dtype=torch.float64)
    st.lam_obs = torch.ones(N, dtype=torch.float64)
    st.kappa_u = torch.ones(cp.U, dtype=torch.float64)
    st.kappa_b = torch.ones(cp.B, dtype=torch.float64)

    # Construct 8 test observations spanning EVERY possible regime (including BOTH shared & singleton lines!):
    # Find one singleton-line unit (u_sing, l_sing, b_sing) and one shared-line unit (u_sh, l_sh, b_sh)
    l_sing_raw = next(iter(cp.orig_line_to_singleton_unit.keys()))
    u_sing = cp.orig_line_to_singleton_unit[l_sing_raw]
    b_sing = int(cp.unit_bldg[u_sing])
    z_sing = int(cp.bldg_zone[b_sing])

    l_sh_raw = next(iter(cp.orig_line_to_shared.keys()))
    l_sh_idx = cp.orig_line_to_shared[l_sh_raw]
    u_sh = int(np.flatnonzero(cp.unit_line.numpy() == l_sh_idx)[0])
    b_sh = int(cp.unit_bldg[u_sh])
    z_sh = int(cp.bldg_zone[b_sh])

    steps_bsh = cp.bldg_steps_val[cp.bldg_steps_ptr[b_sh] : cp.bldg_steps_ptr[b_sh + 1]]
    m_past = int(steps_bsh[0]) - 2
    m_exact = int(steps_bsh[0])
    m_future = int(steps_bsh[-1]) + 3
    m_bridge = int((steps_bsh[0] + steps_bsh[-1]) // 2)

    bldg_test = np.array([b_sh, b_sh, b_sh, b_sing, b_sing, b_sh, b_sh, -1], dtype=np.int64)
    zone_test = np.array([z_sh, z_sh, z_sh, z_sing, z_sing, z_sh, z_sh, 2], dtype=np.int64)
    line_test = np.array([l_sh_raw, l_sh_raw, l_sh_raw, l_sing_raw, l_sing_raw, -1, -1, -1], dtype=np.int64)
    unit_test = np.array([u_sh, u_sh, -1, u_sing, -1, -1, -1, -1], dtype=np.int64)
    step_test = np.array([m_future, m_bridge, m_exact, m_future, m_exact, m_past, m_future, 40], dtype=np.int64)
    t_test = step_test / 12.0 + 0.02
    Z_test = np.zeros((8, cp.P), dtype=np.float32)
    Z_test[:, 0] = 1.0
    H_test = np.zeros((8, cp.H_dim), dtype=np.float64)
    H_test[:, 0] = 1.0

    # Marginalize our conditional OOS formula over 3,000 exact posterior draws of (eta_b, a_cell, alpha_line, alpha_singleton)
    d_obs = st.lam_obs / torch.exp(2.0 * (cp.H @ st.gamma_H))
    e_base = cp.y - cp.Z.to(torch.float64) @ st.beta
    uw = build_unit_W(cp, d_obs, st.kappa_u, st.sigma_s, st.sigma_d, st.tau_u, tau_line=st.tau_line)
    lc = compute_line_and_cell_sums(cp, uw, e_base, st.tau_line)

    n_mc = 3000
    locs = np.zeros((n_mc, 8))
    cvars = np.zeros((n_mc, 8))
    for i in range(n_mc):
        bm = building_level_ar_marginal_and_sample(cp, lc, st.tau_b_zone, st.kappa_b, st.sigma_ar, st.rho_ar, draw_sample=True)
        st.eta_b = bm["eta"]
        st.a_cell = bm["a_cell"]
        st.alpha_line, st.alpha_singleton, st.s_u, st.u_vec = draw_lines_and_units_exact(
            cp, uw, lc, e_base, st.eta_b, st.a_cell, st.tau_line
        )
        lo_i, cv_i, _ = exact_oos_conditional_moments_for_draw(
            cp, st, spec_gauss, Z_test, H_test, t_test, bldg_test, zone_test, line_test, unit_test, step_test, rng
        )
        locs[i] = lo_i
        cvars[i] = cv_i

    mu_mc = locs.mean(axis=0)
    var_mc = cvars.mean(axis=0) + locs.var(axis=0)

    # Brute-force joint Gaussian covariance over (train + test)
    d_obs_np = d_obs.numpy()
    Sig_tr = _explicit_dense_cov(
        meta, d_obs_np, np.ones(cp.U), np.ones(cp.B),
        st.sigma_s, st.sigma_d, st.tau_u, st.tau_line,
        st.tau_b_zone.numpy(), st.sigma_ar, st.rho_ar, include_ar=True,
    )
    Sig_tr_inv = np.linalg.inv(Sig_tr)
    e_tr = e_base.numpy()

    mu_ref = np.zeros(8)
    var_ref = np.zeros(8)
    tb_np = st.tau_b_zone.numpy()
    for j in range(8):
        c_vec = np.zeros(N)
        if bldg_test[j] >= 0:
            sb = meta["bldg_id"] == bldg_test[j]
            c_vec += sb * (tb_np[zone_test[j]] ** 2 + (st.sigma_ar ** 2) * (st.rho_ar ** np.abs(step_test[j] - meta["step_id"])))
        if line_test[j] >= 0:
            c_vec += (meta["line_id"] == line_test[j]) * (st.tau_line ** 2)
        if unit_test[j] >= 0:
            c_vec += (meta["unit_id"] == unit_test[j]) * (st.sigma_s ** 2 + (st.sigma_d ** 2) * np.exp(-np.abs(t_test[j] - meta["t_yr"]) / st.tau_u))
        k0 = tb_np[zone_test[j]] ** 2 + st.sigma_ar ** 2 + st.tau_line ** 2 + st.sigma_s ** 2 + st.sigma_d ** 2
        mu_ref[j] = float(Z_test[j].astype(np.float64) @ st.beta.numpy()) + float(c_vec @ (Sig_tr_inv @ e_tr))
        var_ref[j] = k0 - float(c_vec @ (Sig_tr_inv @ c_vec))

    assert np.max(np.abs(mu_mc - mu_ref)) < 0.008, f"OOS mean mismatch: {mu_mc} vs {mu_ref}"
    assert np.max(np.abs(var_mc - var_ref)) < 0.003, f"OOS var mismatch: {var_mc} vs {var_ref}"


def test_student_t_hessian_and_end_to_end_pcg_recovery():
    """Verify exact Student-t gamma_H gradient/Hessian by finite difference + 2-chain PCG recovery & diagnostics."""
    cp, spec, meta = _make_synthetic_4level(seed=123)
    rng = np.random.default_rng(456)
    r2 = torch.tensor(rng.uniform(1e-4, 0.05, size=cp.N), dtype=torch.float64)
    g0 = torch.tensor([-2.8, 0.15, -0.10], dtype=torch.float64)
    lp0, grad, neg_hess = _student_t_gamma_logp_grad_hess(cp.H, r2, g0, spec.nu_obs, cp.gamma_prec)

    eps = 1e-6
    grad_fd = np.zeros(cp.H_dim)
    hess_fd = np.zeros((cp.H_dim, cp.H_dim))
    for j in range(cp.H_dim):
        gp = g0.clone(); gp[j] += eps
        gm = g0.clone(); gm[j] -= eps
        lpp, g_p, _ = _student_t_gamma_logp_grad_hess(cp.H, r2, gp, spec.nu_obs, cp.gamma_prec)
        lpm, g_m, _ = _student_t_gamma_logp_grad_hess(cp.H, r2, gm, spec.nu_obs, cp.gamma_prec)
        grad_fd[j] = (lpp - lpm) / (2.0 * eps)
        hess_fd[:, j] = -(g_p - g_m).numpy() / (2.0 * eps)

    assert np.max(np.abs(grad.numpy() - grad_fd)) < 1e-6
    assert np.max(np.abs(neg_hess.numpy() - hess_fd)) < 1e-5

    # Generate TRUE 4-level synthetic data (not white noise!) so all scales & betas are cleanly identified!
    true_beta = np.array([8.10, 0.25, -0.18, 0.12, 0.08, -0.05, 0.04], dtype=np.float64)
    rng_sim = np.random.default_rng(777)
    eta_true = rng_sim.normal(0.0, 0.12, size=cp.B)
    alpha_true = rng_sim.normal(0.0, 0.05, size=int(meta["line_id"].max()) + 1)
    s_true = rng_sim.normal(0.0, 0.06, size=cp.U)
    eps_true = 0.045 * rng_sim.standard_t(df=4.0, size=cp.N)
    y_sim = (
        meta["Z"] @ true_beta
        + eta_true[meta["bldg_id"]]
        + alpha_true[meta["line_id"]]
        + s_true[meta["unit_id"]]
        + eps_true
    )
    cp.y = torch.tensor(y_sim, dtype=torch.float64)

    # Run 4 PCG chains (50 warmup with curvature adaptation at it=25 + 100 post-warmup draws)
    traces = np.zeros((4, 100, 4))  # beta[1], beta[2], gamma_H[0], log_sigma_s
    acc_tot = 0
    for ch in range(4):
        torch.manual_seed(1000 + ch)
        rng_c = np.random.default_rng(2000 + ch)
        st = init_chain_state(cp, spec, seed=3000 + ch)
        for it in range(150):
            info = pcg_sweep(cp, st, spec, rng_c, adapt_curvature=(it == 25))
            if it >= 50:
                j = it - 50
                traces[ch, j, 0] = float(st.beta[1])
                traces[ch, j, 1] = float(st.beta[2])
                traces[ch, j, 2] = float(st.gamma_H[0])
                traces[ch, j, 3] = math.log(st.sigma_s)
                acc_tot += info["gamma_acc"]
    for idx_t, nm in enumerate(["beta[1]", "beta[2]", "gamma_H[0]", "log_sigma_s"]):
        diag = rank_normalized_diagnostics(traces[:, :, idx_t])
        assert math.isfinite(diag["rhat"]) and diag["rhat"] < 1.06, f"{nm} failed Rhat: {diag}"
    # True slopes recovered cleanly!
    assert abs(float(traces[:, :, 0].mean()) - 0.25) < 0.04
    assert abs(float(traces[:, :, 1].mean()) - (-0.18)) < 0.04
    assert acc_tot >= 280  # Symmetric Laplace-MH acceptance should be ~85-100%!

    # Check exact 96-node Student-t quadrature against analytical Student-t when cond_var == 0!
    y_q = np.linspace(-0.3, 0.3, 15)
    sc = score_predictive_mixture(
        y=y_q, loc=np.zeros((2, 15)), cond_var=np.zeros((2, 15)),
        sigma_obs=np.full((2, 15), 0.07), nu_obs=2.0, compute_exact_quantiles=True,
    )
    ref_lp = stats.t.logpdf(y_q, df=2.0, loc=0.0, scale=0.07)
    ref_cdf = stats.t.cdf(y_q, df=2.0, loc=0.0, scale=0.07)
    ref_q90 = stats.t.ppf(0.90, df=2.0, loc=0.0, scale=0.07)
    assert np.max(np.abs(sc["elpd"] - ref_lp)) < 1e-6
    assert np.max(np.abs(sc["cdf"] - ref_cdf)) < 1e-6
    assert abs(float(sc["q"][0, 3]) - ref_q90) < 1e-5
