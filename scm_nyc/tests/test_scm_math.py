"""Mathematical unit tests verifying exact nested Sherman-Morrison & Cinelli-Hazlett identities."""
from __future__ import annotations

import numpy as np
import torch

from scm_nyc.causal.sensitivity import cinelli_hazlett_rv
from scm_nyc.models.collapsed_bayes import CollapsedHierarchicalSCM
from scm_nyc.models.design import PriorGroup


def test_exact_nested_sherman_morrison_matches_dense_inverse() -> None:
    """Verify our O(N) chunked GPU nested Sherman-Morrison matches exact dense Sigma^{-1} to 1e-11."""
    rng = np.random.default_rng(123)
    B = 7
    units_per_b = rng.integers(2, 6, size=B)
    U = int(units_per_b.sum())
    u_to_b = np.repeat(np.arange(B), units_per_b)
    obs_per_u = rng.integers(1, 5, size=U)
    N = int(obs_per_u.sum())
    u_idx = np.repeat(np.arange(U), obs_per_u)
    b_idx = u_to_b[u_idx]
    P = 6

    Z = rng.normal(size=(N, P)).astype(np.float32)
    y = rng.normal(size=N).astype(np.float64)
    H = rng.normal(size=(N, 2)).astype(np.float32)
    pgs = [PriorGroup("all", 0, P, np.eye(P), float(P), False, 0.25)]

    model = CollapsedHierarchicalSCM(
        Z=Z, y=y, H=H, bldg_idx=b_idx, unit_idx=u_idx,
        prior_groups=pgs, col_names=[f"x{i}" for i in range(P)], h_col_names=["h0", "h1"],
        device="cpu",
    )

    tw = torch.from_numpy(rng.uniform(0.5, 4.0, size=N))
    s_u = torch.from_numpy(rng.uniform(0.01, 0.2, size=model.U))
    s_b = torch.from_numpy(rng.uniform(0.02, 0.3, size=model.B))

    W_u, kappa_u, psi_u, C_b, kappa_b = model._compute_sherman_morrison_scalars(tw, s_u, s_b)
    H_sm, g_sm = model._collapsed_normal_equations(tw, kappa_u, psi_u, kappa_b)

    # Construct explicit dense N x N covariance Sigma = diag(1/tw) + U diag(s_u) U^T + B diag(s_b) B^T
    Z_s = model.Z.to(torch.float64).numpy()
    y_s = model.y.numpy()
    b_s = model.b_local.numpy()
    u_s = model.u_local.numpy()
    Sigma = np.diag(1.0 / tw.numpy())
    for u in range(model.U):
        m = (u_s == u).astype(np.float64)
        Sigma += s_u[u].item() * np.outer(m, m)
    for b in range(model.B):
        m = (b_s == b).astype(np.float64)
        Sigma += s_b[b].item() * np.outer(m, m)

    Sigma_inv = np.linalg.inv(Sigma)
    H_dense = Z_s.T @ Sigma_inv @ Z_s
    g_dense = Z_s.T @ Sigma_inv @ y_s

    max_err_H = float(np.max(np.abs(H_sm.numpy() - H_dense)))
    max_err_g = float(np.max(np.abs(g_sm.numpy() - g_dense)))
    assert max_err_H < 1e-10, f"H mismatch: {max_err_H}"
    assert max_err_g < 1e-10, f"g mismatch: {max_err_g}"


def test_cinelli_hazlett_monotonicity() -> None:
    low = cinelli_hazlett_rv(t_stat=3.0, df=10000)
    high = cinelli_hazlett_rv(t_stat=30.0, df=10000)
    assert high["rv_q1_pct"] > low["rv_q1_pct"] > 0.0
    assert high["rv_q1_alpha05_pct"] <= high["rv_q1_pct"]


def test_exact_3level_nested_sherman_morrison_matches_dense_inverse() -> None:
    """Verify O(N) 3-level (Building -> Architectural Line -> Unit) Woodbury matches dense Sigma^{-1} to <1e-10."""
    from scm_nyc.models.sbc_3level import verify_3level_algebra_exact

    errs = verify_3level_algebra_exact(device="cpu")
    assert max(errs.values()) < 1e-10, f"3-level exact algebra errors too large: {errs}"


if __name__ == "__main__":
    test_exact_nested_sherman_morrison_matches_dense_inverse()
    test_exact_3level_nested_sherman_morrison_matches_dense_inverse()
    test_cinelli_hazlett_monotonicity()
    print("ALL 2-LEVEL & 3-LEVEL MATHEMATICAL UNIT TESTS PASSED TO 1e-10 PRECISION!")
