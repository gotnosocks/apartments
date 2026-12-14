"""Principled Spatiotemporal Location Premium Designs (ST0 -> ST4) on a Lean Structural Control Core.

Pulls back the non-spatiotemporal feature/model bloat from M4a/M5a/M6/M7 (no GBDT Robinson stage,
no SVCs, no CATE interactions, no PLUTO class/precinct/school-district/street-corridor layers,
and no geographic covariates outside S(s, t)) so every model shares the EXACT same lean ~340-column
non-geographic structural control core + 3-level collapsed Student-t entity hierarchy
(Building -> Architectural Line -> Unit), varying ONLY the spatiotemporal location premium S(s, t):

  ST0_legacy_3era:
      M2/M3 legacy design: Euclidean 3-scale static GP (500 knots) + 190 hoods + boro x time/seas
      + 3 hardcoded era ramps x 45 knots (single scalar ridge) + Euclidean static NNGP kriging.
  ST1_barrier_aniso_static:
      East-River barrier-partitioned + Manhattan-grid anisotropic (28.9 deg) 3-scale static GP
      (same 500 static knots: 220 MN + 280 BK/QN, Roosevelt Island isolated) + 190 hoods
      + boro x time/seas + ZERO continuous ST drift + Barrier-aware anisotropic static NNGP kriging.
  ST2_separable_kronecker_rw1:
      ST1 static field + Separable Kronecker barrier-aware ST-GP: 50 spatial knots (20 MN + 30 BK/QN)
      x break-aware zero-sum continuous-time RW1 temporal contrasts (separate lambda_MN, lambda_BKQN),
      exact RW1 martingale carry-forward & forward-simulated spatial diffusion for OOT-2026.
  ST3_nonsep_multiscale_seas:
      ST1 static field + Non-Separable Multi-Scale barrier-aware ST-GP:
        (1) Macro-Fast Waves: 24 knots (10 MN + 14 BK/QN) x quarterly-COVID / semi-annual break-aware RW1
        (2) Meso-Slow Gentrification: 64 finer/MN-aniso knots (24 MN + 40 BK/QN) x biennial smooth RW1
        (3) Spatially-Varying Seasonality GP: 24 knots x 2 Fourier harmonics (sin/cos 1 & 2)
      with exact multi-scale RW1 forward diffusion for OOT-2026.
  ST4_nonsep_hood_stkrig:
      ST3 + Discrete Neighborhood x Time Residual RW1 (top 85 hoods + Roosevelt Island x biennial RW1)
      + Barrier-Aware Anisotropic Spatiotemporal NNGP Kriging (static alpha_b + causal/LOBO micro-ST
      neighbor residual kriging).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import gammaln

from models.spatiotemporal_gp.design import (
    PriorGroup,
    _kmeans_knots,
    _matern32_basis,
    _matern32_whitener,
    _piecewise_linear_spline,
    _rw2_precision,
)
from models.spatiotemporal_gp.design_v3 import (
    DURABLE_UPGRADE_COLS_V3,
    FIXED_UNIT_CONSENSUS_BINARY_V3,
    _compute_icc_shrinkage,
    _derive_base_indicators_v3,
    build_heteroskedasticity_matrix_v3,
)

# Manhattan Commissioners' Plan street grid angle (~28.9 deg clockwise from true North)
_GRID_RAD = math.radians(28.9)
_COS_G = math.cos(_GRID_RAD)
_SIN_G = math.sin(_GRID_RAD)

PURE_GP_VARIANTS = (
    "GP1_pure_rw1",
    "GP2_pure_matern12_ou",
    "GP3_pure_matern32",
)

VALID_ST_VARIANTS = (
    "ST0_legacy_3era",
    "ST1_barrier_aniso_static",
    "ST2_separable_kronecker_rw1",
    "ST3_nonsep_multiscale_seas",
    "ST4_nonsep_hood_stkrig",
    "ST5_hybrid_doubly_centered",
    *PURE_GP_VARIANTS,
)

# Lean core Mundlak sets (strictly non-geographic apartment & building attributes)
LEAN_MUNDLAK_3WAY_COLS = [
    "in_unit_laundry",
    "dishwasher",
    "central_ac",
    "hardwood",
    "renovated",
    "newly_renovated",
    "gut_renovated",
    "desc_furnished",
    "desc_short_term",
    "rent_stabilized_text",
    "income_restricted_text",
    "src_feed",
    "src_owner",
]

LEAN_MUNDLAK_UNIT_TO_BLDG_COLS = [
    "bed_0",
    "bed_2",
    "bed_3",
    "bed_4",
    "bed_5",
    "full_bath_2",
    "full_bath_3p",
    "has_half_bath",
    "balcony",
    "terrace",
    "penthouse",
    "duplex_triplex",
    "railroad",
    "has_sqft",
]

LEAN_MUNDLAK_BLDG_TO_HOOD_COLS = [
    "bldg_elevator",
    "bldg_doorman_full",
    "bldg_gym",
    "era_2015_plus",
    "statutory_rs_eligible",
    "cls_R_condo",
]


def classify_landmass(boro: np.ndarray, neighbourhood: np.ndarray) -> np.ndarray:
    """Partition NYC into water-barrier landmasses so GPs & kriging never smooth across the East River.

    Returns int8 codes:
      0 = Manhattan Island (excluding Roosevelt Island)
      1 = Brooklyn + Queens continuous landmass
      2 = Roosevelt Island (isolated East River island)
    """
    is_ri = neighbourhood == "Roosevelt Island"
    is_mn = (boro == "MN") & (~is_ri)
    out = np.ones(len(boro), dtype=np.int8)
    out[is_mn] = 0
    out[is_ri] = 2
    return out


def rotate_mn_grid(
    xy: np.ndarray, l_across_ave: float = 1.0, l_along_ave: float = 1.0
) -> np.ndarray:
    """Rotate (x_km, y_km) onto Manhattan grid (u_across_ave, v_along_ave) and rescale by lengthscales."""
    x = xy[:, 0]
    y = xy[:, 1]
    u_ave = x * _COS_G - y * _SIN_G  # WNW-ESE across avenues (sharp gradient!)
    v_st = x * _SIN_G + y * _COS_G  # SSW-NNE along avenues (smooth gradient!)
    return np.column_stack([u_ave / l_across_ave, v_st / l_along_ave]).astype(
        np.float64
    )


def helmert_zero_sum_basis(m: int) -> np.ndarray:
    """Exact orthonormal (m x m-1) Helmert contrast matrix Q satisfying Q^T Q = I and 1^T Q = 0."""
    Q = np.zeros((m, m - 1), dtype=np.float64)
    for j in range(m - 1):
        k = j + 1
        scale = 1.0 / math.sqrt(k * (k + 1.0))
        Q[:k, j] = scale
        Q[k, j] = -k * scale
    return Q


def weighted_zero_mean_nullspace(weights: np.ndarray) -> np.ndarray:
    """Exact orthonormal (K x K-1) contrast matrix Q_S satisfying weights^T Q_S = 0 and Q_S^T Q_S = I.

    Projecting a whitened spatial basis Phi_S -> Phi_S @ Q_S guarantees the training-weighted spatial
    mean of S_st(s, t) is IDENTICALLY ZERO at every date t, eliminating collinearity with the citywide
    monthly trend & borough time splines while preserving exact unit prior covariance Q_S^T I Q_S = I!
    """
    w = np.asarray(weights, dtype=np.float64).ravel()
    k = len(w)
    assert k >= 2
    wn = np.linalg.norm(w)
    if wn < 1e-12:
        return helmert_zero_sum_basis(k)
    u = w / wn
    # Deterministic QR completion starting with unit vector u as column 0
    A = np.eye(k, dtype=np.float64)
    pivot = int(np.argmax(np.abs(u)))
    cols = [u] + [A[:, j] for j in range(k) if j != pivot]
    Q_full, _ = np.linalg.qr(np.column_stack(cols))
    Q_null = Q_full[:, 1:]
    # Enforce strict numerical orthogonality
    assert np.max(np.abs(u @ Q_null)) < 1e-12
    assert np.max(np.abs(Q_null.T @ Q_null - np.eye(k - 1))) < 1e-12
    return Q_null


@dataclass
class RW1TemporalSpec:
    """Exact continuous-time non-uniform break-aware RW1 temporal basis with zero-sum orthogonality."""

    knots: np.ndarray  # (M,) sorted decimal years
    break_window: tuple[float, float]
    break_weight: float
    P_rw1_full: np.ndarray  # (M, M) continuous-time RW1 precision (rank M-1)
    Q_helmert: np.ndarray  # (M, M-1) orthonormal zero-sum contrast
    L_whiten: np.ndarray  # (M-1, M-1) (Q^T P Q)^{-1/2}
    M_reconstruct: np.ndarray  # (M, M-1) = Q @ L_whiten -> w = M_reconstruct @ u has exact RW1 prior & sum(w)=0!

    @property
    def n_knots(self) -> int:
        return len(self.knots)

    @property
    def dim(self) -> int:
        return len(self.knots) - 1

    def eval_whitened_basis(self, year_float: np.ndarray) -> np.ndarray:
        """Evaluate whitened zero-sum temporal basis Psi_T(t) = B_T(t) @ M_reconstruct in float32 (N x M-1)."""
        B = _piecewise_linear_spline(year_float, self.knots)  # (N, M) float32
        return (B @ self.M_reconstruct.astype(np.float32)).astype(np.float32)

    def reconstruct_knots(self, u: np.ndarray) -> np.ndarray:
        """Map whitened coefficients u (..., M-1) -> exact knot values w (..., M) summing to zero."""
        return u @ self.M_reconstruct.T


def make_rw1_temporal_spec(
    knots: np.ndarray,
    *,
    break_window: tuple[float, float] = (2020.0, 2021.5),
    break_weight: float = 0.20,
) -> RW1TemporalSpec:
    """Build exact continuous-time break-aware RW1 temporal spec on sorted knots (in years).

    Outside the break window, increments satisfy w(t_{m+1}) - w(t_m) ~ N(0, lambda^{-1} * dt_m),
    so lambda^{-1/2} has exact physical units of annualized log-rent diffusion SD per sqrt(year).
    """
    knots = np.asarray(knots, dtype=np.float64)
    assert knots.ndim == 1 and len(knots) >= 3 and np.all(np.diff(knots) > 0), (
        "Knots must be strictly increasing"
    )
    m = len(knots)
    P = np.zeros((m, m), dtype=np.float64)
    b_lo, b_hi = break_window
    for i in range(m - 1):
        dt = knots[i + 1] - knots[i]
        # Downweight precision if interval overlaps the acute COVID shock / rebound window
        overlaps_break = (knots[i] < b_hi) and (knots[i + 1] > b_lo)
        w = break_weight if overlaps_break else 1.0
        prec_inc = w / dt
        P[i, i] += prec_inc
        P[i + 1, i + 1] += prec_inc
        P[i, i + 1] -= prec_inc
        P[i + 1, i] -= prec_inc

    Q = helmert_zero_sum_basis(m)
    P_red = Q.T @ P @ Q
    P_red = 0.5 * (P_red + P_red.T)
    eigvals, eigvecs = np.linalg.eigh(P_red)
    eigvals = np.maximum(eigvals, 1e-10)
    L_whiten = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
    M_rec = Q @ L_whiten
    return RW1TemporalSpec(
        knots=knots,
        break_window=break_window,
        break_weight=break_weight,
        P_rw1_full=P,
        Q_helmert=Q,
        L_whiten=L_whiten,
        M_reconstruct=M_rec,
    )


def _warp_time_covid(
    t: np.ndarray,
    b_lo: float = 2020.0,
    b_hi: float = 2021.5,
    stretch: float = 2.0,
) -> np.ndarray:
    """Strictly monotone continuous clock-warping stretching time during COVID shock [b_lo, b_hi].

    Outside [b_lo, b_hi] (including 2026 OOT extrapolation), du/dt == 1.0 exactly.
    Since u(t) is strictly increasing, k(u(t), u(t')) is theorem-guaranteed SPD!
    """
    t64 = np.asarray(t, dtype=np.float64)
    return t64 + np.clip(t64 - b_lo, 0.0, b_hi - b_lo) * (stretch - 1.0)


def _eval_temporal_kernel_1d(
    u1: np.ndarray, u2: np.ndarray, kernel: str, lengthscale: float
) -> np.ndarray:
    """Evaluate 1D Matérn-1/2 (OU / continuous AR(1)) or Matérn-3/2 (C^1-smooth) correlation matrix."""
    d = np.abs(u1[:, None] - u2[None, :]) / float(lengthscale)
    if kernel == "matern12":
        return np.exp(-d)
    if kernel == "matern32":
        s3 = math.sqrt(3.0) * d
        return (1.0 + s3) * np.exp(-s3)
    raise ValueError(f"Unknown temporal GP kernel: {kernel}")


@dataclass
class StationaryTemporalGPSpec:
    """Exact predictive-process 1D stationary GP (Matérn-1/2 OU or Matérn-3/2) with zero-mean centering."""

    kernel: str  # "matern12" | "matern32"
    lengthscale: float  # correlation timescale tau in years
    knots: np.ndarray  # (M,) sorted decimal years
    covid_stretch: float  # clock stretch inside [2020.0, 2021.5]
    u_knots: np.ndarray  # (M,) warped knots
    whitener: np.ndarray  # (M, M) K_{UU}^{-1/2}
    q_time: np.ndarray  # (M, M-1) exact training-weighted zero-mean nullspace

    @property
    def n_knots(self) -> int:
        return len(self.knots)

    @property
    def dim(self) -> int:
        return len(self.knots) - 1

    def eval_raw_whitened(self, year_float: np.ndarray) -> np.ndarray:
        """Evaluate raw Nyström whitened basis b(t) = k(u(t), u_knots) @ K_{UU}^{-1/2} in float64 (N x M)."""
        u = _warp_time_covid(year_float, stretch=self.covid_stretch)
        K_tu = _eval_temporal_kernel_1d(u, self.u_knots, self.kernel, self.lengthscale)
        return K_tu @ self.whitener

    def eval_whitened_basis(self, year_float: np.ndarray) -> np.ndarray:
        """Evaluate exact zero-training-mean whitened GP basis Psi_T(t) = b(t) @ Q_T in float32 (N x M-1)."""
        B = self.eval_raw_whitened(year_float)
        return (B @ self.q_time).astype(np.float32)

    def cond_innovation_sd(self, year_float: np.ndarray) -> np.ndarray:
        """Exact Schur-complement conditional SD sqrt(max(0, 1 - ||b(t)||^2)) for out-of-knot/future t."""
        B = self.eval_raw_whitened(year_float)
        explained = np.sum(B * B, axis=1)
        return np.sqrt(np.maximum(0.0, 1.0 - explained))


def make_stationary_temporal_gp_spec(
    knots: np.ndarray,
    tr_years: np.ndarray,
    *,
    kernel: str = "matern32",
    lengthscale: float = 0.70,
    covid_stretch: float = 2.0,
) -> StationaryTemporalGPSpec:
    """Build exact zero-training-mean predictive-process stationary temporal GP (Matérn-1/2 or Matérn-3/2)."""
    knots = np.asarray(knots, dtype=np.float64)
    assert knots.ndim == 1 and len(knots) >= 3 and np.all(np.diff(knots) > 0)
    u_kn = _warp_time_covid(knots, stretch=covid_stretch)
    K_uu = _eval_temporal_kernel_1d(u_kn, u_kn, kernel, lengthscale)
    K_uu = 0.5 * (K_uu + K_uu.T) + 1e-8 * np.eye(len(knots))
    eigvals, eigvecs = np.linalg.eigh(K_uu)
    eigvals = np.maximum(eigvals, 1e-10)
    whitener = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T

    # Compute exact training-weighted mean of b(t) -> orthonormal zero-mean nullspace Q_T
    u_tr = _warp_time_covid(tr_years, stretch=covid_stretch)
    # Chunked mean for low memory even on 2.72M rows
    b_sum = np.zeros(len(knots), dtype=np.float64)
    n_tr = len(u_tr)
    for s in range(0, n_tr, 250000):
        e = min(s + 250000, n_tr)
        K_tu = _eval_temporal_kernel_1d(u_tr[s:e], u_kn, kernel, lengthscale)
        b_sum += (K_tu @ whitener).sum(axis=0, dtype=np.float64)
    b_mean = b_sum / max(float(n_tr), 1.0)
    q_time = weighted_zero_mean_nullspace(b_mean)
    return StationaryTemporalGPSpec(
        kernel=kernel,
        lengthscale=float(lengthscale),
        knots=knots,
        covid_stretch=float(covid_stretch),
        u_knots=u_kn,
        whitener=whitener,
        q_time=q_time,
    )


def _eval_unified_barrier_spatial(
    xy: np.ndarray,
    lm: np.ndarray,
    spec: dict[str, Any],
) -> np.ndarray:
    """Evaluate unified barrier-partitioned NYC spatial GP basis [MN, BK/QN, RI] projected by citywide Q_S."""
    phi_mn = _eval_masked_matern32(
        xy,
        lm == 0,
        spec["mn_knots"],
        spec["mn_ls"],
        spec["mn_wh"],
        aniso_mn=spec["mn_aniso"],
    )
    phi_bk = _eval_masked_matern32(
        xy, lm == 1, spec["bk_knots"], spec["bk_ls"], spec["bk_wh"], aniso_mn=None
    )
    phi_ri = (lm == 2).astype(np.float32)[:, None]
    raw = np.hstack([phi_mn, phi_bk, phi_ri])
    q_s = spec.get("q_space")
    if q_s is not None:
        return (raw @ q_s.astype(np.float32)).astype(np.float32)
    return raw


def _row_kronecker_chunked(
    Phi_s: np.ndarray,
    Psi_t: np.ndarray,
    mask: np.ndarray | None = None,
    chunk: int = 200000,
) -> np.ndarray:
    """Memory-bounded float32 row-wise Kronecker product: out[i, k*D + d] = Phi_s[i, k] * Psi_t[i, d]."""
    n, ks = Phi_s.shape
    dt = Psi_t.shape[1]
    out = np.empty((n, ks * dt), dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        ps = Phi_s[s:e]
        if mask is not None:
            ps = ps * mask[s:e, None]
        pt = Psi_t[s:e]
        out[s:e] = (ps[:, :, None] * pt[:, None, :]).reshape(e - s, ks * dt)
    return out


def _eval_masked_matern32(
    xy: np.ndarray,
    mask_bool: np.ndarray,
    knots: np.ndarray,
    lengthscale: float,
    whitener: np.ndarray,
    *,
    aniso_mn: tuple[float, float] | None = None,
    q_space: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate whitened (and optionally spatially zero-mean projected) 2D Matérn-3/2 GP basis on `mask_bool`."""
    n = len(xy)
    k = len(knots)
    k_out = q_space.shape[1] if q_space is not None else k
    out = np.zeros((n, k_out), dtype=np.float32)
    if k == 0 or not mask_bool.any():
        return out
    idx = np.where(mask_bool)[0]
    sub_xy = xy[idx]
    if aniso_mn is not None:
        sub_xy = rotate_mn_grid(
            sub_xy.astype(np.float64), l_across_ave=aniso_mn[0], l_along_ave=aniso_mn[1]
        ).astype(np.float32)
        ls_eff = 1.0
    else:
        sub_xy = sub_xy.astype(np.float32)
        ls_eff = lengthscale
    base = _matern32_basis(sub_xy, knots, lengthscale=ls_eff, whitener=whitener)
    if q_space is not None:
        base = (base @ q_space.astype(np.float32)).astype(np.float32)
    out[idx] = base
    return out


@dataclass
class SpatiotemporalDesignArtifact:
    variant: str
    col_names: list[str]
    col_groups: dict[str, str]
    prior_groups: list[PriorGroup]
    h_col_names: list[str]
    # Training temporal boundary (2026.0 for OOT-2026, 2027.0 for full/expA/expC)
    max_time_knot: float
    n_months: int
    # Lean core training-only state
    hood_names: list[str]
    bed_time_knots: np.ndarray
    boro_time_knots: np.ndarray
    sqft_mediator_table: dict[tuple[int, int, str], float]
    sqft_mediator_global: float
    unit_consensus_binary: pd.DataFrame
    unit_consensus_floor: pd.Series
    unit_consensus_log_sqft: pd.Series
    unit_durable_last_state: pd.DataFrame
    unit_means_3way: pd.DataFrame
    bldg_means_3way: pd.DataFrame
    hood_means_3way: pd.DataFrame
    bldg_means_unit: pd.DataFrame
    hood_means_unit: pd.DataFrame
    hood_means_bldg: pd.DataFrame
    icc_bldg_in_hood_3way: dict[str, float]
    icc_unit_in_bldg_3way: dict[str, float]
    icc_bldg_in_hood_unit: dict[str, float]
    global_means: dict[str, float]
    # Static spatial GP state (legacy Euclidean for ST0; Barrier + MN-Aniso for ST1-ST4)
    static_gp_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Spatiotemporal GP specs (ST0 legacy knots; ST2 separable; ST3/ST4 non-separable multi-scale + seas)
    st_gp_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    # ST4/ST5 discrete top neighborhoods for Hood x Time RW1
    top_hood_ids_st4: list[int] = field(default_factory=list)
    top_hood_names_st4: list[str] = field(default_factory=list)
    rw1_hood_spec: RW1TemporalSpec | None = None
    hood_q_space_st5: np.ndarray | None = (
        None  # optional block-orthogonal zero-mean spatial contrast for ST5
    )


def fit_spatiotemporal_artifact(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    variant: str,
    *,
    seed: int = 20261213,
) -> SpatiotemporalDesignArtifact:
    """Fit all zero-leakage lean-core + spatiotemporal basis parameters strictly on `train_mask`."""
    assert variant in VALID_ST_VARIANTS, (
        f"Unknown variant {variant}; expected one of {VALID_ST_VARIANTS}"
    )
    tr = df.loc[train_mask]
    d_tr = _derive_base_indicators_v3(tr)

    hood_df = (
        df[["hood_idx", "neighbourhood"]].drop_duplicates().sort_values("hood_idx")
    )
    hood_names = hood_df["neighbourhood"].tolist()

    # Determine training temporal upper boundary cleanly (2026.0 for OOT-2026, 2027.0 when 2026 is in train)
    yf_tr = 2014.0 + tr["day_since_2014"].to_numpy(dtype=np.float64) / 365.25
    max_yf_tr = float(np.quantile(yf_tr, 0.9999))
    max_time_knot = 2026.0 if max_yf_tr < 2026.05 else 2027.0

    # Clean non-geographic time knots (stop at max_time_knot so OOT-2026 has zero untrained spline knots!)
    bed_time_knots = np.linspace(
        2014.0, max_time_knot, 15 if max_time_knot <= 2026.0 else 16, dtype=np.float64
    )
    boro_time_knots = np.linspace(
        2014.0, max_time_knot, 25 if max_time_knot <= 2026.0 else 27, dtype=np.float64
    )

    # 1. Lean core: Sqft mediator expectation table (training only)
    sq_mask = tr["has_sqft"].to_numpy() == 1
    sq_tr = pd.DataFrame(
        {
            "bedrooms": tr["bedrooms"].to_numpy()[sq_mask],
            "fb_cap": np.minimum(tr["full_baths"].to_numpy()[sq_mask], 3),
            "boro": tr["boro"].to_numpy()[sq_mask],
            "log_sqft": tr["log_sqft"].to_numpy(dtype=np.float64)[sq_mask],
        }
    )
    sqft_mediator_global = float(sq_tr["log_sqft"].mean())
    grp_sq = sq_tr.groupby(["bedrooms", "fb_cap", "boro"])["log_sqft"].mean()
    sqft_mediator_table = {
        (int(k[0]), int(k[1]), str(k[2])): float(v) for k, v in grp_sq.items()
    }

    # 2. Lean core: Training-only physical unit consensus & causal durable forward-fill
    u_tr_idx = tr["unit_idx"].to_numpy()
    b_tr_idx = tr["bldg_idx"].to_numpy()
    h_tr_idx = tr["hood_idx"].to_numpy()

    u_bin_df = pd.DataFrame({c: d_tr[c] for c in FIXED_UNIT_CONSENSUS_BINARY_V3})
    u_bin_df["unit_idx"] = u_tr_idx
    u_bin_grp = u_bin_df.groupby("unit_idx")[FIXED_UNIT_CONSENSUS_BINARY_V3]
    u_bin_mean = u_bin_grp.mean()
    u_bin_max = u_bin_grp.max()
    u_bin_cnt = u_bin_grp.size()
    unit_consensus_binary = pd.DataFrame(
        np.where(
            u_bin_cnt.to_numpy()[:, None] >= 4,
            (u_bin_mean.to_numpy() >= 0.25),
            (u_bin_max.to_numpy() >= 0.5),
        ),
        index=u_bin_mean.index,
        columns=FIXED_UNIT_CONSENSUS_BINARY_V3,
        dtype=np.float32,
    )

    fl_tr = tr["floor_num"].to_numpy(dtype=np.float32)
    fl_ok = np.isfinite(fl_tr) & (fl_tr >= 0) & (fl_tr <= 110)
    unit_consensus_floor = (
        pd.Series(fl_tr[fl_ok], index=u_tr_idx[fl_ok])
        .groupby(level=0)
        .median()
        .astype(np.float32)
    )

    sq_tr_all = tr["log_sqft"].to_numpy(dtype=np.float32)
    unit_consensus_log_sqft = (
        pd.Series(sq_tr_all[sq_mask], index=u_tr_idx[sq_mask])
        .groupby(level=0)
        .median()
        .astype(np.float32)
    )

    dur_df = pd.DataFrame({c: d_tr[c] for c in DURABLE_UPGRADE_COLS_V3})
    dur_df["unit_idx"] = u_tr_idx
    dur_df["day"] = tr["day_since_2014"].to_numpy()
    dur_df["_pos"] = np.arange(len(tr))
    dur_sorted = dur_df.sort_values(["unit_idx", "day", "_pos"])
    for c in DURABLE_UPGRADE_COLS_V3:
        dur_sorted[c] = dur_sorted.groupby("unit_idx")[c].cummax()
    unit_durable_last_state = (
        dur_sorted.groupby("unit_idx")[DURABLE_UPGRADE_COLS_V3]
        .last()
        .astype(np.float32)
    )
    dur_ff = dur_sorted.sort_values("_pos")
    for c in DURABLE_UPGRADE_COLS_V3:
        d_tr[c] = dur_ff[c].to_numpy(dtype=np.float32)

    u_cons_aligned = unit_consensus_binary.reindex(u_tr_idx)
    for c in FIXED_UNIT_CONSENSUS_BINARY_V3:
        d_tr[c] = u_cons_aligned[c].to_numpy(dtype=np.float32)

    # 3. Lean core: Mundlak group means & exact Bayesian ICC shrinkage weights (training only)
    tmp_3w = pd.DataFrame({c: d_tr[c] for c in LEAN_MUNDLAK_3WAY_COLS})
    tmp_3w["unit_idx"] = u_tr_idx
    tmp_3w["bldg_idx"] = b_tr_idx
    tmp_3w["hood_idx"] = h_tr_idx
    unit_means_3way = (
        tmp_3w.groupby("unit_idx")[LEAN_MUNDLAK_3WAY_COLS].mean().astype(np.float32)
    )
    bldg_means_3way = (
        tmp_3w.groupby("bldg_idx")[LEAN_MUNDLAK_3WAY_COLS].mean().astype(np.float32)
    )
    hood_means_3way = (
        tmp_3w.groupby("hood_idx")[LEAN_MUNDLAK_3WAY_COLS].mean().astype(np.float32)
    )

    icc_bldg_3w: dict[str, float] = {}
    icc_unit_3w: dict[str, float] = {}
    global_means: dict[str, float] = {}
    hm3_al = hood_means_3way.reindex(h_tr_idx)
    bm3_al = bldg_means_3way.reindex(b_tr_idx)
    um3_al = unit_means_3way.reindex(u_tr_idx)
    for c in LEAN_MUNDLAK_3WAY_COLS:
        v = d_tr[c]
        global_means[c] = float(np.mean(v))
        icc_bldg_3w[c] = _compute_icc_shrinkage(
            v, bm3_al[c].to_numpy(), hm3_al[c].to_numpy()
        )
        icc_unit_3w[c] = _compute_icc_shrinkage(
            v, um3_al[c].to_numpy(), bm3_al[c].to_numpy()
        )

    fb_all = np.minimum(tr["full_baths"].to_numpy(), 3)
    bed_all = tr["bedrooms"].to_numpy()
    boro_all = tr["boro"].to_numpy()
    exp_sq = np.array(
        [
            sqft_mediator_table.get((int(b), int(f), str(bo)), sqft_mediator_global)
            for b, f, bo in zip(bed_all, fb_all, boro_all)
        ],
        dtype=np.float32,
    )
    lsq_u_tr = unit_consensus_log_sqft.reindex(u_tr_idx).to_numpy(dtype=np.float32)
    has_sq_u_tr = np.isfinite(lsq_u_tr)
    lsq_resid = np.where(
        has_sq_u_tr, np.clip(lsq_u_tr - exp_sq, -1.5, 1.5), 0.0
    ).astype(np.float32)
    d_tr["has_sqft"] = has_sq_u_tr.astype(np.float32)

    ub_cols = LEAN_MUNDLAK_UNIT_TO_BLDG_COLS + ["log_sqft_resid"]
    tmp_ub = pd.DataFrame({c: d_tr[c] for c in LEAN_MUNDLAK_UNIT_TO_BLDG_COLS})
    tmp_ub["log_sqft_resid"] = lsq_resid
    tmp_ub["bldg_idx"] = b_tr_idx
    tmp_ub["hood_idx"] = h_tr_idx
    bldg_means_unit = tmp_ub.groupby("bldg_idx")[ub_cols].mean().astype(np.float32)
    hood_means_unit = tmp_ub.groupby("hood_idx")[ub_cols].mean().astype(np.float32)

    icc_bldg_unit: dict[str, float] = {}
    hmu_al = hood_means_unit.reindex(h_tr_idx)
    bmu_al = bldg_means_unit.reindex(b_tr_idx)
    for c in ub_cols:
        v = lsq_resid if c == "log_sqft_resid" else d_tr[c]
        global_means[c] = float(np.mean(v))
        icc_bldg_unit[c] = _compute_icc_shrinkage(
            v, bmu_al[c].to_numpy(), hmu_al[c].to_numpy()
        )

    tmp_bh = pd.DataFrame({c: d_tr[c] for c in LEAN_MUNDLAK_BLDG_TO_HOOD_COLS})
    tmp_bh["bldg_idx"] = b_tr_idx
    tmp_bh["hood_idx"] = h_tr_idx
    hood_means_bldg = (
        tmp_bh.drop_duplicates("bldg_idx")
        .groupby("hood_idx")[LEAN_MUNDLAK_BLDG_TO_HOOD_COLS]
        .mean()
        .astype(np.float32)
    )
    for c in LEAN_MUNDLAK_BLDG_TO_HOOD_COLS:
        global_means[f"hood__{c}"] = float(hood_means_bldg[c].mean())

    # 4. Spatial & Spatiotemporal Knot Placement (strictly on training unique buildings!)
    b_df = tr[["bldg_idx", "x_km", "y_km", "boro", "neighbourhood"]].drop_duplicates(
        "bldg_idx"
    )
    b_xy = b_df[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    b_lm = classify_landmass(b_df["boro"].to_numpy(), b_df["neighbourhood"].to_numpy())
    mn_xy = b_xy[b_lm == 0]
    bkqn_xy = b_xy[b_lm == 1]

    static_gp_specs: dict[str, dict[str, Any]] = {}
    st_gp_specs: dict[str, dict[str, Any]] = {}
    top_hood_ids_st4: list[int] = []
    top_hood_names_st4: list[str] = []
    rw1_hood_spec: RW1TemporalSpec | None = None
    hood_q_space_st5: np.ndarray | None = None

    if variant == "ST0_legacy_3era":
        # Legacy Euclidean 3-scale GP (total = 500 static knots) + 45-knot 3-era ramp
        for name, k, ls, sd_off in [
            ("sp_coarse", 80, 2.50, 1),
            ("sp_medium", 180, 0.70, 2),
            ("sp_micro", 240, 0.25, 3),
        ]:
            kn = _kmeans_knots(b_xy, k=k, seed=seed + sd_off)
            static_gp_specs[name] = {
                "landmass": -1,  # all NYC Euclidean
                "knots": kn,
                "lengthscale": ls,
                "whitener": _matern32_whitener(kn, lengthscale=ls),
                "aniso_mn": None,
            }
        kn_spt = _kmeans_knots(b_xy, k=45, seed=seed + 10)
        st_gp_specs["legacy_3era"] = {
            "landmass": -1,
            "knots": kn_spt,
            "lengthscale": 3.0,
            "whitener": _matern32_whitener(kn_spt, lengthscale=3.0),
            "aniso_mn": None,
        }
    else:
        # Static 500-knot spatial field:
        #   - ST1..ST4: Pure hard East-River barrier at all 3 scales (220 MN + 280 BK/QN)
        #   - ST5: Hybrid Shared-Macro NYC coarse GP (60 knots, l=2.8km, bridging Wall St/Midtown -> DUMBO/LIC)
        #          + Strict Barrier-Local Medium & Micro GPs (200 MN aniso + 240 BK/QN = 500 total knots!)
        if variant == "ST5_hybrid_doubly_centered" or variant in PURE_GP_VARIANTS:
            kn_nyc_c = _kmeans_knots(b_xy, k=60, seed=seed + 11)
            static_gp_specs["sp_nyc_coarse"] = {
                "landmass": -1,
                "knots": kn_nyc_c,
                "lengthscale": 2.8,
                "whitener": _matern32_whitener(kn_nyc_c, lengthscale=2.8),
                "aniso_mn": None,
            }
        else:
            kn_mn_c = _kmeans_knots(mn_xy, k=20, seed=seed + 11)
            static_gp_specs["sp_mn_coarse"] = {
                "landmass": 0,
                "knots": kn_mn_c,
                "lengthscale": 2.0,
                "whitener": _matern32_whitener(kn_mn_c, lengthscale=2.0),
                "aniso_mn": None,
            }
            kn_bk_c = _kmeans_knots(bkqn_xy, k=40, seed=seed + 14)
            static_gp_specs["sp_bkqn_coarse"] = {
                "landmass": 1,
                "knots": kn_bk_c,
                "lengthscale": 2.50,
                "whitener": _matern32_whitener(kn_bk_c, lengthscale=2.50),
                "aniso_mn": None,
            }

        mn_med_sc = rotate_mn_grid(mn_xy, l_across_ave=0.28, l_along_ave=0.90)
        kn_mn_m = _kmeans_knots(mn_med_sc, k=80, seed=seed + 12)
        static_gp_specs["sp_mn_med_aniso"] = {
            "landmass": 0,
            "knots": kn_mn_m,
            "lengthscale": 1.0,
            "whitener": _matern32_whitener(kn_mn_m, lengthscale=1.0),
            "aniso_mn": (0.28, 0.90),
        }
        mn_mic_sc = rotate_mn_grid(mn_xy, l_across_ave=0.14, l_along_ave=0.45)
        kn_mn_u = _kmeans_knots(mn_mic_sc, k=120, seed=seed + 13)
        static_gp_specs["sp_mn_micro_aniso"] = {
            "landmass": 0,
            "knots": kn_mn_u,
            "lengthscale": 1.0,
            "whitener": _matern32_whitener(kn_mn_u, lengthscale=1.0),
            "aniso_mn": (0.14, 0.45),
        }
        for name, k, ls, sd_off in [
            ("sp_bkqn_medium", 110, 0.75, 15),
            ("sp_bkqn_micro", 130, 0.30, 16),
        ]:
            kn = _kmeans_knots(bkqn_xy, k=k, seed=seed + sd_off)
            static_gp_specs[name] = {
                "landmass": 1,
                "knots": kn,
                "lengthscale": ls,
                "whitener": _matern32_whitener(kn, lengthscale=ls),
                "aniso_mn": None,
            }

        if variant == "ST2_separable_kronecker_rw1":
            # Separable Kronecker barrier-aware ST-GP: 50 spatial knots (20 MN + 30 BK/QN) x break-aware RW1
            t_sep = [
                2014.0,
                2015.0,
                2016.0,
                2017.0,
                2018.0,
                2019.0,
                2019.5,
                2020.0,
                2020.5,
                2021.0,
                2021.5,
                2022.0,
                2022.5,
                2023.0,
                2024.0,
                2025.0,
                2026.0,
            ]
            if max_time_knot > 2026.05:
                t_sep.append(2027.0)
            rw1_sep = make_rw1_temporal_spec(
                np.array(t_sep), break_window=(2020.0, 2021.5), break_weight=0.20
            )
            kn_st_mn = _kmeans_knots(mn_xy, k=20, seed=seed + 21)
            kn_st_bk = _kmeans_knots(bkqn_xy, k=30, seed=seed + 22)
            st_gp_specs["st_sep_mn"] = {
                "landmass": 0,
                "knots": kn_st_mn,
                "lengthscale": 1.8,
                "whitener": _matern32_whitener(kn_st_mn, lengthscale=1.8),
                "aniso_mn": None,
                "rw1": rw1_sep,
            }
            st_gp_specs["st_sep_bkqn"] = {
                "landmass": 1,
                "knots": kn_st_bk,
                "lengthscale": 2.3,
                "whitener": _matern32_whitener(kn_st_bk, lengthscale=2.3),
                "aniso_mn": None,
                "rw1": rw1_sep,
            }

        elif variant in (
            "ST3_nonsep_multiscale_seas",
            "ST4_nonsep_hood_stkrig",
            "ST5_hybrid_doubly_centered",
        ):
            # Helper for ST5 exact spatial zero-mean contrast Q_S (orthogonalizing S_st against monthly & boro trends!)
            tr_xy = np.column_stack(
                [
                    tr["x_km"].to_numpy(dtype=np.float32),
                    tr["y_km"].to_numpy(dtype=np.float32),
                ]
            )
            tr_lm = classify_landmass(
                tr["boro"].to_numpy(), tr["neighbourhood"].to_numpy()
            )
            do_double_center = variant == "ST5_hybrid_doubly_centered"

            def _make_q_space(
                lm_code: int,
                kn: np.ndarray,
                ls: float,
                wh: np.ndarray,
                aniso: tuple[float, float] | None,
            ) -> np.ndarray | None:
                if not do_double_center:
                    return None
                m_lm = tr_lm == lm_code
                phi_tr = _eval_masked_matern32(tr_xy, m_lm, kn, ls, wh, aniso_mn=aniso)
                w_mean = phi_tr[m_lm].mean(axis=0, dtype=np.float64)
                return weighted_zero_mean_nullspace(w_mean)

            # Band 1: Macro-Fast Waves (high-res quarterly COVID + semi-annual 2019-2026!)
            t_fast = [
                2014.0,
                2015.0,
                2016.0,
                2017.0,
                2018.0,
                2019.0,
                2019.5,
                2020.0,
                2020.25,
                2020.5,
                2020.75,
                2021.0,
                2021.5,
                2022.0,
                2022.5,
                2023.0,
                2023.5,
                2024.0,
                2024.5,
                2025.0,
                2025.5,
                2026.0,
            ]
            if max_time_knot > 2026.05:
                t_fast.extend([2026.5, 2027.0])
            rw1_fast = make_rw1_temporal_spec(
                np.array(t_fast), break_window=(2020.0, 2021.5), break_weight=0.20
            )
            kn_fast_mn = _kmeans_knots(mn_xy, k=10, seed=seed + 31)
            wh_fast_mn = _matern32_whitener(kn_fast_mn, lengthscale=2.2)
            kn_fast_bk = _kmeans_knots(bkqn_xy, k=14, seed=seed + 32)
            wh_fast_bk = _matern32_whitener(kn_fast_bk, lengthscale=3.0)
            qs_fast_mn = _make_q_space(0, kn_fast_mn, 2.2, wh_fast_mn, None)
            qs_fast_bk = _make_q_space(1, kn_fast_bk, 3.0, wh_fast_bk, None)
            st_gp_specs["st_fast_mn"] = {
                "landmass": 0,
                "knots": kn_fast_mn,
                "lengthscale": 2.2,
                "whitener": wh_fast_mn,
                "aniso_mn": None,
                "rw1": rw1_fast,
                "q_space": qs_fast_mn,
            }
            st_gp_specs["st_fast_bkqn"] = {
                "landmass": 1,
                "knots": kn_fast_bk,
                "lengthscale": 3.0,
                "whitener": wh_fast_bk,
                "aniso_mn": None,
                "rw1": rw1_fast,
                "q_space": qs_fast_bk,
            }

            # Band 2: Meso-Slow Gentrification (finer spatial scale x biennial smooth RW1!)
            t_slow = [2014.0, 2016.0, 2018.0, 2020.0, 2022.0, 2024.0, 2026.0]
            if max_time_knot > 2026.05:
                t_slow.append(2027.0)
            rw1_slow = make_rw1_temporal_spec(
                np.array(t_slow), break_window=(2020.0, 2021.5), break_weight=0.50
            )
            mn_slow_sc = rotate_mn_grid(mn_xy, l_across_ave=0.45, l_along_ave=1.10)
            kn_slow_mn = _kmeans_knots(mn_slow_sc, k=24, seed=seed + 33)
            wh_slow_mn = _matern32_whitener(kn_slow_mn, lengthscale=1.0)
            kn_slow_bk = _kmeans_knots(bkqn_xy, k=40, seed=seed + 34)
            wh_slow_bk = _matern32_whitener(kn_slow_bk, lengthscale=1.0)
            st_gp_specs["st_slow_mn"] = {
                "landmass": 0,
                "knots": kn_slow_mn,
                "lengthscale": 1.0,
                "whitener": wh_slow_mn,
                "aniso_mn": (0.45, 1.10),
                "rw1": rw1_slow,
                "q_space": _make_q_space(0, kn_slow_mn, 1.0, wh_slow_mn, (0.45, 1.10)),
            }
            st_gp_specs["st_slow_bkqn"] = {
                "landmass": 1,
                "knots": kn_slow_bk,
                "lengthscale": 1.0,
                "whitener": wh_slow_bk,
                "aniso_mn": None,
                "rw1": rw1_slow,
                "q_space": _make_q_space(1, kn_slow_bk, 1.0, wh_slow_bk, None),
            }

            # Band 3: Spatially-Varying Seasonality GP (doubly centered in ST5 so orthogonal to boro seasonality!)
            st_gp_specs["st_seas_mn"] = {
                "landmass": 0,
                "knots": kn_fast_mn,
                "lengthscale": 2.2,
                "whitener": wh_fast_mn,
                "aniso_mn": None,
                "q_space": qs_fast_mn,
            }
            st_gp_specs["st_seas_bkqn"] = {
                "landmass": 1,
                "knots": kn_fast_bk,
                "lengthscale": 3.0,
                "whitener": wh_fast_bk,
                "aniso_mn": None,
                "q_space": qs_fast_bk,
            }

            if variant in ("ST4_nonsep_hood_stkrig", "ST5_hybrid_doubly_centered"):
                # Band 4: Discrete Neighborhood x Time Residual RW1 (top 85 training hoods + Roosevelt Island)
                h_cnt = tr.groupby("hood_idx").size().sort_values(ascending=False)
                top_ids = [int(h) for h in h_cnt.head(85).index.tolist()]
                ri_rows = hood_df.loc[
                    hood_df["neighbourhood"] == "Roosevelt Island", "hood_idx"
                ]
                if len(ri_rows):
                    ri_id = int(ri_rows.iloc[0])
                    if ri_id not in top_ids:
                        top_ids.append(ri_id)
                top_hood_ids_st4 = sorted(top_ids)
                id_to_nm = dict(
                    zip(hood_df["hood_idx"].astype(int), hood_df["neighbourhood"])
                )
                top_hood_names_st4 = [id_to_nm[i] for i in top_hood_ids_st4]
                rw1_hood_spec = rw1_slow
                if do_double_center:
                    # Block-orthogonal spatial contrast Q_H (zero listing-weighted mean on MN & on BK/QN; RI free!)
                    h_boro = tr.groupby("hood_idx")["boro"].first().to_dict()
                    n_th = len(top_hood_ids_st4)
                    mn_pos = [
                        i
                        for i, hid in enumerate(top_hood_ids_st4)
                        if h_boro.get(hid) == "MN"
                        and id_to_nm[hid] != "Roosevelt Island"
                    ]
                    bk_pos = [
                        i
                        for i, hid in enumerate(top_hood_ids_st4)
                        if h_boro.get(hid) in ("BK", "QN")
                    ]
                    ri_pos = [
                        i
                        for i, hid in enumerate(top_hood_ids_st4)
                        if id_to_nm[hid] == "Roosevelt Island"
                    ]
                    cols_q = []
                    for pos_grp in (mn_pos, bk_pos):
                        if len(pos_grp) >= 2:
                            wts = np.array(
                                [
                                    float(h_cnt.get(top_hood_ids_st4[i], 1.0))
                                    for i in pos_grp
                                ],
                                dtype=np.float64,
                            )
                            q_sub = weighted_zero_mean_nullspace(wts)
                            full_q = np.zeros((n_th, q_sub.shape[1]), dtype=np.float64)
                            full_q[pos_grp, :] = q_sub
                            cols_q.append(full_q)
                    for r_i in ri_pos:
                        v_ri = np.zeros((n_th, 1), dtype=np.float64)
                        v_ri[r_i, 0] = 1.0
                        cols_q.append(v_ri)
                    hood_q_space_st5 = np.hstack(cols_q)

        elif variant in PURE_GP_VARIANTS:
            # 100% Pure Continuous Spatiotemporal GP (ZERO discrete hood REs, ZERO boro x time splines!)
            # Unified barrier-partitioned spatial bases [MN, BK/QN, RI] with exact 1-DOF citywide zero-mean Q_S
            # so Manhattan vs BK/QN macro waves live 100% inside the GP while staying strictly orthogonal to
            # `core_monthly_trend[t]`!
            tr_xy = np.column_stack(
                [
                    tr["x_km"].to_numpy(dtype=np.float32),
                    tr["y_km"].to_numpy(dtype=np.float32),
                ]
            )
            tr_lm = classify_landmass(
                tr["boro"].to_numpy(), tr["neighbourhood"].to_numpy()
            )

            def _fit_unified_q_space(
                kn_mn: np.ndarray,
                ls_mn: float,
                wh_mn: np.ndarray,
                aniso_mn: tuple[float, float] | None,
                kn_bk: np.ndarray,
                ls_bk: float,
                wh_bk: np.ndarray,
            ) -> np.ndarray:
                tmp_spec = {
                    "mn_knots": kn_mn,
                    "mn_ls": ls_mn,
                    "mn_wh": wh_mn,
                    "mn_aniso": aniso_mn,
                    "bk_knots": kn_bk,
                    "bk_ls": ls_bk,
                    "bk_wh": wh_bk,
                    "q_space": None,
                }
                phi_raw = _eval_unified_barrier_spatial(tr_xy, tr_lm, tmp_spec)
                w_mean = phi_raw.mean(axis=0, dtype=np.float64)
                return weighted_zero_mean_nullspace(w_mean)

            # Temporal knot grids: identical across GP1 (RW1), GP2 (Matérn-1/2 OU), GP3 (Matérn-3/2)!
            # Fast: semi-annual 2014..2026 + quarterly across 2020 COVID shock
            t_fast = [
                2014.0,
                2014.5,
                2015.0,
                2015.5,
                2016.0,
                2016.5,
                2017.0,
                2017.5,
                2018.0,
                2018.5,
                2019.0,
                2019.5,
                2020.0,
                2020.25,
                2020.5,
                2020.75,
                2021.0,
                2021.5,
                2022.0,
                2022.5,
                2023.0,
                2023.5,
                2024.0,
                2024.5,
                2025.0,
                2025.5,
                2026.0,
            ]
            if max_time_knot > 2026.05:
                t_fast.extend([2026.5, 2027.0])
            t_slow = [2014.0, 2016.0, 2018.0, 2020.0, 2022.0, 2024.0, 2026.0]
            if max_time_knot > 2026.05:
                t_slow.append(2027.0)

            if variant == "GP1_pure_rw1":
                temp_fast: Any = make_rw1_temporal_spec(
                    np.array(t_fast), break_window=(2020.0, 2021.5), break_weight=0.20
                )
                temp_slow: Any = make_rw1_temporal_spec(
                    np.array(t_slow), break_window=(2020.0, 2021.5), break_weight=0.50
                )
            elif variant == "GP2_pure_matern12_ou":
                temp_fast = make_stationary_temporal_gp_spec(
                    np.array(t_fast),
                    yf_tr,
                    kernel="matern12",
                    lengthscale=0.85,
                    covid_stretch=2.0,
                )
                temp_slow = make_stationary_temporal_gp_spec(
                    np.array(t_slow),
                    yf_tr,
                    kernel="matern12",
                    lengthscale=4.50,
                    covid_stretch=1.35,
                )
            elif variant == "GP3_pure_matern32":
                temp_fast = make_stationary_temporal_gp_spec(
                    np.array(t_fast),
                    yf_tr,
                    kernel="matern32",
                    lengthscale=0.70,
                    covid_stretch=2.0,
                )
                temp_slow = make_stationary_temporal_gp_spec(
                    np.array(t_slow),
                    yf_tr,
                    kernel="matern32",
                    lengthscale=4.50,
                    covid_stretch=1.35,
                )
            else:
                raise ValueError(variant)

            kn_fast_mn = _kmeans_knots(mn_xy, k=10, seed=seed + 31)
            wh_fast_mn = _matern32_whitener(kn_fast_mn, lengthscale=2.2)
            kn_fast_bk = _kmeans_knots(bkqn_xy, k=14, seed=seed + 32)
            wh_fast_bk = _matern32_whitener(kn_fast_bk, lengthscale=3.0)
            qs_fast = _fit_unified_q_space(
                kn_fast_mn, 2.2, wh_fast_mn, None, kn_fast_bk, 3.0, wh_fast_bk
            )

            mn_slow_sc = rotate_mn_grid(mn_xy, l_across_ave=0.45, l_along_ave=1.10)
            kn_slow_mn = _kmeans_knots(mn_slow_sc, k=24, seed=seed + 33)
            wh_slow_mn = _matern32_whitener(kn_slow_mn, lengthscale=1.0)
            kn_slow_bk = _kmeans_knots(bkqn_xy, k=40, seed=seed + 34)
            wh_slow_bk = _matern32_whitener(kn_slow_bk, lengthscale=1.0)
            qs_slow = _fit_unified_q_space(
                kn_slow_mn, 1.0, wh_slow_mn, (0.45, 1.10), kn_slow_bk, 1.0, wh_slow_bk
            )

            st_gp_specs["gp_fast"] = {
                "unified_barrier": True,
                "mn_knots": kn_fast_mn,
                "mn_ls": 2.2,
                "mn_wh": wh_fast_mn,
                "mn_aniso": None,
                "bk_knots": kn_fast_bk,
                "bk_ls": 3.0,
                "bk_wh": wh_fast_bk,
                "q_space": qs_fast,
                "temporal_spec": temp_fast,
            }
            st_gp_specs["gp_slow"] = {
                "unified_barrier": True,
                "mn_knots": kn_slow_mn,
                "mn_ls": 1.0,
                "mn_wh": wh_slow_mn,
                "mn_aniso": (0.45, 1.10),
                "bk_knots": kn_slow_bk,
                "bk_ls": 1.0,
                "bk_wh": wh_slow_bk,
                "q_space": qs_slow,
                "temporal_spec": temp_slow,
            }
            st_gp_specs["gp_seas"] = {
                "unified_barrier": True,
                "mn_knots": kn_fast_mn,
                "mn_ls": 2.2,
                "mn_wh": wh_fast_mn,
                "mn_aniso": None,
                "bk_knots": kn_fast_bk,
                "bk_ls": 3.0,
                "bk_wh": wh_fast_bk,
                "q_space": qs_fast,
            }

    return SpatiotemporalDesignArtifact(
        variant=variant,
        col_names=[],
        col_groups={},
        prior_groups=[],
        h_col_names=[],
        max_time_knot=max_time_knot,
        n_months=156,
        hood_names=hood_names,
        bed_time_knots=bed_time_knots,
        boro_time_knots=boro_time_knots,
        sqft_mediator_table=sqft_mediator_table,
        sqft_mediator_global=sqft_mediator_global,
        unit_consensus_binary=unit_consensus_binary,
        unit_consensus_floor=unit_consensus_floor,
        unit_consensus_log_sqft=unit_consensus_log_sqft,
        unit_durable_last_state=unit_durable_last_state,
        unit_means_3way=unit_means_3way,
        bldg_means_3way=bldg_means_3way,
        hood_means_3way=hood_means_3way,
        bldg_means_unit=bldg_means_unit,
        hood_means_unit=hood_means_unit,
        hood_means_bldg=hood_means_bldg,
        icc_bldg_in_hood_3way=icc_bldg_3w,
        icc_unit_in_bldg_3way=icc_unit_3w,
        icc_bldg_in_hood_unit=icc_bldg_unit,
        global_means=global_means,
        static_gp_specs=static_gp_specs,
        st_gp_specs=st_gp_specs,
        top_hood_ids_st4=top_hood_ids_st4,
        top_hood_names_st4=top_hood_names_st4,
        rw1_hood_spec=rw1_hood_spec,
        hood_q_space_st5=hood_q_space_st5,
    )


def transform_spatiotemporal_design(
    df: pd.DataFrame,
    art: SpatiotemporalDesignArtifact,
    *,
    is_training: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct lean-core + spatiotemporal design matrix Z (N x P, float32) and pre-treatment H (N x Q)."""
    n = len(df)
    d = _derive_base_indicators_v3(df)
    uidx = df["unit_idx"].to_numpy()
    bidx = df["bldg_idx"].to_numpy()
    hidx = df["hood_idx"].to_numpy()

    # Apply training-only physical unit consensus
    u_cons_df = art.unit_consensus_binary.reindex(uidx)
    for c in FIXED_UNIT_CONSENSUS_BINARY_V3:
        uc = u_cons_df[c].to_numpy(dtype=np.float32)
        d[c] = np.where(np.isfinite(uc), uc, d[c]).astype(np.float32)
    d["private_outdoor_other"] = np.clip(
        d["private_outdoor"]
        - np.maximum.reduce(
            [
                d["balcony"],
                d["terrace"],
                d["private_garden"],
                d["private_roof"],
                d["patio"],
            ]
        ),
        0.0,
        1.0,
    )

    # Causal forward-fill for durable appliance upgrades
    if is_training:
        dur_df = pd.DataFrame({c: d[c] for c in DURABLE_UPGRADE_COLS_V3})
        dur_df["unit_idx"] = uidx
        dur_df["day"] = df["day_since_2014"].to_numpy()
        dur_df["_pos"] = np.arange(n)
        dur_s = dur_df.sort_values(["unit_idx", "day", "_pos"])
        for c in DURABLE_UPGRADE_COLS_V3:
            dur_s[c] = dur_s.groupby("unit_idx")[c].cummax()
        dur_ff = dur_s.sort_values("_pos")
        for c in DURABLE_UPGRADE_COLS_V3:
            d[c] = dur_ff[c].to_numpy(dtype=np.float32)
    else:
        last_dur = art.unit_durable_last_state.reindex(uidx)
        for c in DURABLE_UPGRADE_COLS_V3:
            ld = last_dur[c].to_numpy(dtype=np.float32)
            d[c] = np.where(np.isfinite(ld), np.maximum(ld, d[c]), d[c]).astype(
                np.float32
            )

    blocks: list[np.ndarray] = []
    col_names: list[str] = []
    col_groups: dict[str, str] = {}
    prior_groups: list[PriorGroup] = []
    cursor = 0

    def add_block(
        group_name: str,
        names: list[str],
        mat: np.ndarray,
        *,
        precision_template: np.ndarray | None = None,
        rank: float | None = None,
        learn_lambda: bool = True,
        init_lambda: float = 10.0,
        prior_a: float = 1.5,
        prior_b: float = 0.02,
    ) -> None:
        nonlocal cursor
        mat32 = np.ascontiguousarray(mat, dtype=np.float32)
        assert mat32.shape == (n, len(names)), (
            f"Shape mismatch in {group_name}: {mat32.shape} vs {len(names)}"
        )
        assert np.isfinite(mat32).all(), f"Non-finite entries in {group_name}"
        blocks.append(mat32)
        for nm in names:
            col_names.append(nm)
            col_groups[nm] = group_name
        dim = len(names)
        if precision_template is None:
            P_t = np.eye(dim, dtype=np.float64)
            rk = float(dim) if rank is None else rank
        else:
            P_t = precision_template
            rk = float(np.linalg.matrix_rank(P_t)) if rank is None else rank
        prior_groups.append(
            PriorGroup(
                group_name,
                cursor,
                cursor + dim,
                P_t,
                rk,
                learn_lambda,
                init_lambda,
                prior_a,
                prior_b,
            )
        )
        cursor += dim

    # =========================================================================
    # PART A: IDENTICAL LEAN NON-GEOGRAPHIC STRUCTURAL CONTROL CORE (~340 cols)
    # =========================================================================
    on_day_dt = pd.to_datetime(df["on_day"])
    post_fare = (on_day_dt >= pd.Timestamp("2025-06-11")).to_numpy(dtype=np.float32)
    pre_fare_nofee = np.nan_to_num(
        df["pre_fare_nofee_combined_share"].to_numpy(dtype=np.float32), nan=0.35
    )
    pre_fare_feed = np.nan_to_num(
        df["pre_fare_feed_share"].to_numpy(dtype=np.float32), nan=0.25
    )
    has_pre_fare_hist = (df["pre_fare_n"].fillna(0).to_numpy() >= 3).astype(np.float32)
    fare_fee_exposure = (1.0 - pre_fare_nofee) * has_pre_fare_hist
    post_hstpa = (df["period"] >= pd.Timestamp("2019-07-01")).to_numpy(dtype=np.float32)

    day_since_2014 = df["day_since_2014"].to_numpy(dtype=np.float64)
    year_float = 2014.0 + day_since_2014 / 365.25
    pre_2014_slope = np.minimum(year_float - 2014.0, 0.0).astype(np.float32)

    b0_cols = [
        ("intercept", np.ones(n, dtype=np.float32)),
        ("pre_2014_trend", pre_2014_slope),
        ("post_fare_act_step", post_fare),
        ("fare_act_x_fee_exposure", post_fare * fare_fee_exposure),
        ("fare_act_x_pre_feed", post_fare * pre_fare_feed * has_pre_fare_hist),
        ("fare_act_x_no_hist", post_fare * (1.0 - has_pre_fare_hist)),
        ("post_hstpa_x_stat_rs", post_hstpa * d["statutory_rs_eligible"]),
    ]
    add_block(
        "core_macro_breaks",
        [c[0] for c in b0_cols],
        np.column_stack([c[1] for c in b0_cols]),
        learn_lambda=False,
        init_lambda=0.0625,
    )

    # Citywide Monthly Rent Index (break-aware RW2, anchored at 2019-01 = month_idx 60)
    m_idx = np.clip(df["month_idx"].to_numpy(dtype=np.int32), 0, art.n_months - 1)
    M_mat = np.zeros((n, art.n_months), dtype=np.float32)
    M_mat[np.arange(n), m_idx] = 1.0
    keep_m = [i for i in range(art.n_months) if i != 60]
    P_rw2_red = _rw2_precision(
        art.n_months, break_indices=(74, 75, 76, 77, 137), break_weight=0.04, ridge=1e-4
    )[np.ix_(keep_m, keep_m)]
    add_block(
        "core_monthly_trend",
        [f"month_{2014 + i // 12}_{i % 12 + 1:02d}" for i in keep_m],
        M_mat[:, keep_m],
        precision_template=P_rw2_red,
        rank=float(len(keep_m) - 1),
        learn_lambda=True,
        init_lambda=250.0,
        prior_a=2.0,
        prior_b=0.01,
    )

    # Citywide Bedroom x Time smooth deviations (non-geographic WFH unit-size demand shifts)
    Tb_sp = _piecewise_linear_spline(year_float, art.bed_time_knots)
    kb_ref = int(np.argmin(np.abs(art.bed_time_knots - 2019.0)))
    kb_keep = [i for i in range(len(art.bed_time_knots)) if i != kb_ref]
    Tb_red = Tb_sp[:, kb_keep]
    br_cov_idx = int(np.argmin(np.abs(art.bed_time_knots - 2020.5)))
    P_bed1 = _rw2_precision(
        len(art.bed_time_knots),
        break_indices=(br_cov_idx - 1, br_cov_idx),
        break_weight=0.10,
        ridge=1e-3,
    )[np.ix_(kb_keep, kb_keep)]
    bed_specs = [
        ("bed0_t", d["bed_0"]),
        ("bed2_t", d["bed_2"]),
        ("bed3_t", d["bed_3"]),
        ("bed4p_t", d["bed_4plus"]),
    ]
    n_kb = len(kb_keep)
    P_bed_all = np.zeros(
        (len(bed_specs) * n_kb, len(bed_specs) * n_kb), dtype=np.float64
    )
    bed_mats, bed_names = [], []
    for si, (prefix, mult) in enumerate(bed_specs):
        bed_mats.append(Tb_red * mult[:, None])
        bed_names.extend([f"{prefix}_{art.bed_time_knots[ki]:.1f}" for ki in kb_keep])
        P_bed_all[si * n_kb : (si + 1) * n_kb, si * n_kb : (si + 1) * n_kb] = P_bed1
    add_block(
        "core_bed_time",
        bed_names,
        np.hstack(bed_mats),
        precision_template=P_bed_all,
        rank=float(len(bed_specs) * (n_kb - 1)),
        learn_lambda=True,
        init_lambda=120.0,
        prior_a=2.0,
        prior_b=0.02,
    )

    # Lean Physical Building & Unit Controls + Mundlak CRE (strictly ZERO geographic covariates!)
    ures = np.nan_to_num(df["pluto_units_res"].to_numpy(dtype=np.float32), nan=12.0)
    tfl = np.nan_to_num(df["total_floors"].to_numpy(dtype=np.float32), nan=5.0)
    log_u = (np.log1p(np.maximum(ures, 0.0)) - np.log1p(20.0)).astype(np.float32)
    log_f = (np.log1p(np.maximum(tfl, 0.0)) - np.log1p(5.0)).astype(np.float32)
    afh = df["avg_floor_height_ft"].to_numpy(dtype=np.float32)
    afh_c = np.where(np.isfinite(afh), np.clip(afh - 11.0, -4.0, 8.0), 0.0).astype(
        np.float32
    )
    rapu = df["res_area_per_unit"].to_numpy(dtype=np.float32)
    rapu_ok = np.isfinite(rapu) & (rapu > 0)
    log_rapu_c = np.where(
        rapu_ok,
        np.clip(np.log(np.where(rapu_ok, rapu, 850.0)) - np.log(850.0), -1.5, 2.0),
        0.0,
    ).astype(np.float32)

    phys_cols: list[tuple[str, np.ndarray]] = [
        # Building physical capital & regulation
        ("bldg_era_pre1900", d["era_pre1900"]),
        ("bldg_era_1900_1919", d["era_1900_1919"]),
        ("bldg_era_1946_1973", d["era_1946_1973"]),
        ("bldg_era_1974_1999", d["era_1974_1999"]),
        ("bldg_era_2000_2014", d["era_2000_2014"]),
        ("bldg_era_2015_plus", d["era_2015_plus"]),
        ("bldg_era_missing", d["era_missing"]),
        ("bldg_recent_alter", d["recent_major_alter"]),
        ("bldg_cls_D_elev", d["cls_D_elev"]),
        ("bldg_cls_R_condo", d["cls_R_condo"]),
        ("bldg_cls_B_2fam", d["cls_B_2fam"]),
        ("bldg_cls_A_1fam", d["cls_A_1fam"]),
        ("bldg_cls_S_mixed", d["cls_S_mixed"]),
        ("bldg_cls_other", d["cls_other"]),
        ("bldg_log1p_units", log_u),
        ("bldg_log1p_units_sq", (log_u * log_u * 0.25).astype(np.float32)),
        ("bldg_log1p_floors", log_f),
        ("bldg_log1p_floors_sq", (log_f * log_f * 0.25).astype(np.float32)),
        ("bldg_avg_floor_ht_ft", afh_c / 3.0),
        ("bldg_log_res_area_per_unit", log_rapu_c),
        ("bldg_has_ground_retail", d["has_ground_retail"]),
        ("bldg_elevator", d["bldg_elevator"]),
        ("bldg_doorman_full", d["bldg_doorman_full"]),
        ("bldg_doorman_part", d["bldg_share_doorman_part"]),
        ("bldg_doorman_virtual", d["bldg_doorman_virtual"]),
        ("bldg_concierge", d["bldg_concierge"]),
        ("bldg_gym", d["bldg_gym"]),
        ("bldg_pool", d["bldg_pool"]),
        ("bldg_roof_deck", d["bldg_roof_deck"]),
        ("bldg_shared_outdoor", d["bldg_shared_outdoor"]),
        ("bldg_laundry", d["bldg_laundry"]),
        ("bldg_live_in_super", d["bldg_live_in_super"]),
        ("bldg_parking", d["bldg_parking"]),
        ("bldg_package_room", d["bldg_package_room"]),
        ("bldg_bike_room", d["bldg_bike_room"]),
        ("reg_statutory_rs_eligible", d["statutory_rs_eligible"]),
        (
            "reg_bldg_rs_text_share",
            np.nan_to_num(df["bldg_rs_text_share"].to_numpy(dtype=np.float32), nan=0.0),
        ),
        (
            "reg_bldg_income_restr_share",
            np.nan_to_num(
                df["bldg_income_restricted_share"].to_numpy(dtype=np.float32), nan=0.0
            ),
        ),
        # Unit bedrooms & baths (borough-specific bed premiums kept clean since unit-size pricing differs across boros)
        ("unit_bed_0", d["bed_0"]),
        ("unit_bed_2", d["bed_2"]),
        ("unit_bed_3", d["bed_3"]),
        ("unit_bed_4", d["bed_4"]),
        ("unit_bed_5", d["bed_5"]),
        ("unit_bed_0_x_bk", d["bed_0"] * d["boro_bk"]),
        ("unit_bed_2_x_bk", d["bed_2"] * d["boro_bk"]),
        ("unit_bed_3_x_bk", d["bed_3"] * d["boro_bk"]),
        ("unit_bed_4p_x_bk", d["bed_4plus"] * d["boro_bk"]),
        ("unit_bed_0_x_qn", d["bed_0"] * d["boro_qn"]),
        ("unit_bed_2_x_qn", d["bed_2"] * d["boro_qn"]),
        ("unit_bed_3_x_qn", d["bed_3"] * d["boro_qn"]),
        ("unit_bed_4p_x_qn", d["bed_4plus"] * d["boro_qn"]),
        ("unit_full_bath_2", d["full_bath_2"]),
        ("unit_full_bath_3", d["full_bath_3"]),
        ("unit_full_bath_4p", d["full_bath_4p"]),
        ("unit_has_half_bath", d["has_half_bath"]),
        ("unit_full_bath_2_x_bed2p", d["full_bath_2"] * d["bed_2plus"]),
    ]

    # Floor x Elevator curve
    fl_raw = df["floor_num"].to_numpy(dtype=np.float32)
    fl_cons = art.unit_consensus_floor.reindex(uidx).to_numpy(dtype=np.float32)
    fl = np.where(np.isfinite(fl_cons), fl_cons, fl_raw)
    has_fl = np.isfinite(fl) & (fl >= 0) & (fl <= 110)
    fl_val = np.where(has_fl, np.maximum(fl, 1.0), 2.0)
    elev = d["bldg_elevator"] > 0.5
    wu = ~elev
    tfl_pos = np.where(np.isfinite(tfl) & (tfl >= 2), tfl, np.nan)
    is_top = has_fl & np.isfinite(tfl_pos) & (fl_val >= tfl_pos - 0.5) & (tfl_pos >= 3)
    phys_cols.extend(
        [
            ("floor_missing", (~has_fl).astype(np.float32)),
            ("floor_wu_1", (has_fl & wu & (fl_val <= 1.5)).astype(np.float32)),
            (
                "floor_wu_3",
                (has_fl & wu & (fl_val > 2.5) & (fl_val <= 3.5)).astype(np.float32),
            ),
            (
                "floor_wu_4",
                (has_fl & wu & (fl_val > 3.5) & (fl_val <= 4.5)).astype(np.float32),
            ),
            (
                "floor_wu_5",
                (has_fl & wu & (fl_val > 4.5) & (fl_val <= 5.5)).astype(np.float32),
            ),
            ("floor_wu_6p", (has_fl & wu & (fl_val > 5.5)).astype(np.float32)),
            ("floor_wu_top", (is_top & wu).astype(np.float32)),
            ("floor_el_1", (has_fl & elev & (fl_val <= 1.5)).astype(np.float32)),
            (
                "floor_el_3",
                (has_fl & elev & (fl_val > 2.5) & (fl_val <= 3.5)).astype(np.float32),
            ),
            (
                "floor_el_4_5",
                (has_fl & elev & (fl_val > 3.5) & (fl_val <= 5.5)).astype(np.float32),
            ),
            (
                "floor_el_6_10",
                (has_fl & elev & (fl_val > 5.5) & (fl_val <= 10.5)).astype(np.float32),
            ),
            (
                "floor_el_11_15",
                (has_fl & elev & (fl_val > 10.5) & (fl_val <= 15.5)).astype(np.float32),
            ),
            (
                "floor_el_16_25",
                (has_fl & elev & (fl_val > 15.5) & (fl_val <= 25.5)).astype(np.float32),
            ),
            (
                "floor_el_26_35",
                (has_fl & elev & (fl_val > 25.5) & (fl_val <= 35.5)).astype(np.float32),
            ),
            ("floor_el_36p", (has_fl & elev & (fl_val > 35.5)).astype(np.float32)),
            ("floor_el_top", (is_top & elev).astype(np.float32)),
        ]
    )

    # Orthogonalized Interior Area Mediator + Bayesian ICC Shrinkage
    fb_cap = np.minimum(df["full_baths"].to_numpy(dtype=np.int32), 3)
    bed_i = df["bedrooms"].to_numpy(dtype=np.int32)
    boro_s = df["boro"].to_numpy()
    exp_sq = np.array(
        [
            art.sqft_mediator_table.get(
                (int(b), int(f), str(bo)), art.sqft_mediator_global
            )
            for b, f, bo in zip(bed_i, fb_cap, boro_s)
        ],
        dtype=np.float32,
    )
    lsq_raw = df["log_sqft"].to_numpy(dtype=np.float32)
    lsq_cons = art.unit_consensus_log_sqft.reindex(uidx).to_numpy(dtype=np.float32)
    lsq_eff = np.where(np.isfinite(lsq_cons), lsq_cons, lsq_raw)
    has_sq_eff = np.isfinite(lsq_eff) & (lsq_eff > 4.5) & (lsq_eff < 9.5)
    d["has_sqft"] = has_sq_eff.astype(np.float32)
    lsq_resid = np.where(has_sq_eff, np.clip(lsq_eff - exp_sq, -1.5, 1.5), 0.0).astype(
        np.float32
    )

    bldg_lsq_raw = (
        art.bldg_means_unit["log_sqft_resid"].reindex(bidx).to_numpy(dtype=np.float32)
    )
    hood_lsq_raw = (
        art.hood_means_unit["log_sqft_resid"].reindex(hidx).to_numpy(dtype=np.float32)
    )
    hood_lsq_clean = np.where(
        np.isfinite(hood_lsq_raw), hood_lsq_raw, art.global_means["log_sqft_resid"]
    ).astype(np.float32)
    rho_sq = art.icc_bldg_in_hood_unit["log_sqft_resid"]
    bldg_lsq_mean = np.where(
        np.isfinite(bldg_lsq_raw),
        bldg_lsq_raw,
        rho_sq * lsq_resid + (1.0 - rho_sq) * hood_lsq_clean,
    ).astype(np.float32)
    lsq_wb = (lsq_resid - bldg_lsq_mean).astype(np.float32)

    phys_cols.extend(
        [
            ("unit_log_sqft_resid_wb", lsq_wb),
            ("mundlak_bldg_log_sqft_resid", bldg_lsq_mean),
            ("unit_has_sqft", d["has_sqft"]),
            ("unit_balcony", d["balcony"]),
            ("unit_terrace", d["terrace"]),
            ("unit_private_garden", d["private_garden"]),
            ("unit_private_roof", d["private_roof"]),
            ("unit_patio", d["patio"]),
            ("unit_private_outdoor_other", d["private_outdoor_other"]),
            ("unit_view_park", d["view_park"]),
            ("unit_view_water", d["view_water"]),
            ("unit_view_skyline", d["view_skyline"]),
            ("unit_duplex_triplex", d["duplex_triplex"]),
            ("unit_penthouse", d["penthouse"]),
            ("unit_is_loft", d["is_loft"]),
            ("unit_railroad", d["railroad"]),
            ("unit_basement_garden", d["basement_garden"]),
            ("unit_flex_convertible", d["flex_convertible"]),
            ("unit_high_ceilings", d["high_ceilings"]),
            ("unit_exposed_brick", d["exposed_brick"]),
            ("unit_fireplace", d["fireplace"]),
            ("unit_corner", d["desc_corner_unit"]),
            ("unit_keyed_elevator", d["desc_keyed_elevator"]),
            ("unit_pet_not_allowed", d["pet_not_allowed"]),
        ]
    )

    # Lean 3-Way Mundlak CRE (time-varying unit amenities/condition + building & neighborhood confounding controls)
    u_m_df = art.unit_means_3way.reindex(uidx)
    b_m_df = art.bldg_means_3way.reindex(bidx)
    h_m_df = art.hood_means_3way.reindex(hidx)
    for c in LEAN_MUNDLAK_3WAY_COLS:
        x = d[c]
        xh_raw = h_m_df[c].to_numpy(dtype=np.float32)
        xh_clean = np.where(np.isfinite(xh_raw), xh_raw, art.global_means[c]).astype(
            np.float32
        )
        xb_raw = b_m_df[c].to_numpy(dtype=np.float32)
        xu_raw = u_m_df[c].to_numpy(dtype=np.float32)
        rho_b = art.icc_bldg_in_hood_3way[c]
        rho_u = art.icc_unit_in_bldg_3way[c]
        xb_clean = np.where(
            np.isfinite(xb_raw), xb_raw, rho_b * x + (1.0 - rho_b) * xh_clean
        ).astype(np.float32)
        xu_clean = np.where(
            np.isfinite(xu_raw), xu_raw, rho_u * x + (1.0 - rho_u) * xb_clean
        ).astype(np.float32)
        phys_cols.append((f"tv_{c}__within_unit", (x - xu_clean).astype(np.float32)))
        phys_cols.append(
            (f"tv_{c}__within_bldg", (xu_clean - xb_clean).astype(np.float32))
        )
        phys_cols.append((f"mundlak_bldg_{c}", xb_clean))

    bu_df = art.bldg_means_unit.reindex(bidx)
    hu_df = art.hood_means_unit.reindex(hidx)
    for c in LEAN_MUNDLAK_UNIT_TO_BLDG_COLS:
        xh_raw = hu_df[c].to_numpy(dtype=np.float32)
        xh_clean = np.where(np.isfinite(xh_raw), xh_raw, art.global_means[c]).astype(
            np.float32
        )
        xb_raw = bu_df[c].to_numpy(dtype=np.float32)
        rho_b = art.icc_bldg_in_hood_unit[c]
        xb_clean = np.where(
            np.isfinite(xb_raw), xb_raw, rho_b * d[c] + (1.0 - rho_b) * xh_clean
        ).astype(np.float32)
        phys_cols.append((f"mundlak_bldg_{c}", xb_clean))

    hb_df = art.hood_means_bldg.reindex(hidx)
    for c in LEAN_MUNDLAK_BLDG_TO_HOOD_COLS:
        xh_raw = hb_df[c].to_numpy(dtype=np.float32)
        xh_clean = np.where(
            np.isfinite(xh_raw), xh_raw, art.global_means[f"hood__{c}"]
        ).astype(np.float32)
        phys_cols.append((f"mundlak_hood_{c}", xh_clean))

    add_block(
        "core_physical_and_mundlak",
        [c[0] for c in phys_cols],
        np.column_stack([c[1] for c in phys_cols]),
        learn_lambda=False,
        init_lambda=0.25,
    )

    # =========================================================================
    # PART B: SPATIOTEMPORAL LOCATION PREMIUM S(s, t) — VARIANT-SPECIFIC!
    # =========================================================================
    xy = np.column_stack(
        [df["x_km"].to_numpy(dtype=np.float32), df["y_km"].to_numpy(dtype=np.float32)]
    )
    lm = classify_landmass(df["boro"].to_numpy(), df["neighbourhood"].to_numpy())
    doy = df["doy"].to_numpy(dtype=np.float64)
    ang = 2.0 * np.pi * doy / 365.25

    is_pure_gp = art.variant in PURE_GP_VARIANTS
    if is_pure_gp:
        # Pure-GP domain: ZERO discrete neighborhood dummies, ZERO BK-vs-QN dummy, ZERO boro x time splines,
        # ZERO boro baseline seasonality! Only 2 constant island-mean modes across the East River water barrier.
        add_block(
            "loc_landmass_mean",
            ["loc_lm_bkqn", "loc_lm_ri"],
            np.column_stack(
                [(lm == 1).astype(np.float32), (lm == 2).astype(np.float32)]
            ),
            learn_lambda=False,
            init_lambda=0.0625,
        )
    else:
        # 1. Borough main intercepts + Borough x Time splines (nested across all ST0..ST5)
        add_block(
            "loc_boro_main",
            ["loc_boro_bk", "loc_boro_qn"],
            np.column_stack([d["boro_bk"], d["boro_qn"]]),
            learn_lambda=False,
            init_lambda=0.0625,
        )

        Tbo_sp = _piecewise_linear_spline(year_float, art.boro_time_knots)
        kbo_ref = int(np.argmin(np.abs(art.boro_time_knots - 2019.0)))
        kbo_keep = [i for i in range(len(art.boro_time_knots)) if i != kbo_ref]
        Tbo_red = Tbo_sp[:, kbo_keep]
        br_bo_cov = int(np.argmin(np.abs(art.boro_time_knots - 2020.5)))
        P_bo1 = _rw2_precision(
            len(art.boro_time_knots),
            break_indices=(br_bo_cov - 1, br_bo_cov),
            break_weight=0.08,
            ridge=1e-3,
        )[np.ix_(kbo_keep, kbo_keep)]
        n_kbo = len(kbo_keep)
        P_bo_all = np.zeros((2 * n_kbo, 2 * n_kbo), dtype=np.float64)
        P_bo_all[:n_kbo, :n_kbo] = P_bo1
        P_bo_all[n_kbo:, n_kbo:] = P_bo1
        bo_names = [f"loc_bk_t_{art.boro_time_knots[ki]:.1f}" for ki in kbo_keep] + [
            f"loc_qn_t_{art.boro_time_knots[ki]:.1f}" for ki in kbo_keep
        ]
        add_block(
            "loc_boro_time",
            bo_names,
            np.hstack(
                [Tbo_red * d["boro_bk"][:, None], Tbo_red * d["boro_qn"][:, None]]
            ),
            precision_template=P_bo_all,
            rank=float(2 * (n_kbo - 1)),
            learn_lambda=True,
            init_lambda=100.0,
            prior_a=2.0,
            prior_b=0.02,
        )

        # 2. Borough baseline seasonality (3 boroughs x 3 harmonics; kept strictly nested across ST0..ST5!)
        seas_cols = []
        for b_lbl, b_ind in [
            ("mn", d["boro_mn"]),
            ("bk", d["boro_bk"]),
            ("qn", d["boro_qn"]),
        ]:
            for k_h in (1, 2, 3):
                seas_cols.append(
                    (
                        f"seas_{b_lbl}_sin{k_h}",
                        (np.sin(k_h * ang) * b_ind).astype(np.float32),
                    )
                )
                seas_cols.append(
                    (
                        f"seas_{b_lbl}_cos{k_h}",
                        (np.cos(k_h * ang) * b_ind).astype(np.float32),
                    )
                )
        add_block(
            "loc_seasonality_boro",
            [c[0] for c in seas_cols],
            np.column_stack([c[1] for c in seas_cols]),
            learn_lambda=True,
            init_lambda=50.0,
        )

        # 3. Static Neighborhood Random Intercepts (190 StreetEasy neighborhoods)
        n_hoods = len(art.hood_names)
        H_hood = np.zeros((n, n_hoods), dtype=np.float32)
        H_hood[np.arange(n), np.clip(hidx.astype(np.int32), 0, n_hoods - 1)] = 1.0
        add_block(
            "loc_neighborhood_re",
            [f"hood__{nm}" for nm in art.hood_names],
            H_hood,
            learn_lambda=True,
            init_lambda=25.0,
            prior_a=1.0,
            prior_b=0.05,
        )

    # 4. Static Multi-Scale Spatial GPs (Euclidean for ST0; Barrier+Aniso for ST1-ST4; Hybrid Macro+Barrier for ST5)
    init_lams = {
        "sp_coarse": 50.0,
        "sp_medium": 120.0,
        "sp_micro": 250.0,
        "sp_nyc_coarse": 50.0,
        "sp_mn_coarse": 50.0,
        "sp_mn_med_aniso": 120.0,
        "sp_mn_micro_aniso": 250.0,
        "sp_bkqn_coarse": 50.0,
        "sp_bkqn_medium": 120.0,
        "sp_bkqn_micro": 250.0,
    }
    for sp_name, spec in art.static_gp_specs.items():
        lm_code = spec["landmass"]
        mask_b = np.ones(n, dtype=bool) if lm_code < 0 else (lm == lm_code)
        Phi = _eval_masked_matern32(
            xy,
            mask_b,
            spec["knots"],
            spec["lengthscale"],
            spec["whitener"],
            aniso_mn=spec["aniso_mn"],
        )
        add_block(
            f"loc_{sp_name}",
            [f"{sp_name}_{k:03d}" for k in range(Phi.shape[1])],
            Phi,
            learn_lambda=True,
            init_lambda=init_lams.get(sp_name, 120.0),
            prior_a=1.5,
            prior_b=0.05,
        )

    # 5. Dynamic Spatiotemporal Location Premium Layers!
    if art.variant == "ST0_legacy_3era":
        spec = art.st_gp_specs["legacy_3era"]
        Phi_t = _matern32_basis(
            xy,
            spec["knots"],
            lengthscale=spec["lengthscale"],
            whitener=spec["whitener"],
        )
        tb_pre = np.clip((year_float - 2019.0) / 5.0, -1.2, 0.0).astype(np.float32)
        tb_covid = np.exp(-0.5 * ((year_float - 2020.9) / 0.55) ** 2).astype(np.float32)
        tb_post = np.clip((year_float - 2020.25) / 5.0, 0.0, 1.4).astype(np.float32)
        Kt = len(spec["knots"])
        spt_mat = np.hstack(
            [
                Phi_t * tb_pre[:, None],
                Phi_t * tb_covid[:, None],
                Phi_t * tb_post[:, None],
            ]
        )
        spt_names = (
            [f"spt0_pre_{k:02d}" for k in range(Kt)]
            + [f"spt0_cov_{k:02d}" for k in range(Kt)]
            + [f"spt0_post_{k:02d}" for k in range(Kt)]
        )
        add_block(
            "st_legacy_3era_gp",
            spt_names,
            spt_mat,
            learn_lambda=True,
            init_lambda=200.0,
            prior_a=2.0,
            prior_b=0.02,
        )

    elif art.variant == "ST2_separable_kronecker_rw1":
        for sp_name in ("st_sep_mn", "st_sep_bkqn"):
            spec = art.st_gp_specs[sp_name]
            rw1: RW1TemporalSpec = spec["rw1"]
            mask_b = lm == spec["landmass"]
            Phi_s = _eval_masked_matern32(
                xy,
                mask_b,
                spec["knots"],
                spec["lengthscale"],
                spec["whitener"],
                aniso_mn=spec["aniso_mn"],
            )
            Psi_t = rw1.eval_whitened_basis(year_float)
            K_s = Phi_s.shape[1]
            D_t = rw1.dim
            mat_st = _row_kronecker_chunked(Phi_s, Psi_t)
            names_st = [
                f"{sp_name}_k{k:02d}_t{t:02d}" for k in range(K_s) for t in range(D_t)
            ]
            add_block(
                sp_name,
                names_st,
                mat_st,
                learn_lambda=True,
                init_lambda=800.0,
                prior_a=2.0,
                prior_b=0.005,
            )

    elif art.variant in (
        "ST3_nonsep_multiscale_seas",
        "ST4_nonsep_hood_stkrig",
        "ST5_hybrid_doubly_centered",
    ):
        # Band 1: Macro-Fast Waves (high temporal resolution, coarse spatial scale; doubly centered in ST5!)
        for sp_name, init_l in (("st_fast_mn", 600.0), ("st_fast_bkqn", 800.0)):
            spec = art.st_gp_specs[sp_name]
            rw1: RW1TemporalSpec = spec["rw1"]
            mask_b = lm == spec["landmass"]
            Phi_s = _eval_masked_matern32(
                xy,
                mask_b,
                spec["knots"],
                spec["lengthscale"],
                spec["whitener"],
                aniso_mn=spec["aniso_mn"],
                q_space=spec.get("q_space"),
            )
            Psi_t = rw1.eval_whitened_basis(year_float)
            K_s, D_t = Phi_s.shape[1], rw1.dim
            mat_st = _row_kronecker_chunked(Phi_s, Psi_t)
            names_st = [
                f"{sp_name}_k{k:02d}_t{t:02d}" for k in range(K_s) for t in range(D_t)
            ]
            add_block(
                sp_name,
                names_st,
                mat_st,
                learn_lambda=True,
                init_lambda=init_l,
                prior_a=2.0,
                prior_b=0.005,
            )

        # Band 2: Meso-Slow Gentrification (finer/aniso spatial scale, smooth biennial RW1; doubly centered in ST5!)
        for sp_name, init_l in (("st_slow_mn", 1200.0), ("st_slow_bkqn", 1500.0)):
            spec = art.st_gp_specs[sp_name]
            rw1: RW1TemporalSpec = spec["rw1"]
            mask_b = lm == spec["landmass"]
            Phi_s = _eval_masked_matern32(
                xy,
                mask_b,
                spec["knots"],
                spec["lengthscale"],
                spec["whitener"],
                aniso_mn=spec["aniso_mn"],
                q_space=spec.get("q_space"),
            )
            Psi_t = rw1.eval_whitened_basis(year_float)
            K_s, D_t = Phi_s.shape[1], rw1.dim
            mat_st = _row_kronecker_chunked(Phi_s, Psi_t)
            names_st = [
                f"{sp_name}_k{k:02d}_t{t:02d}" for k in range(K_s) for t in range(D_t)
            ]
            add_block(
                sp_name,
                names_st,
                mat_st,
                learn_lambda=True,
                init_lambda=init_l,
                prior_a=2.0,
                prior_b=0.005,
            )

        # Band 3: Spatially-Varying Seasonality GP (orthogonal to boro baseline seasonality in ST5!)
        harm1 = np.column_stack([np.sin(ang), np.cos(ang)]).astype(np.float32)
        harm2 = np.column_stack([np.sin(2.0 * ang), np.cos(2.0 * ang)]).astype(
            np.float32
        )
        for sp_name in ("st_seas_mn", "st_seas_bkqn"):
            spec = art.st_gp_specs[sp_name]
            mask_b = lm == spec["landmass"]
            Phi_s = _eval_masked_matern32(
                xy,
                mask_b,
                spec["knots"],
                spec["lengthscale"],
                spec["whitener"],
                aniso_mn=None,
                q_space=spec.get("q_space"),
            )
            K_s = Phi_s.shape[1]
            m1 = _row_kronecker_chunked(Phi_s, harm1)
            n1 = [
                f"{sp_name}_h1_{s}_k{k:02d}" for k in range(K_s) for s in ("sin", "cos")
            ]
            add_block(
                f"{sp_name}_h1",
                n1,
                m1,
                learn_lambda=True,
                init_lambda=800.0,
                prior_a=2.0,
                prior_b=0.005,
            )
            m2 = _row_kronecker_chunked(Phi_s, harm2)
            n2 = [
                f"{sp_name}_h2_{s}_k{k:02d}" for k in range(K_s) for s in ("sin", "cos")
            ]
            add_block(
                f"{sp_name}_h2",
                n2,
                m2,
                learn_lambda=True,
                init_lambda=1500.0,
                prior_a=2.0,
                prior_b=0.005,
            )

        # Band 4 (ST4 & ST5): Discrete Top-Neighborhood x Time Residual RW1 (doubly centered in ST5!)
        if (
            art.variant in ("ST4_nonsep_hood_stkrig", "ST5_hybrid_doubly_centered")
            and art.rw1_hood_spec is not None
            and len(art.top_hood_ids_st4) > 0
        ):
            rw1_h = art.rw1_hood_spec
            Psi_th = rw1_h.eval_whitened_basis(year_float)  # (N, D_t)
            D_t = rw1_h.dim
            n_th = len(art.top_hood_ids_st4)
            h_map = {hid: idx for idx, hid in enumerate(art.top_hood_ids_st4)}
            h_pos = np.array([h_map.get(int(h), -1) for h in hidx], dtype=np.int32)
            hit_rows = np.where(h_pos >= 0)[0]
            if art.hood_q_space_st5 is not None:
                Q_h = art.hood_q_space_st5.astype(np.float32)  # (n_th, K_h)
                K_h = Q_h.shape[1]
                # Build sparse-to-dense (N, K_h) neighborhood contrast matrix and row-Kronecker with Psi_th!
                Phi_h = np.zeros((n, K_h), dtype=np.float32)
                if len(hit_rows):
                    Phi_h[hit_rows] = Q_h[h_pos[hit_rows]]
                M_ht = _row_kronecker_chunked(Phi_h, Psi_th)
                ht_names = [
                    f"st_hood_t_q{q_i:02d}_t{d_i:02d}"
                    for q_i in range(K_h)
                    for d_i in range(D_t)
                ]
            else:
                M_ht = np.zeros((n, n_th * D_t), dtype=np.float32)
                if len(hit_rows):
                    hp_hit = h_pos[hit_rows]
                    for d_i in range(D_t):
                        M_ht[hit_rows, hp_hit * D_t + d_i] = Psi_th[hit_rows, d_i]
                ht_names = [
                    f"st_hood_t_h{hid}_t{d_i:02d}"
                    for hid in art.top_hood_ids_st4
                    for d_i in range(D_t)
                ]
            add_block(
                "st_hood_time_rw1",
                ht_names,
                M_ht,
                learn_lambda=True,
                init_lambda=2000.0,
                prior_a=2.0,
                prior_b=0.005,
            )

    elif art.variant in PURE_GP_VARIANTS:
        # 100% Pure Continuous Spatiotemporal GP (doubly centered citywide Q_S x zero-mean Q_T)
        is_rw1 = art.variant == "GP1_pure_rw1"
        for gp_name, init_l in (
            ("gp_fast", 600.0 if is_rw1 else 400.0),
            ("gp_slow", 1200.0 if is_rw1 else 400.0),
        ):
            spec = art.st_gp_specs[gp_name]
            t_spec = spec["temporal_spec"]
            Phi_s = _eval_unified_barrier_spatial(xy, lm, spec)
            Psi_t = t_spec.eval_whitened_basis(year_float)
            K_s, D_t = Phi_s.shape[1], t_spec.dim
            mat_st = _row_kronecker_chunked(Phi_s, Psi_t)
            names_st = [
                f"{gp_name}_k{k:02d}_t{t:02d}" for k in range(K_s) for t in range(D_t)
            ]
            add_block(
                gp_name,
                names_st,
                mat_st,
                learn_lambda=True,
                init_lambda=init_l,
                prior_a=2.0,
                prior_b=0.005,
            )

        # Pure Continuous Spatially-Varying Seasonality GP:
        # 6 citywide Fourier harmonics (keeps core_monthly_trend seasonally adjusted for OOT-2026!)
        # + citywide-centered spatial periodic GP (zero borough seasonality dummies!)
        city_seas = []
        for k_h in (1, 2, 3):
            city_seas.append(
                (f"gp_seas_nyc_sin{k_h}", np.sin(k_h * ang).astype(np.float32))
            )
            city_seas.append(
                (f"gp_seas_nyc_cos{k_h}", np.cos(k_h * ang).astype(np.float32))
            )
        add_block(
            "gp_seas_citywide",
            [c[0] for c in city_seas],
            np.column_stack([c[1] for c in city_seas]),
            learn_lambda=True,
            init_lambda=50.0,
        )
        harm1 = np.column_stack([np.sin(ang), np.cos(ang)]).astype(np.float32)
        harm2 = np.column_stack([np.sin(2.0 * ang), np.cos(2.0 * ang)]).astype(
            np.float32
        )
        Phi_seas = _eval_unified_barrier_spatial(xy, lm, art.st_gp_specs["gp_seas"])
        K_s = Phi_seas.shape[1]
        m1 = _row_kronecker_chunked(Phi_seas, harm1)
        n1 = [f"gp_seas_h1_{s}_k{k:02d}" for k in range(K_s) for s in ("sin", "cos")]
        add_block(
            "gp_seas_h1",
            n1,
            m1,
            learn_lambda=True,
            init_lambda=800.0,
            prior_a=2.0,
            prior_b=0.005,
        )
        m2 = _row_kronecker_chunked(Phi_seas, harm2)
        n2 = [f"gp_seas_h2_{s}_k{k:02d}" for k in range(K_s) for s in ("sin", "cos")]
        add_block(
            "gp_seas_h2",
            n2,
            m2,
            learn_lambda=True,
            init_lambda=1500.0,
            prior_a=2.0,
            prior_b=0.005,
        )

    Z = np.hstack(blocks).astype(np.float32)
    H, h_names = build_heteroskedasticity_matrix_v3(df, d)

    if is_training:
        art.col_names = col_names
        art.col_groups = col_groups
        art.prior_groups = prior_groups
        art.h_col_names = h_names

    return Z, H


def simulate_rw1_st_diffusion_2026(
    df_test: pd.DataFrame,
    art: SpatiotemporalDesignArtifact,
    hyper_draws: np.ndarray,
    draw_idxs: np.ndarray,
    *,
    seed: int = 20261213,
) -> np.ndarray:
    """Exact Bayesian RW1 forward-simulated spatial diffusion draws for OOT-2026 (t > max_time_knot).

    Under the exact continuous-time RW1 prior with precision lambda_g, for any future date t_* > t_end:
        Delta S_g^{(s)}(s_*, t_*) = sqrt(dt / lambda_g^{(s)}) * sum_k Phi_{S,k}(s_*) * z_k^{(s)},
    providing exact martingale mean 0 and exact spatially-correlated growing predictive variance!
    """
    n_test = len(df_test)
    M = len(draw_idxs)
    out = np.zeros((n_test, M), dtype=np.float64)
    if art.variant in ("ST0_legacy_3era", "ST1_barrier_aniso_static"):
        return out

    yf = 2014.0 + df_test["day_since_2014"].to_numpy(dtype=np.float64) / 365.25
    dt = np.maximum(yf - art.max_time_knot, 0.0)
    if not np.any(dt > 0):
        return out
    sqrt_dt = np.sqrt(dt)  # (N_test,)

    # Map prior group name -> column index inside hyper_draws (first 8 cols are sig0, tau_u/l/b, nu_eps/u/l/b)
    pg_to_hcol = {pg.name: 8 + i for i, pg in enumerate(art.prior_groups)}
    rng = np.random.default_rng(seed)
    xy = np.column_stack(
        [
            df_test["x_km"].to_numpy(dtype=np.float32),
            df_test["y_km"].to_numpy(dtype=np.float32),
        ]
    )
    lm = classify_landmass(
        df_test["boro"].to_numpy(), df_test["neighbourhood"].to_numpy()
    )

    for sp_name, spec in art.st_gp_specs.items():
        if sp_name not in pg_to_hcol:
            continue
        if spec.get("unified_barrier"):
            if "temporal_spec" not in spec:
                continue
            lam_draws = np.maximum(hyper_draws[draw_idxs, pg_to_hcol[sp_name]], 1.0)
            sd_scale = 1.0 / np.sqrt(lam_draws)
            Phi_s = _eval_unified_barrier_spatial(xy, lm, spec)
            K_s = Phi_s.shape[1]
            z_km = rng.standard_normal((K_s, M)) * sd_scale[None, :]
            t_spec = spec["temporal_spec"]
            if isinstance(t_spec, StationaryTemporalGPSpec):
                # Exact Schur-complement conditional GP SD sqrt(1 - k(t*,t) K^{-1} k(t,t*))!
                eff_scale = t_spec.cond_innovation_sd(yf)
            else:
                # GP1_pure_rw1: OU-damped fast macro waves (tau=1.0yr), RW1 martingale slow drift
                if sp_name == "gp_fast":
                    tau_ou = 1.0
                    eff_scale = np.sqrt(
                        0.5 * tau_ou * (1.0 - np.exp(-2.0 * dt / tau_ou))
                    )
                else:
                    eff_scale = sqrt_dt
            out += (Phi_s.astype(np.float64) @ z_km) * eff_scale[:, None]
            continue

        if "rw1" not in spec:
            continue
        lam_draws = np.maximum(hyper_draws[draw_idxs, pg_to_hcol[sp_name]], 1.0)  # (M,)
        sd_yr = 1.0 / np.sqrt(lam_draws)  # (M,)
        mask_b = lm == spec["landmass"]
        if not mask_b.any():
            continue
        Phi_s = _eval_masked_matern32(
            xy,
            mask_b,
            spec["knots"],
            spec["lengthscale"],
            spec["whitener"],
            aniso_mn=spec["aniso_mn"],
            q_space=spec.get("q_space"),
        )
        K_s = Phi_s.shape[1]
        z_km = rng.standard_normal((K_s, M)) * sd_yr[None, :]  # (K_s, M)
        # In ST5, fast macro waves follow stationary OU damping (tau=1.0yr) instead of unbounded Brownian diffusion!
        if art.variant == "ST5_hybrid_doubly_centered" and sp_name.startswith(
            "st_fast_"
        ):
            tau_ou = 1.0
            eff_scale = np.sqrt(0.5 * tau_ou * (1.0 - np.exp(-2.0 * dt / tau_ou)))
        else:
            eff_scale = sqrt_dt
        out += (Phi_s.astype(np.float64) @ z_km) * eff_scale[:, None]

    # ST4/ST5 discrete neighborhood RW1 diffusion
    if (
        art.variant in ("ST4_nonsep_hood_stkrig", "ST5_hybrid_doubly_centered")
        and "st_hood_time_rw1" in pg_to_hcol
        and len(art.top_hood_ids_st4) > 0
    ):
        lam_h = np.maximum(hyper_draws[draw_idxs, pg_to_hcol["st_hood_time_rw1"]], 1.0)
        sd_h = 1.0 / np.sqrt(lam_h)
        h_map = {hid: idx for idx, hid in enumerate(art.top_hood_ids_st4)}
        h_pos = np.array(
            [h_map.get(int(h), -1) for h in df_test["hood_idx"].to_numpy()],
            dtype=np.int32,
        )
        hit = h_pos >= 0
        if hit.any():
            if art.hood_q_space_st5 is not None:
                Q_h = art.hood_q_space_st5
                z_hm = rng.standard_normal((Q_h.shape[1], M)) * sd_h[None, :]
                out[hit] += (Q_h[h_pos[hit]] @ z_hm) * sqrt_dt[hit, None]
            else:
                z_hm = (
                    rng.standard_normal((len(art.top_hood_ids_st4), M)) * sd_h[None, :]
                )
                out[hit] += z_hm[h_pos[hit]] * sqrt_dt[hit, None]

    return out


# =============================================================================
# BARRIER-AWARE ANISOTROPIC STATIC + MICRO-SPATIOTEMPORAL NNGP KRIGING
# =============================================================================


@dataclass
class LandmassStaticKriging:
    landmass: int
    anisotropic_mn: bool
    tree: cKDTree
    train_coords: np.ndarray  # (B_lm, 2) scaled coords if aniso else raw (x_km, y_km)
    train_ab_mean: np.ndarray
    train_ab_var: np.ndarray
    ell_x_km: float  # ell_ave on MN, or isotropic ell on BK/QN
    ell_y_km: float  # ell_st on MN, or isotropic ell on BK/QN
    sigma_sp: float
    sigma_nug: float
    n_neighbors: int
    lobo_rmse_before: float
    lobo_rmse_after: float
    lobo_r2: float


@dataclass
class MicroSTResidualKriging:
    """Strictly causal / LOBO micro-spatiotemporal NNGP residual kriging over neighboring buildings' recent residuals."""

    trees_by_lm: dict[int, cKDTree]
    bldg_ids_by_lm: dict[int, np.ndarray]
    bldg_xy_by_lm: dict[int, np.ndarray]
    # Node storage indexed by bldg_pos within each landmass: lists/CSR arrays of (time_yr, resid_mean, resid_var)
    node_ptr_by_lm: dict[int, np.ndarray]
    node_time_by_lm: dict[int, np.ndarray]
    node_val_by_lm: dict[int, np.ndarray]
    node_var_by_lm: dict[int, np.ndarray]
    ell_space_km: float
    tau_time_yr: float
    sigma_st: float
    sigma_nug: float
    lobo_rmse_before: float
    lobo_rmse_after: float
    lobo_r2: float


@dataclass
class BarrierSpatiotemporalKriging:
    mode: str  # "euclidean_static" | "barrier_aniso_static" | "barrier_aniso_spatiotemporal"
    static_models: dict[int, LandmassStaticKriging]
    micro_st: MicroSTResidualKriging | None = None

    def summary_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": self.mode, "static_by_landmass": {}}
        for lm_k, m in self.static_models.items():
            out["static_by_landmass"][str(lm_k)] = {
                "anisotropic_mn": m.anisotropic_mn,
                "ell_x_m": round(m.ell_x_km * 1000.0, 1),
                "ell_y_m": round(m.ell_y_km * 1000.0, 1),
                "sigma_sp": round(m.sigma_sp, 4),
                "sigma_nug": round(m.sigma_nug, 4),
                "lobo_r2_pct": round(100.0 * m.lobo_r2, 2),
            }
        if self.micro_st is not None:
            out["micro_st_kriging"] = {
                "ell_space_m": round(self.micro_st.ell_space_km * 1000.0, 1),
                "tau_time_yr": round(self.micro_st.tau_time_yr, 3),
                "sigma_st": round(self.micro_st.sigma_st, 4),
                "sigma_nug": round(self.micro_st.sigma_nug, 4),
                "lobo_r2_pct": round(100.0 * self.micro_st.lobo_r2, 2),
            }
        return out


def _fit_one_static_kriging(
    xy: np.ndarray,
    ab_mean: np.ndarray,
    ab_sd: np.ndarray,
    *,
    landmass: int,
    anisotropic_mn: bool,
    n_neighbors: int = 20,
    n_tune_sample: int = 8000,
    seed: int = 20261213,
) -> LandmassStaticKriging:
    """Fit Matérn-3/2 NNGP kriging (isotropic or Manhattan-grid anisotropic) strictly via LOBO CV."""
    rng = np.random.default_rng(seed + 17 * (landmass + 2))
    B = len(xy)
    k_eff = min(n_neighbors, max(B - 1, 1))
    ab_var = np.maximum(ab_sd**2, 1e-6)
    coords = rotate_mn_grid(xy, 1.0, 1.0) if anisotropic_mn else xy.astype(np.float64)
    tree = cKDTree(coords)

    if B < 25:
        tot_sd = max(float(np.std(ab_mean)), 0.02)
        return LandmassStaticKriging(
            landmass,
            anisotropic_mn,
            tree,
            coords,
            ab_mean,
            ab_var,
            0.15,
            0.15,
            0.0,
            tot_sd,
            k_eff,
            tot_sd,
            tot_sd,
            0.0,
        )

    idx_tune = rng.choice(B, size=min(n_tune_sample, B), replace=False)
    # Query extra neighbors when anisotropic so rescaling still captures true anisotropic nearest neighbors
    k_cand = min(k_eff + 1, B)
    _, nbrs_all = tree.query(coords[idx_tune], k=k_cand, workers=-1)
    idx_nn = nbrs_all[:, 1:]  # drop self
    c_tgt = coords[idx_tune]  # (M, 2)
    c_nn = coords[idx_nn]  # (M, K, 2)
    dx_star = c_tgt[:, None, 0] - c_nn[:, :, 0]
    dy_star = c_tgt[:, None, 1] - c_nn[:, :, 1]
    dx_kk = c_nn[:, :, None, 0] - c_nn[:, None, :, 0]
    dy_kk = c_nn[:, :, None, 1] - c_nn[:, None, :, 1]

    y_nn = ab_mean[idx_nn]
    v_nn = ab_var[idx_nn]
    y_tgt = ab_mean[idx_tune]
    v_tgt = ab_var[idx_tune]
    w_tgt = 1.0 / (v_tgt + float(np.var(ab_mean)))
    s3 = math.sqrt(3.0)
    diag_idx = np.arange(k_eff)

    def _eval(
        ell_x: float, ell_y: float, sig_sp: float, sig_nug: float
    ) -> tuple[float, np.ndarray]:
        r_kk = s3 * np.hypot(dx_kk / ell_x, dy_kk / ell_y)
        K_kk = (sig_sp**2) * (1.0 + r_kk) * np.exp(-r_kk)
        K_kk[:, diag_idx, diag_idx] += (sig_nug**2) + v_nn + 1e-6
        r_star = s3 * np.hypot(dx_star / ell_x, dy_star / ell_y)
        k_star = (sig_sp**2) * (1.0 + r_star) * np.exp(-r_star)
        alpha_w = np.linalg.solve(K_kk, y_nn[:, :, None])[:, :, 0]
        pred = np.sum(k_star * alpha_w, axis=1)
        w_k = np.linalg.solve(K_kk, k_star[:, :, None])[:, :, 0]
        cond_var = np.maximum(
            (sig_sp**2) + (sig_nug**2) - np.sum(k_star * w_k, axis=1), 1e-6
        )
        tot_var = cond_var + v_tgt
        nll = float(np.mean(0.5 * (np.log(tot_var) + ((y_tgt - pred) ** 2) / tot_var)))
        return nll, pred

    tot_sd = max(float(np.std(ab_mean)), 0.02)
    if anisotropic_mn:
        x0 = np.array(
            [
                math.log(0.06),
                math.log(0.18),
                math.log(tot_sd * 0.5),
                math.log(tot_sd * 0.85),
            ]
        )
        res = minimize(
            lambda th: _eval(
                math.exp(np.clip(th[0], -4.2, 0.5)),
                math.exp(np.clip(th[1], -4.2, 1.0)),
                math.exp(np.clip(th[2], -5.5, 0.5)),
                math.exp(np.clip(th[3], -5.0, 0.5)),
            )[0],
            x0,
            method="Nelder-Mead",
            options={"maxiter": 90, "xatol": 1e-2, "fatol": 1e-4},
        )
        ex = math.exp(float(np.clip(res.x[0], -4.2, 0.5)))
        ey = math.exp(float(np.clip(res.x[1], -4.2, 1.0)))
        sp = math.exp(float(np.clip(res.x[2], -5.5, 0.5)))
        ng = math.exp(float(np.clip(res.x[3], -5.0, 0.5)))
    else:
        x0 = np.array([math.log(0.12), math.log(tot_sd * 0.5), math.log(tot_sd * 0.85)])
        res = minimize(
            lambda th: _eval(
                math.exp(np.clip(th[0], -4.0, 1.0)),
                math.exp(np.clip(th[0], -4.0, 1.0)),
                math.exp(np.clip(th[1], -5.5, 0.5)),
                math.exp(np.clip(th[2], -5.0, 0.5)),
            )[0],
            x0,
            method="Nelder-Mead",
            options={"maxiter": 80, "xatol": 1e-2, "fatol": 1e-4},
        )
        ex = ey = math.exp(float(np.clip(res.x[0], -4.0, 1.0)))
        sp = math.exp(float(np.clip(res.x[1], -5.5, 0.5)))
        ng = math.exp(float(np.clip(res.x[2], -5.0, 0.5)))

    _, pred_opt = _eval(ex, ey, sp, ng)
    rmse_b = float(np.sqrt(np.average(y_tgt**2, weights=w_tgt)))
    rmse_a = float(np.sqrt(np.average((y_tgt - pred_opt) ** 2, weights=w_tgt)))
    lobo_r2 = float(1.0 - (rmse_a**2) / max(rmse_b**2, 1e-12))

    # Build final search tree in rescaled anisotropic coordinates for optimal nearest-neighbor queries!
    scaled_coords = np.column_stack([coords[:, 0] / ex, coords[:, 1] / ey])
    final_tree = cKDTree(scaled_coords)
    print(
        f"  [Barrier Static NNGP lm={landmass} aniso={anisotropic_mn}] "
        f"ell=({ex * 1000:.0f}m, {ey * 1000:.0f}m), sig_sp={sp:.4f}, sig_nug={ng:.4f} | "
        f"LOBO R²={100 * lobo_r2:.2f}% (RMSE {rmse_b:.4f}->{rmse_a:.4f})"
    )
    return LandmassStaticKriging(
        landmass=landmass,
        anisotropic_mn=anisotropic_mn,
        tree=final_tree,
        train_coords=scaled_coords,
        train_ab_mean=ab_mean,
        train_ab_var=ab_var,
        ell_x_km=ex,
        ell_y_km=ey,
        sigma_sp=sp,
        sigma_nug=ng,
        n_neighbors=k_eff,
        lobo_rmse_before=rmse_b,
        lobo_rmse_after=rmse_a,
        lobo_r2=lobo_r2,
    )


def _fit_micro_st_residual_kriging(
    df_tr: pd.DataFrame,
    dyn_resid_tr: np.ndarray,
    sigma_obs: float,
    tau_unit: float,
    *,
    n_bldg_neighbors: int = 24,
    n_tune_nodes: int = 6000,
    seed: int = 20261213,
) -> MicroSTResidualKriging:
    """Fit micro-spatiotemporal residual kriging over training (building x half-year) dynamic residuals via LOBO CV."""
    rng = np.random.default_rng(seed + 77)
    lm_tr = classify_landmass(
        df_tr["boro"].to_numpy(), df_tr["neighbourhood"].to_numpy()
    )
    yf_tr = 2014.0 + df_tr["day_since_2014"].to_numpy(dtype=np.float64) / 365.25
    half_idx = np.floor((yf_tr - 2014.0) * 2.0).astype(np.int32)

    tmp = pd.DataFrame(
        {
            "bldg_idx": df_tr["bldg_idx"].to_numpy(dtype=np.int64),
            "unit_idx": df_tr["unit_idx"].to_numpy(dtype=np.int64),
            "lm": lm_tr,
            "x_km": df_tr["x_km"].to_numpy(dtype=np.float64),
            "y_km": df_tr["y_km"].to_numpy(dtype=np.float64),
            "half_idx": half_idx,
            "yf": yf_tr,
            "r": dyn_resid_tr.astype(np.float64),
        }
    )
    agg = tmp.groupby(["lm", "bldg_idx", "half_idx"], as_index=False).agg(
        x_km=("x_km", "first"),
        y_km=("y_km", "first"),
        t_mean=("yf", "mean"),
        r_mean=("r", "mean"),
        n_obs=("r", "size"),
        n_u=("unit_idx", "nunique"),
    )
    # Approximate sampling variance of building-half-year mean residual
    agg["r_var"] = (sigma_obs**2) / agg["n_obs"] + (tau_unit**2) / np.maximum(
        agg["n_u"], 1
    )

    trees_by_lm: dict[int, cKDTree] = {}
    bldg_ids_by_lm: dict[int, np.ndarray] = {}
    bldg_xy_by_lm: dict[int, np.ndarray] = {}
    node_ptr_by_lm: dict[int, np.ndarray] = {}
    node_time_by_lm: dict[int, np.ndarray] = {}
    node_val_by_lm: dict[int, np.ndarray] = {}
    node_var_by_lm: dict[int, np.ndarray] = {}

    for lm_k in (0, 1):
        sub = agg[agg["lm"] == lm_k].sort_values(["bldg_idx", "t_mean"])
        if len(sub) < 100:
            continue
        b_uniq = sub.drop_duplicates("bldg_idx")[["bldg_idx", "x_km", "y_km"]]
        bids = b_uniq["bldg_idx"].to_numpy(dtype=np.int64)
        bxy = b_uniq[["x_km", "y_km"]].to_numpy(dtype=np.float64)
        # CSR pointers into sorted sub
        b_codes = np.searchsorted(bids, sub["bldg_idx"].to_numpy(dtype=np.int64))
        cnts = np.bincount(b_codes, minlength=len(bids))
        ptr = np.zeros(len(bids) + 1, dtype=np.int64)
        np.cumsum(cnts, out=ptr[1:])
        trees_by_lm[lm_k] = cKDTree(bxy)
        bldg_ids_by_lm[lm_k] = bids
        bldg_xy_by_lm[lm_k] = bxy
        node_ptr_by_lm[lm_k] = ptr
        node_time_by_lm[lm_k] = sub["t_mean"].to_numpy(dtype=np.float64)
        node_val_by_lm[lm_k] = sub["r_mean"].to_numpy(dtype=np.float64)
        node_var_by_lm[lm_k] = sub["r_var"].to_numpy(dtype=np.float64)

    # Pre-collect LOBO tuning neighborhood tuples (excluding self building!) for fast Nelder-Mead optimization
    tune_targets_y = []
    tune_targets_w = []
    tune_nbr_d = []
    tune_nbr_dt = []
    tune_nbr_val = []
    tune_nbr_var = []

    for lm_k in (0, 1):
        if lm_k not in trees_by_lm:
            continue
        bids = bldg_ids_by_lm[lm_k]
        bxy = bldg_xy_by_lm[lm_k]
        ptr = node_ptr_by_lm[lm_k]
        nt = node_time_by_lm[lm_k]
        nv = node_val_by_lm[lm_k]
        nvar = node_var_by_lm[lm_k]
        # Pick well-measured building-half-year nodes for clean tuning
        n_nodes = len(nt)
        pick = rng.choice(n_nodes, size=min(n_tune_nodes // 2, n_nodes), replace=False)
        node_bpos = np.searchsorted(ptr[1:], pick, side="right")
        dists, nbrs = trees_by_lm[lm_k].query(
            bxy[node_bpos], k=min(n_bldg_neighbors + 1, len(bids)), workers=-1
        )
        for i_loc, nd_i in enumerate(pick):
            bp_self = node_bpos[i_loc]
            t_self = nt[nd_i]
            ds_l, dts_l, vs_l, vars_l = [], [], [], []
            for j in range(nbrs.shape[1]):
                nb = int(nbrs[i_loc, j])
                if nb == bp_self:
                    continue
                p0, p1 = ptr[nb], ptr[nb + 1]
                t_nb = nt[p0:p1]
                dt_nb = np.abs(t_self - t_nb)
                ok = dt_nb <= 2.25
                if ok.any():
                    d_val = float(dists[i_loc, j])
                    m_ok = int(ok.sum())
                    ds_l.append(np.full(m_ok, d_val))
                    dts_l.append(dt_nb[ok])
                    vs_l.append(nv[p0:p1][ok])
                    vars_l.append(nvar[p0:p1][ok])
            if ds_l:
                tune_targets_y.append(float(nv[nd_i]))
                tune_targets_w.append(1.0 / (float(nvar[nd_i]) + 0.0025))
                tune_nbr_d.append(np.concatenate(ds_l))
                tune_nbr_dt.append(np.concatenate(dts_l))
                tune_nbr_val.append(np.concatenate(vs_l))
                tune_nbr_var.append(np.concatenate(vars_l))

    y_t = np.array(tune_targets_y, dtype=np.float64)
    w_t = np.array(tune_targets_w, dtype=np.float64)

    # Concatenate ragged neighbor arrays into flat arrays + target index for vectorized optimization!
    lens = np.array([len(a) for a in tune_nbr_d], dtype=np.int64)
    tgt_idx = np.repeat(np.arange(len(y_t), dtype=np.int64), lens)
    flat_d = np.concatenate(tune_nbr_d)
    flat_dt = np.concatenate(tune_nbr_dt)
    flat_val = np.concatenate(tune_nbr_val)
    flat_var = np.concatenate(tune_nbr_var)

    def _eval_st(
        ell_s: float, tau_t: float, sig_st: float, sig_nug: float
    ) -> tuple[float, np.ndarray]:
        kern = np.exp(-(flat_d / ell_s) - (flat_dt / tau_t))
        inv_v = 1.0 / (flat_var + sig_nug**2 + 1e-6)
        wk = kern * inv_v
        num = np.bincount(tgt_idx, weights=wk * flat_val, minlength=len(y_t))
        den = np.bincount(tgt_idx, weights=wk, minlength=len(y_t))
        sig2 = sig_st**2
        pred = (sig2 * num) / (1.0 + sig2 * den)
        loss = float(np.average((y_t - pred) ** 2, weights=w_t))
        return loss, pred

    x0 = np.array([math.log(0.25), math.log(0.75), math.log(0.015), math.log(0.04)])
    res = minimize(
        lambda th: _eval_st(
            math.exp(np.clip(th[0], -3.5, 0.7)),
            math.exp(np.clip(th[1], -2.5, 1.5)),
            math.exp(np.clip(th[2], -6.5, -1.5)),
            math.exp(np.clip(th[3], -5.0, -1.0)),
        )[0],
        x0,
        method="Nelder-Mead",
        options={"maxiter": 100, "xatol": 1e-2, "fatol": 1e-6},
    )
    ell_opt = math.exp(float(np.clip(res.x[0], -3.5, 0.7)))
    tau_opt = math.exp(float(np.clip(res.x[1], -2.5, 1.5)))
    sig_opt = math.exp(float(np.clip(res.x[2], -6.5, -1.5)))
    nug_opt = math.exp(float(np.clip(res.x[3], -5.0, -1.0)))
    _, pred_opt = _eval_st(ell_opt, tau_opt, sig_opt, nug_opt)

    rmse_b = float(np.sqrt(np.average(y_t**2, weights=w_t)))
    rmse_a = float(np.sqrt(np.average((y_t - pred_opt) ** 2, weights=w_t)))
    lobo_r2 = float(1.0 - (rmse_a**2) / max(rmse_b**2, 1e-12))
    print(
        f"  [Micro-ST Residual Kriging] LOBO opt: ell_s={ell_opt * 1000:.0f}m, tau_t={tau_opt:.2f}yr, "
        f"sig_st={sig_opt:.4f}, sig_nug={nug_opt:.4f} | LOBO R²={100 * lobo_r2:.2f}% (RMSE {rmse_b:.4f}->{rmse_a:.4f})"
    )
    return MicroSTResidualKriging(
        trees_by_lm=trees_by_lm,
        bldg_ids_by_lm=bldg_ids_by_lm,
        bldg_xy_by_lm=bldg_xy_by_lm,
        node_ptr_by_lm=node_ptr_by_lm,
        node_time_by_lm=node_time_by_lm,
        node_val_by_lm=node_val_by_lm,
        node_var_by_lm=node_var_by_lm,
        ell_space_km=ell_opt,
        tau_time_yr=tau_opt,
        sigma_st=sig_opt,
        sigma_nug=nug_opt,
        lobo_rmse_before=rmse_b,
        lobo_rmse_after=rmse_a,
        lobo_r2=lobo_r2,
    )


def fit_barrier_spatiotemporal_kriging(
    df_tr: pd.DataFrame,
    orig_bldg_ids: np.ndarray,
    alpha_b_mean: np.ndarray,
    alpha_b_sd: np.ndarray,
    *,
    mode: str,
    dyn_resid_tr: np.ndarray | None = None,
    sigma_obs: float = 0.045,
    tau_unit: float = 0.040,
    seed: int = 20261213,
) -> BarrierSpatiotemporalKriging:
    """Fit static (Euclidean or Barrier+Anisotropic) and optional micro-ST NNGP kriging strictly on training data."""
    b_meta = (
        df_tr[["bldg_idx", "x_km", "y_km", "boro", "neighbourhood"]]
        .drop_duplicates("bldg_idx")
        .set_index("bldg_idx")
        .loc[orig_bldg_ids]
    )
    b_xy = b_meta[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    b_lm = classify_landmass(
        b_meta["boro"].to_numpy(), b_meta["neighbourhood"].to_numpy()
    )

    static_models: dict[int, LandmassStaticKriging] = {}
    if mode == "euclidean_static":
        static_models[-1] = _fit_one_static_kriging(
            b_xy, alpha_b_mean, alpha_b_sd, landmass=-1, anisotropic_mn=False, seed=seed
        )
    else:
        for lm_k, aniso in ((0, True), (1, False), (2, False)):
            m = b_lm == lm_k
            if m.sum() >= 5:
                static_models[lm_k] = _fit_one_static_kriging(
                    b_xy[m],
                    alpha_b_mean[m],
                    alpha_b_sd[m],
                    landmass=lm_k,
                    anisotropic_mn=aniso,
                    seed=seed,
                )

    micro_st = None
    if mode == "barrier_aniso_spatiotemporal" and dyn_resid_tr is not None:
        micro_st = _fit_micro_st_residual_kriging(
            df_tr, dyn_resid_tr, sigma_obs=sigma_obs, tau_unit=tau_unit, seed=seed
        )

    return BarrierSpatiotemporalKriging(
        mode=mode, static_models=static_models, micro_st=micro_st
    )


def predict_barrier_static_kriging(
    krig: BarrierSpatiotemporalKriging,
    query_xy: np.ndarray,
    query_lm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict conditional static alpha_b mean & variance ratio respecting East-River barrier & MN anisotropy."""
    n = len(query_xy)
    pred_mean = np.zeros(n, dtype=np.float64)
    var_ratio = np.ones(n, dtype=np.float64)
    if n == 0:
        return pred_mean, var_ratio
    s3 = math.sqrt(3.0)

    def _run_model(
        m: LandmassStaticKriging, sub_xy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        ns = len(sub_xy)
        if m.sigma_sp < 1e-6 or ns == 0:
            return np.zeros(ns, dtype=np.float64), np.ones(ns, dtype=np.float64)
        raw_c = (
            rotate_mn_grid(sub_xy, 1.0, 1.0)
            if m.anisotropic_mn
            else sub_xy.astype(np.float64)
        )
        sc = np.column_stack([raw_c[:, 0] / m.ell_x_km, raw_c[:, 1] / m.ell_y_km])
        K = m.n_neighbors
        sp2 = m.sigma_sp**2
        nug2 = m.sigma_nug**2
        tot2 = sp2 + nug2
        diag_idx = np.arange(K)
        pm = np.empty(ns, dtype=np.float64)
        vr = np.empty(ns, dtype=np.float64)
        for s in range(0, ns, 8000):
            e = min(s + 8000, ns)
            d_nn, idx_nn = m.tree.query(sc[s:e], k=K, workers=-1)
            if K == 1:
                d_nn = d_nn[:, None]
                idx_nn = idx_nn[:, None]
            c_nn = m.train_coords[idx_nn]
            diff = c_nn[:, :, None, :] - c_nn[:, None, :, :]
            D_kk = np.sqrt(np.sum(diff * diff, axis=-1))
            r_kk = s3 * D_kk
            K_kk = sp2 * (1.0 + r_kk) * np.exp(-r_kk)
            K_kk[:, diag_idx, diag_idx] += nug2 + m.train_ab_var[idx_nn] + 1e-6
            r_star = s3 * d_nn
            k_star = sp2 * (1.0 + r_star) * np.exp(-r_star)
            y_nn = m.train_ab_mean[idx_nn]
            alpha_w = np.linalg.solve(K_kk, y_nn[:, :, None])[:, :, 0]
            pm[s:e] = np.sum(k_star * alpha_w, axis=1)
            w_k = np.linalg.solve(K_kk, k_star[:, :, None])[:, :, 0]
            cond_var = np.maximum(tot2 - np.sum(k_star * w_k, axis=1), nug2)
            vr[s:e] = np.clip(cond_var / max(tot2, 1e-12), 0.15, 1.0)
        return pm, vr

    if krig.mode == "euclidean_static":
        pm, vr = _run_model(krig.static_models[-1], query_xy)
        return pm, vr

    for lm_k, m in krig.static_models.items():
        mask = query_lm == lm_k
        if mask.any():
            pm, vr = _run_model(m, query_xy[mask])
            pred_mean[mask] = pm
            var_ratio[mask] = vr
    return pred_mean, var_ratio


def predict_micro_st_kriging(
    micro: MicroSTResidualKriging | None,
    query_bldg_ids: np.ndarray,
    query_xy: np.ndarray,
    query_lm: np.ndarray,
    query_year: np.ndarray,
    *,
    causal_time_cutoff: float | None = None,
    strict_past_only: bool = False,
    n_bldg_neighbors: int = 24,
) -> np.ndarray:
    """Predict local dynamic building-neighborhood residual shift strictly excluding self building & respecting OOT time."""
    n = len(query_xy)
    out = np.zeros(n, dtype=np.float64)
    if micro is None or micro.sigma_st < 1e-5 or n == 0:
        return out

    sig2 = micro.sigma_st**2
    nug2 = micro.sigma_nug**2
    ell = micro.ell_space_km
    tau = micro.tau_time_yr

    for lm_k in (0, 1):
        if lm_k not in micro.trees_by_lm:
            continue
        rows = np.where(query_lm == lm_k)[0]
        if len(rows) == 0:
            continue
        bids_tr = micro.bldg_ids_by_lm[lm_k]
        ptr = micro.node_ptr_by_lm[lm_k]
        nt = micro.node_time_by_lm[lm_k]
        nv = micro.node_val_by_lm[lm_k]
        nvar = micro.node_var_by_lm[lm_k]
        tree = micro.trees_by_lm[lm_k]

        # Deduplicate by (bldg_idx, quarter_bin) for super fast batch evaluation
        q_bin = np.floor(query_year[rows] * 4.0).astype(np.int64)
        keys = query_bldg_ids[rows] * 10000 + (q_bin - 8000)
        _, first_i, inv_i = np.unique(keys, return_index=True, return_inverse=True)
        u_rows = rows[first_i]
        u_xy = query_xy[u_rows]
        u_bid = query_bldg_ids[u_rows]
        u_yr = query_year[u_rows]

        k_q = min(n_bldg_neighbors + 1, len(bids_tr))
        dists, nbrs = tree.query(u_xy, k=k_q, workers=-1)
        u_pred = np.zeros(len(u_rows), dtype=np.float64)
        for i_u in range(len(u_rows)):
            b_self = u_bid[i_u]
            t_q = u_yr[i_u]
            num = 0.0
            den = 0.0
            for j in range(k_q):
                nb = int(nbrs[i_u, j])
                if bids_tr[nb] == b_self:
                    continue
                d_val = float(dists[i_u, j])
                if d_val > 4.0 * ell:
                    break
                p0, p1 = ptr[nb], ptr[nb + 1]
                t_nb = nt[p0:p1]
                if causal_time_cutoff is not None:
                    t_lim = (
                        min(t_q, causal_time_cutoff)
                        if strict_past_only
                        else causal_time_cutoff
                    )
                    ok = (t_nb <= t_lim) & (np.abs(t_q - t_nb) <= 3.0 * tau + 1.0)
                elif strict_past_only:
                    ok = (t_nb <= t_q) & ((t_q - t_nb) <= 3.0 * tau + 0.5)
                else:
                    ok = np.abs(t_q - t_nb) <= 3.0 * tau + 0.5
                if ok.any():
                    dt_nb = np.abs(t_q - t_nb[ok])
                    kern = np.exp(-(d_val / ell) - (dt_nb / tau))
                    wk = kern / (nvar[p0:p1][ok] + nug2 + 1e-6)
                    num += float(np.dot(wk, nv[p0:p1][ok]))
                    den += float(wk.sum())
            if den > 0.0:
                u_pred[i_u] = (sig2 * num) / (1.0 + sig2 * den)
        out[rows] = u_pred[inv_i]

    return out


def evaluate_posterior_predictive_st(
    Z_test: np.ndarray,
    H_test: np.ndarray,
    y_test: np.ndarray,
    bldg_idx_test: np.ndarray,
    line_idx_test: np.ndarray,
    unit_idx_test: np.ndarray,
    xy_test: np.ndarray,
    lm_test: np.ndarray,
    year_test: np.ndarray,
    *,
    phi_draws: np.ndarray,
    gamma_draws: np.ndarray,
    hyper_draws: np.ndarray,
    alpha_b_mean: np.ndarray,
    alpha_b_sd: np.ndarray,
    alpha_l_mean: np.ndarray,
    alpha_l_sd: np.ndarray,
    alpha_l_active: np.ndarray,
    alpha_u_mean: np.ndarray,
    alpha_u_sd: np.ndarray,
    orig_bldg_ids: np.ndarray,
    orig_line_ids: np.ndarray,
    orig_unit_ids: np.ndarray,
    kriging_model: BarrierSpatiotemporalKriging | None = None,
    has_shared_line_test: np.ndarray | None = None,
    extra_pred_offset_draws: np.ndarray | None = None,
    causal_time_cutoff: float | None = None,
    strict_past_only: bool = False,
    n_mc_draws: int = 180,
    seed: int = 20261213,
    return_point_preds: bool = False,
) -> dict[str, Any]:
    """Exact 4-regime Student-t posterior predictive evaluator with Barrier-Aware Anisotropic & Micro-ST Kriging."""
    rng = np.random.default_rng(seed)
    n_test = len(y_test)
    S_total = len(phi_draws)
    draw_idxs = np.linspace(0, S_total - 1, min(n_mc_draws, S_total), dtype=int)
    M = len(draw_idxs)

    b_map = {int(bid): i for i, bid in enumerate(orig_bldg_ids)}
    l_map = {int(lid): i for i, lid in enumerate(orig_line_ids)}
    u_map = {int(uid): i for i, uid in enumerate(orig_unit_ids)}
    b_pos = np.array([b_map.get(int(b), -1) for b in bldg_idx_test], dtype=np.int64)
    l_pos = np.array([l_map.get(int(l), -1) for l in line_idx_test], dtype=np.int64)
    u_pos = np.array([u_map.get(int(u), -1) for u in unit_idx_test], dtype=np.int64)

    seen_b = b_pos >= 0
    seen_l_active = (l_pos >= 0) & alpha_l_active[np.maximum(l_pos, 0)]
    seen_u = u_pos >= 0

    ab_m = np.where(seen_b, alpha_b_mean[np.maximum(b_pos, 0)], 0.0)
    ab_s = np.where(seen_b, alpha_b_sd[np.maximum(b_pos, 0)], 0.0)
    b_scale_mult = np.ones(n_test, dtype=np.float64)

    if kriging_model is not None and (~seen_b).any():
        unseen_mask = ~seen_b
        unseen_rows = np.where(unseen_mask)[0]
        _, first_rel, ub_inv = np.unique(
            bldg_idx_test[unseen_mask], return_index=True, return_inverse=True
        )
        ub_xy = xy_test[unseen_rows[first_rel]]
        ub_lm = lm_test[unseen_rows[first_rel]]
        k_mean, k_vratio = predict_barrier_static_kriging(kriging_model, ub_xy, ub_lm)
        ab_m[unseen_mask] = k_mean[ub_inv]
        b_scale_mult[unseen_mask] = np.sqrt(k_vratio[ub_inv])

    # Optional micro-ST residual shift (strictly excluding self building & respecting causal time cutoff)
    micro_st_shift = np.zeros(n_test, dtype=np.float64)
    if kriging_model is not None and kriging_model.micro_st is not None:
        micro_st_shift = predict_micro_st_kriging(
            kriging_model.micro_st,
            bldg_idx_test,
            xy_test,
            lm_test,
            year_test,
            causal_time_cutoff=causal_time_cutoff,
            strict_past_only=strict_past_only,
        )

    al_m = np.where(seen_l_active, alpha_l_mean[np.maximum(l_pos, 0)], 0.0)
    al_s = np.where(seen_l_active, alpha_l_sd[np.maximum(l_pos, 0)], 0.0)
    au_m = np.where(seen_u, alpha_u_mean[np.maximum(u_pos, 0)], 0.0)
    au_s = np.where(seen_u, alpha_u_sd[np.maximum(u_pos, 0)], 0.0)

    draw_new_line = (
        (~seen_l_active) & (has_shared_line_test > 0.5)
        if has_shared_line_test is not None
        else np.zeros(n_test, dtype=bool)
    )

    phi_mean = phi_draws.mean(axis=0)
    mu_fixed_mean = (Z_test @ phi_mean.astype(np.float32)).astype(np.float64)
    off_mean = (
        extra_pred_offset_draws.mean(axis=1)
        if extra_pred_offset_draws is not None
        else 0.0
    )
    y_hat_mean = mu_fixed_mean + ab_m + al_m + au_m + micro_st_shift + off_mean

    err = y_test - y_hat_mean
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    mdape = float(
        np.median(np.abs(np.exp(y_hat_mean) - np.exp(y_test)) / np.exp(y_test)) * 100.0
    )
    r2 = float(
        1.0 - np.sum(err**2) / max(np.sum((y_test - np.mean(y_test)) ** 2), 1e-12)
    )

    H_aug = np.column_stack([np.ones(n_test, dtype=np.float32), H_test])
    phi_sub = phi_draws[draw_idxs].astype(np.float32)
    gam_sub = gamma_draws[draw_idxs]
    hyp_sub = hyper_draws[draw_idxs]

    elpd_vec = np.empty(n_test, dtype=np.float64)
    cov80_vec = np.empty(n_test, dtype=np.bool_)
    cov95_vec = np.empty(n_test, dtype=np.bool_)

    chunk = 25000
    for s in range(0, n_test, chunk):
        e = min(s + chunk, n_test)
        nc = e - s
        mu_f = (Z_test[s:e] @ phi_sub.T).astype(np.float64) + micro_st_shift[s:e, None]
        if extra_pred_offset_draws is not None:
            mu_f = mu_f + extra_pred_offset_draws[s:e]

        tau_b_m = hyp_sub[:, 3][None, :]
        nu_b_m = hyp_sub[:, 7]
        t_b = rng.standard_normal((nc, M)) / np.sqrt(
            rng.gamma(0.5 * nu_b_m, 2.0 / nu_b_m, size=(nc, M))
        )
        ab_draw = np.where(
            seen_b[s:e, None],
            ab_m[s:e, None] + ab_s[s:e, None] * rng.standard_normal((nc, M)),
            ab_m[s:e, None] + (b_scale_mult[s:e, None] * tau_b_m) * t_b,
        )

        tau_l_m = hyp_sub[:, 2][None, :]
        nu_l_m = hyp_sub[:, 6]
        t_l = rng.standard_normal((nc, M)) / np.sqrt(
            rng.gamma(0.5 * nu_l_m, 2.0 / nu_l_m, size=(nc, M))
        )
        al_draw = np.where(
            seen_l_active[s:e, None],
            al_m[s:e, None] + al_s[s:e, None] * rng.standard_normal((nc, M)),
            np.where(draw_new_line[s:e, None], tau_l_m * t_l, 0.0),
        )

        tau_u_m = hyp_sub[:, 1][None, :]
        nu_u_m = hyp_sub[:, 5]
        t_u = rng.standard_normal((nc, M)) / np.sqrt(
            rng.gamma(0.5 * nu_u_m, 2.0 / nu_u_m, size=(nc, M))
        )
        au_draw = np.where(
            seen_u[s:e, None],
            au_m[s:e, None] + au_s[s:e, None] * rng.standard_normal((nc, M)),
            tau_u_m * t_u,
        )

        log_sig_c = np.clip((H_aug[s:e] @ gam_sub.T).astype(np.float64), -4.5, 1.5)
        sig_c = np.exp(log_sig_c)
        nu_e_m = hyp_sub[:, 4]

        resid_c = y_test[s:e, None] - (mu_f + ab_draw + al_draw + au_draw)
        half_nu = 0.5 * nu_e_m[None, :]
        half_nu1 = 0.5 * (nu_e_m[None, :] + 1.0)
        c_t = (
            gammaln(half_nu1) - gammaln(half_nu) - 0.5 * np.log(nu_e_m[None, :] * np.pi)
        )
        lpd_m = (
            c_t
            - log_sig_c
            - half_nu1 * np.log1p((resid_c / sig_c) ** 2 / nu_e_m[None, :])
        )
        t_eps = rng.standard_normal((nc, M)) / np.sqrt(
            rng.gamma(0.5 * nu_e_m, 2.0 / nu_e_m, size=(nc, M))
        )

        mx = lpd_m.max(axis=1)
        elpd_vec[s:e] = mx + np.log(np.mean(np.exp(lpd_m - mx[:, None]), axis=1))

        y_pred = mu_f + ab_draw + al_draw + au_draw + sig_c * t_eps
        q025, q10, q90, q975 = np.quantile(y_pred, [0.025, 0.10, 0.90, 0.975], axis=1)
        yt = y_test[s:e]
        cov80_vec[s:e] = (yt >= q10) & (yt <= q90)
        cov95_vec[s:e] = (yt >= q025) & (yt <= q975)

    res = {
        "n_test": int(n_test),
        "n_seen_bldg": int(seen_b.sum()),
        "n_seen_line_active": int(seen_l_active.sum()),
        "n_seen_unit": int(seen_u.sum()),
        "rmse_log": rmse,
        "mae_log": mae,
        "mdape_pct": mdape,
        "r2": r2,
        "elpd_mean": float(elpd_vec.mean()),
        "cov80": float(cov80_vec.mean()),
        "cov95": float(cov95_vec.mean()),
    }
    if return_point_preds:
        res["_y_hat"] = y_hat_mean
        res["_elpd_vec"] = elpd_vec
        res["_cov80_vec"] = cov80_vec
        res["_cov95_vec"] = cov95_vec
    return res


def summarize_slice_metrics(
    y_true: np.ndarray,
    y_hat: np.ndarray,
    elpd_vec: np.ndarray,
    cov80_vec: np.ndarray,
    cov95_vec: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compute clean RMSE, MdAPE, ELPD, and coverage on any boolean diagnostic slice."""
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    yt = y_true[mask]
    yh = y_hat[mask]
    err = yt - yh
    return {
        "n": n,
        "rmse_log": round(float(np.sqrt(np.mean(err**2))), 5),
        "mdape_pct": round(
            float(np.median(np.abs(np.exp(yh) - np.exp(yt)) / np.exp(yt)) * 100.0), 3
        ),
        "bias_log": round(float(np.mean(yh - yt)), 5),
        "elpd_mean": round(float(elpd_vec[mask].mean()), 5),
        "cov80": round(float(cov80_vec[mask].mean()), 4),
        "cov95": round(float(cov95_vec[mask].mean()), 4),
    }
