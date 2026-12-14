"""Causal DAG-aligned Structural Design Matrix Builder with 3-Way Mundlak CRE & Whitened 2D Matérn-3/2 GPs.

Every column of the structural design matrix Z belongs to an explicit causal layer of the SCM DAG:
  Layer 0: Intercept & explicit policy shock steps (FARE Act 2025-06-11, HSTPA 2019-06)
  Layer 1: Monthly market-wide rent index (2014-01..2026-12) with break-aware RW2 precision
  Layer 2: Borough x Time & Bedroom x Time smooth deviations + Borough x Fourier seasonality
  Layer 3: Neighborhood hierarchical random intercepts (195 StreetEasy neighborhoods)
  Layer 4: Coarse 2D whitened Matérn-3/2 Spatial GP (l = 2.5 km, K = 80)
  Layer 5: Fine 2D whitened Matérn-3/2 Spatial GP (l = 0.65 km, K = 220)
  Layer 6: Spatiotemporal 2D WFH & Gentrification Drift GP (l = 3.0 km, K = 45 x 3 time bases)
  Layer 7: Structural Causal Effects (weakly informative prior, zero shrinkage bias):
           7a. Observable Urban & Geospatial Amenities L_b
           7b. Building Structural Capital, Amenities & Regulation B_b, Reg_b
           7c. Unit Physical Capital X_u & Nonlinear Floor x Elevator x Height curve
           7d. Orthogonalized Interior Area Mediator (log_sqft_resid from joint sqft sub-model)
           7e. Time-Varying Unit Amenities & Condition M_ut with 3-Way Mundlak CRE decomposition
               (Within-Unit FE beta^(W) + Within-Building FE beta^(B) + Between-Building beta^(Bldg))

Strictly zero-leakage: all spatial knots, GP whitening factors, sqft mediator expectations, and
Mundlak group means are fitted exclusively on `train_mask` and projected cleanly onto unseen units/buildings.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Time-varying unit treatments given full 3-way Mundlak decomposition:
#   (x_it - x_bar_u) [Within-Unit FE], (x_bar_u - x_bar_b) [Within-Building FE], x_bar_b [Between-Building]
# Note: Durable appliance installs (in_unit_laundry, dishwasher, central_ac) are causally forward-filled
# within unit (cummax chronologically) to eliminate 1->0 broker omission attenuation while preserving 0->1 upgrades!
DURABLE_UPGRADE_COLS = [
    "in_unit_laundry",
    "dishwasher",
    "central_ac",
]

# Strictly fixed physical unit structures consolidated to training-only unit consensus to eliminate
# the 49%-89% broker checkbox omission rate that otherwise causes severe within-unit attenuation!
FIXED_UNIT_CONSENSUS_BINARY = [
    "balcony",
    "terrace",
    "private_garden",
    "private_roof",
    "patio",
    "private_outdoor",
    "view_park",
    "view_water",
    "view_skyline",
    "view_city",
    "view_garden",
    "duplex_triplex",
    "penthouse",
    "is_loft",
    "railroad",
    "basement_garden",
    "flex_convertible",
    "alcove",
    "high_ceilings",
    "exposed_brick",
    "fireplace",
]

MUNDLAK_3WAY_COLS = [
    "in_unit_laundry",
    "dishwasher",
    "central_ac",
    "hardwood",
    "renovated",
    "newly_renovated",
    "gut_renovated",
    "rent_stabilized_text",
    "income_restricted_text",
    "no_fee_text",
    "broker_fee_text",
    "src_feed",
    "src_owner",
]

# Fixed unit attributes given 2-way Mundlak decomposition:
#   x_u [Within-Building FE causal slope] + x_bar_b [Building-level confounding control]
MUNDLAK_UNIT_TO_BLDG_COLS = [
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
    "private_garden",
    "private_roof",
    "view_park",
    "view_water",
    "view_skyline",
    "duplex_triplex",
    "penthouse",
    "is_loft",
    "railroad",
    "basement_garden",
    "high_ceilings",
    "exposed_brick",
    "fireplace",
    "has_sqft",
]

# Building attributes given Neighborhood-level Mundlak controls so building effects are within-neighborhood identified
MUNDLAK_BLDG_TO_HOOD_COLS = [
    "bldg_elevator",
    "bldg_doorman_full",
    "bldg_gym",
    "era_2015_plus",
    "statutory_rs_eligible",
]


def _kmeans_knots(
    xy: np.ndarray, k: int, seed: int = 42, max_iter: int = 35
) -> np.ndarray:
    """Fast deterministic k-means++ knot placement in 2D Euclidean space."""
    rng = np.random.default_rng(seed)
    n = len(xy)
    if n <= k:
        return xy.copy()
    # Subsample up to 40,000 unique building points for speed
    if n > 40000:
        idx = rng.choice(n, size=40000, replace=False)
        pts = xy[idx]
    else:
        pts = xy
    m = len(pts)
    # k-means++ initialization
    centers = np.empty((k, 2), dtype=np.float64)
    centers[0] = pts[rng.integers(m)]
    d2 = np.sum((pts - centers[0]) ** 2, axis=1)
    for c in range(1, k):
        probs = d2 / max(d2.sum(), 1e-12)
        centers[c] = pts[rng.choice(m, p=probs)]
        new_d2 = np.sum((pts - centers[c]) ** 2, axis=1)
        d2 = np.minimum(d2, new_d2)
    # Lloyd iterations
    for _ in range(max_iter):
        # Compute nearest center in chunks to save RAM
        labels = np.empty(m, dtype=np.int32)
        for s in range(0, m, 10000):
            e = min(s + 10000, m)
            diff = pts[s:e, None, :] - centers[None, :, :]
            labels[s:e] = np.argmin(np.sum(diff * diff, axis=2), axis=1)
        new_centers = centers.copy()
        for c in range(k):
            mask = labels == c
            if mask.any():
                new_centers[c] = pts[mask].mean(axis=0)
        if np.max(np.abs(new_centers - centers)) < 1e-4:
            centers = new_centers
            break
        centers = new_centers
    return centers


def _matern32_whitener(
    knots: np.ndarray, lengthscale: float, jitter: float = 1e-5
) -> np.ndarray:
    """Compute inverse square root K^{-1/2} of Matérn-3/2 kernel matrix on knots."""
    diff = knots[:, None, :] - knots[None, :, :]
    d = np.sqrt(np.sum(diff * diff, axis=2))
    r = np.sqrt(3.0) * d / lengthscale
    K = (1.0 + r) * np.exp(-r)
    K[np.diag_indices_from(K)] += jitter
    eigvals, eigvecs = np.linalg.eigh(K)
    eigvals = np.maximum(eigvals, 1e-6)
    return (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T


def _matern32_basis(
    xy: np.ndarray, knots: np.ndarray, lengthscale: float, whitener: np.ndarray
) -> np.ndarray:
    """Evaluate whitened 2D Matérn-3/2 GP basis Phi(x) @ K^{-1/2} in float32."""
    n = len(xy)
    k = len(knots)
    out = np.empty((n, k), dtype=np.float32)
    chunk = 100000
    s3_l = np.sqrt(3.0) / lengthscale
    W32 = whitener.astype(np.float32)
    K32 = knots.astype(np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        dx = xy[s:e, 0:1] - K32[:, 0][None, :]
        dy = xy[s:e, 1:2] - K32[:, 1][None, :]
        r = np.hypot(dx, dy) * s3_l
        phi = (1.0 + r) * np.exp(-r)
        out[s:e] = phi @ W32
    return out


def _rw2_precision(
    m: int,
    break_indices: tuple[int, ...] = (),
    break_weight: float = 0.04,
    ridge: float = 1e-4,
) -> np.ndarray:
    """Build (m x m) weighted Second-Order Random Walk precision matrix with regime-break knots."""
    P = np.zeros((m, m), dtype=np.float64)
    for i in range(m - 2):
        w = (
            break_weight
            if (
                i in break_indices
                or (i + 1) in break_indices
                or (i + 2) in break_indices
            )
            else 1.0
        )
        v = np.zeros(m, dtype=np.float64)
        v[i] = 1.0
        v[i + 1] = -2.0
        v[i + 2] = 1.0
        P += w * np.outer(v, v)
    P[np.diag_indices(m)] += ridge
    return P


def _piecewise_linear_spline(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Evaluate linear hat-function B-spline basis (partition of unity) on 1D knots."""
    n = len(x)
    m = len(knots)
    B = np.zeros((n, m), dtype=np.float32)
    xc = np.clip(x, knots[0], knots[-1])
    idx = np.clip(np.searchsorted(knots, xc, side="right") - 1, 0, m - 2)
    t = (xc - knots[idx]) / (knots[idx + 1] - knots[idx])
    rows = np.arange(n)
    B[rows, idx] = (1.0 - t).astype(np.float32)
    B[rows, idx + 1] = t.astype(np.float32)
    return B


@dataclass
class PriorGroup:
    name: str
    start: int
    end: int
    precision_template: np.ndarray  # (d, d) unscaled P_g (None => identity)
    rank: float
    learn_lambda: bool
    init_lambda: float
    prior_a: float = 1.0
    prior_b: float = 0.01


@dataclass
class DesignArtifact:
    col_names: list[str]
    col_groups: dict[str, str]
    prior_groups: list[PriorGroup]
    # Fitted training-only transformation state
    hood_names: list[str]
    knots_sp1: np.ndarray
    whitener_sp1: np.ndarray
    knots_sp2: np.ndarray
    whitener_sp2: np.ndarray
    knots_spt: np.ndarray
    whitener_spt: np.ndarray
    seg_time_knots: np.ndarray
    sqft_mediator_table: dict[tuple[int, int, str], float]
    sqft_mediator_global: float
    # Training Mundlak group-mean lookup maps (keyed by bldg_idx, unit_idx, hood_idx)
    unit_means_3way: pd.DataFrame
    bldg_means_3way: pd.DataFrame
    bldg_means_unit: pd.DataFrame
    hood_means_bldg: pd.DataFrame
    # Training-only physical unit consensus maps (eliminates within-unit broker omission attenuation!)
    unit_consensus_binary: pd.DataFrame
    unit_consensus_floor: pd.Series
    unit_consensus_log_sqft: pd.Series
    unit_durable_last_state: pd.DataFrame
    col_scale_stats: dict[str, tuple[float, float]] = field(default_factory=dict)
    include_mundlak: bool = True
    include_spatial: bool = True
    include_spatiotemporal: bool = True
    n_months: int = 156  # month_idx 0 (2014-01) .. 155 (2026-12)
    h_col_names: list[str] = field(default_factory=list)


def _derive_base_indicators(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute clean deterministic listing/building indicator arrays used across DAG layers."""
    d: dict[str, np.ndarray] = {}

    boro = df["boro"].to_numpy()
    d["boro_bk"] = (boro == "BK").astype(np.float32)
    d["boro_qn"] = (boro == "QN").astype(np.float32)
    d["boro_mn"] = (boro == "MN").astype(np.float32)

    bed = df["bedrooms"].to_numpy(dtype=np.int32)
    d["bed_0"] = (bed == 0).astype(np.float32)
    d["bed_2"] = (bed == 2).astype(np.float32)
    d["bed_3"] = (bed == 3).astype(np.float32)
    d["bed_4"] = (bed == 4).astype(np.float32)
    d["bed_5"] = (bed >= 5).astype(np.float32)
    d["bed_2plus"] = (bed >= 2).astype(np.float32)
    d["bed_4plus"] = (bed >= 4).astype(np.float32)

    fb = df["full_baths"].to_numpy(dtype=np.int32)
    hb = df["half_baths"].to_numpy(dtype=np.int32)
    d["full_bath_2"] = (fb == 2).astype(np.float32)
    d["full_bath_3"] = (fb == 3).astype(np.float32)
    d["full_bath_4p"] = (fb >= 4).astype(np.float32)
    d["full_bath_3p"] = (fb >= 3).astype(np.float32)
    d["has_half_bath"] = (hb >= 1).astype(np.float32)

    src = df["source_type"].fillna("PARTNER").to_numpy()
    d["src_feed"] = (src == "FEED").astype(np.float32)
    d["src_owner"] = (src == "OWNER").astype(np.float32)

    # Era indicators relative to classic NYC pre-war (1920-1945)
    yb = df["year_built"].to_numpy(dtype=np.float64)
    yb_ok = np.isfinite(yb) & (yb >= 1800) & (yb <= 2026)
    d["era_pre1900"] = (yb_ok & (yb < 1900)).astype(np.float32)
    d["era_1900_1919"] = (yb_ok & (yb >= 1900) & (yb <= 1919)).astype(np.float32)
    d["era_1946_1973"] = (yb_ok & (yb >= 1946) & (yb <= 1973)).astype(np.float32)
    d["era_1974_1999"] = (yb_ok & (yb >= 1974) & (yb <= 1999)).astype(np.float32)
    d["era_2000_2014"] = (yb_ok & (yb >= 2000) & (yb <= 2014)).astype(np.float32)
    d["era_2015_plus"] = (yb_ok & (yb >= 2015)).astype(np.float32)
    d["era_missing"] = (~yb_ok).astype(np.float32)

    la = df["last_alter_year"].to_numpy(dtype=np.float64)
    d["recent_major_alter"] = (np.isfinite(la) & (la >= 2000)).astype(np.float32)

    # Building class relative to C (walk-up multifamily rental)
    bcp = df["pluto_bldg_class_prefix"].fillna("OTHER").to_numpy()
    d["cls_D_elev"] = (bcp == "D").astype(np.float32)
    d["cls_R_condo"] = (bcp == "R").astype(np.float32)
    d["cls_B_2fam"] = (bcp == "B").astype(np.float32)
    d["cls_A_1fam"] = (bcp == "A").astype(np.float32)
    d["cls_S_mixed"] = (bcp == "S").astype(np.float32)
    d["cls_other"] = (~np.isin(bcp, ["A", "B", "C", "D", "R", "S"])).astype(np.float32)

    # Copy direct binary/continuous columns needed for Mundlak & structural blocks
    direct_cols = [
        "in_unit_laundry",
        "dishwasher",
        "central_ac",
        "hardwood",
        "renovated",
        "newly_renovated",
        "gut_renovated",
        "rent_stabilized_text",
        "income_restricted_text",
        "no_fee_text",
        "broker_fee_text",
        "balcony",
        "terrace",
        "private_garden",
        "private_roof",
        "patio",
        "private_outdoor",
        "view_park",
        "view_water",
        "view_skyline",
        "view_city",
        "view_garden",
        "duplex_triplex",
        "penthouse",
        "is_loft",
        "railroad",
        "basement_garden",
        "flex_convertible",
        "alcove",
        "high_ceilings",
        "exposed_brick",
        "fireplace",
        "has_sqft",
        "bldg_elevator",
        "bldg_doorman_full",
        "bldg_doorman_virtual",
        "bldg_concierge",
        "bldg_gym",
        "bldg_pool",
        "bldg_roof_deck",
        "bldg_shared_outdoor",
        "bldg_laundry",
        "bldg_live_in_super",
        "bldg_parking",
        "bldg_package_room",
        "bldg_bike_room",
        "statutory_rs_eligible",
        "in_historic_district",
        "is_individual_landmark",
        "pluto_flood_zone",
        "has_ground_retail",
        "major_park_front_50m",
        "any_park_front_50m",
        "on_through_truck_35m",
        "on_local_truck_35m",
    ]
    for c in direct_cols:
        d[c] = np.nan_to_num(df[c].to_numpy(dtype=np.float32), nan=0.0)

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
    return d


def fit_design_artifact(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    *,
    include_mundlak: bool = True,
    include_spatial: bool = True,
    include_spatiotemporal: bool = True,
    k_sp1: int = 80,
    k_sp2: int = 220,
    k_spt: int = 45,
    seed: int = 20261212,
) -> DesignArtifact:
    """Fit all zero-leakage basis parameters, spatial knots, sqft mediator expectations & Mundlak means on train_mask."""
    tr = df.loc[train_mask]
    d_tr = _derive_base_indicators(tr)

    # 1. Neighborhood index vocabulary (ordered by hood_idx)
    hood_df = (
        df[["hood_idx", "neighbourhood"]].drop_duplicates().sort_values("hood_idx")
    )
    hood_names = hood_df["neighbourhood"].tolist()

    # 2. Building-unique coordinates from training set for spatial GP knot placement
    b_xy_df = tr[["bldg_idx", "x_km", "y_km"]].drop_duplicates("bldg_idx")
    b_xy = b_xy_df[["x_km", "y_km"]].to_numpy(dtype=np.float64)

    knots_sp1 = _kmeans_knots(b_xy, k=k_sp1, seed=seed + 1)
    whitener_sp1 = _matern32_whitener(knots_sp1, lengthscale=2.5)

    knots_sp2 = _kmeans_knots(b_xy, k=k_sp2, seed=seed + 2)
    whitener_sp2 = _matern32_whitener(knots_sp2, lengthscale=0.65)

    knots_spt = _kmeans_knots(b_xy, k=k_spt, seed=seed + 3)
    whitener_spt = _matern32_whitener(knots_spt, lengthscale=3.0)

    # 3. Segment-time knots: semi-annual from 2014.0 to 2026.5 (26 knots)
    seg_time_knots = np.linspace(2014.0, 2026.95, 27, dtype=np.float64)

    # 4. Structural mediator expectation E[log_sqft | bedrooms, full_baths_cap, boro] (training only!)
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

    # 4b. Training-only physical unit consensus (eliminates 49%-89% broker omission attenuation!)
    #     For fixed physical structures: unit has feature if share >= 0.25 (or reported on >= 1 of 1-3 ads)
    u_bin_df = pd.DataFrame({c: d_tr[c] for c in FIXED_UNIT_CONSENSUS_BINARY})
    u_bin_df["unit_idx"] = tr["unit_idx"].to_numpy()
    u_bin_grp = u_bin_df.groupby("unit_idx")[FIXED_UNIT_CONSENSUS_BINARY]
    u_bin_mean = u_bin_grp.mean()
    u_bin_max = u_bin_grp.max()
    u_bin_cnt = u_bin_grp.size()
    # Require >= 25% reporting share if unit has >= 4 ads (filters single typos), else max() for 1-3 ads!
    unit_consensus_binary = pd.DataFrame(
        np.where(
            u_bin_cnt.to_numpy()[:, None] >= 4,
            (u_bin_mean.to_numpy() >= 0.25),
            (u_bin_max.to_numpy() >= 0.5),
        ),
        index=u_bin_mean.index,
        columns=FIXED_UNIT_CONSENSUS_BINARY,
        dtype=np.float32,
    )

    # Unit consensus floor (median of valid floors observed in training)
    fl_tr = tr["floor_num"].to_numpy(dtype=np.float32)
    fl_ok = np.isfinite(fl_tr) & (fl_tr >= 0) & (fl_tr <= 110)
    unit_consensus_floor = (
        pd.Series(fl_tr[fl_ok], index=tr["unit_idx"].to_numpy()[fl_ok])
        .groupby(level=0)
        .median()
        .astype(np.float32)
    )

    # Unit consensus log_sqft (median of valid log_sqft observed in training)
    sq_tr_all = tr["log_sqft"].to_numpy(dtype=np.float32)
    unit_consensus_log_sqft = (
        pd.Series(sq_tr_all[sq_mask], index=tr["unit_idx"].to_numpy()[sq_mask])
        .groupby(level=0)
        .median()
        .astype(np.float32)
    )

    # Causal chronological forward-fill (cummax) for durable appliance upgrades (in_unit_laundry, dishwasher, central_ac)
    # Eliminates bogus 1->0 broker omissions while preserving 100% of genuine 0->1 upgrades!
    dur_df = pd.DataFrame({c: d_tr[c] for c in DURABLE_UPGRADE_COLS})
    dur_df["unit_idx"] = tr["unit_idx"].to_numpy()
    dur_df["day"] = tr["day_since_2014"].to_numpy()
    dur_df["_pos"] = np.arange(len(tr))
    dur_sorted = dur_df.sort_values(["unit_idx", "day", "_pos"])
    for c in DURABLE_UPGRADE_COLS:
        dur_sorted[c] = dur_sorted.groupby("unit_idx")[c].cummax()
    unit_durable_last_state = (
        dur_sorted.groupby("unit_idx")[DURABLE_UPGRADE_COLS].last().astype(np.float32)
    )
    # Restore original row order for Mundlak means
    dur_ff = dur_sorted.sort_values("_pos")
    for c in DURABLE_UPGRADE_COLS:
        d_tr[c] = dur_ff[c].to_numpy(dtype=np.float32)

    # Replace fixed physical binary traits in d_tr with unit consensus before computing building Mundlak means!
    u_tr_idx = tr["unit_idx"].to_numpy()
    u_cons_aligned = unit_consensus_binary.reindex(u_tr_idx)
    for c in FIXED_UNIT_CONSENSUS_BINARY:
        d_tr[c] = u_cons_aligned[c].to_numpy(dtype=np.float32)
    d_tr["private_outdoor_other"] = np.clip(
        d_tr["private_outdoor"]
        - np.maximum.reduce(
            [
                d_tr["balcony"],
                d_tr["terrace"],
                d_tr["private_garden"],
                d_tr["private_roof"],
                d_tr["patio"],
            ]
        ),
        0.0,
        1.0,
    )

    # 5. Mundlak group means strictly from training rows (using cleaned physical consensus & forward-filled durables!)
    tmp_3w = pd.DataFrame({c: d_tr[c] for c in MUNDLAK_3WAY_COLS})
    tmp_3w["unit_idx"] = u_tr_idx
    tmp_3w["bldg_idx"] = tr["bldg_idx"].to_numpy()
    unit_means_3way = (
        tmp_3w.groupby("unit_idx")[MUNDLAK_3WAY_COLS].mean().astype(np.float32)
    )
    bldg_means_3way = (
        tmp_3w.groupby("bldg_idx")[MUNDLAK_3WAY_COLS].mean().astype(np.float32)
    )

    # Also compute training log_sqft_resid building mean (using unit-consensus log_sqft!)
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

    tmp_ub = pd.DataFrame({c: d_tr[c] for c in MUNDLAK_UNIT_TO_BLDG_COLS})
    tmp_ub["log_sqft_resid"] = lsq_resid
    tmp_ub["bldg_idx"] = tr["bldg_idx"].to_numpy()
    bldg_means_unit = (
        tmp_ub.groupby("bldg_idx")[MUNDLAK_UNIT_TO_BLDG_COLS + ["log_sqft_resid"]]
        .mean()
        .astype(np.float32)
    )

    # Building-to-neighborhood Mundlak means (unique building weighted)
    tmp_bh = pd.DataFrame({c: d_tr[c] for c in MUNDLAK_BLDG_TO_HOOD_COLS})
    tmp_bh["bldg_idx"] = tr["bldg_idx"].to_numpy()
    tmp_bh["hood_idx"] = tr["hood_idx"].to_numpy()
    tmp_bh_uniq = tmp_bh.drop_duplicates("bldg_idx")
    hood_means_bldg = (
        tmp_bh_uniq.groupby("hood_idx")[MUNDLAK_BLDG_TO_HOOD_COLS]
        .mean()
        .astype(np.float32)
    )

    return DesignArtifact(
        col_names=[],
        col_groups={},
        prior_groups=[],
        hood_names=hood_names,
        knots_sp1=knots_sp1,
        whitener_sp1=whitener_sp1,
        knots_sp2=knots_sp2,
        whitener_sp2=whitener_sp2,
        knots_spt=knots_spt,
        whitener_spt=whitener_spt,
        seg_time_knots=seg_time_knots,
        sqft_mediator_table=sqft_mediator_table,
        sqft_mediator_global=sqft_mediator_global,
        unit_means_3way=unit_means_3way,
        bldg_means_3way=bldg_means_3way,
        bldg_means_unit=bldg_means_unit,
        hood_means_bldg=hood_means_bldg,
        unit_consensus_binary=unit_consensus_binary,
        unit_consensus_floor=unit_consensus_floor,
        unit_consensus_log_sqft=unit_consensus_log_sqft,
        unit_durable_last_state=unit_durable_last_state,
        include_mundlak=include_mundlak,
        include_spatial=include_spatial,
        include_spatiotemporal=include_spatiotemporal,
    )


def build_heteroskedasticity_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Build design matrix H for log(sigma_i) = gamma_0 + H_i @ gamma_sigma (observation scale heteroskedasticity)."""
    bed = df["bedrooms"].to_numpy(dtype=np.int32)
    boro = df["boro"].to_numpy()
    yr = df["year"].to_numpy(dtype=np.int32)
    cols = [
        ("h_bed_0", (bed == 0).astype(np.float32)),
        ("h_bed_2", (bed == 2).astype(np.float32)),
        ("h_bed_3", (bed == 3).astype(np.float32)),
        ("h_bed_4p", (bed >= 4).astype(np.float32)),
        ("h_boro_bk", (boro == "BK").astype(np.float32)),
        ("h_boro_qn", (boro == "QN").astype(np.float32)),
        ("h_covid_2020_21", ((yr == 2020) | (yr == 2021)).astype(np.float32)),
        ("h_post_2022", (yr >= 2022).astype(np.float32)),
        ("h_has_sqft", df["has_sqft"].to_numpy(dtype=np.float32)),
        ("h_bldg_elev", df["bldg_elevator"].to_numpy(dtype=np.float32)),
        ("h_stat_rs", df["statutory_rs_eligible"].to_numpy(dtype=np.float32)),
        ("h_delisted", df["is_delisted"].to_numpy(dtype=np.float32)),
    ]
    names = [c[0] for c in cols]
    H = np.column_stack([c[1] for c in cols]).astype(np.float32)
    return H, names


def transform_design_matrix(
    df: pd.DataFrame,
    art: DesignArtifact,
    *,
    is_training: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact float32 design matrix Z (N x P) and heteroskedasticity matrix H (N x Q).

    When `is_training=True`, populates `art.col_names`, `art.col_groups`, `art.prior_groups`, `art.h_col_names`.
    When `is_training=False`, strictly uses training-fitted state (unseen units/buildings fall back cleanly
    with zero target or cross-test-row leakage!).
    """
    n = len(df)
    d = _derive_base_indicators(df)
    uidx_all = df["unit_idx"].to_numpy()

    # Apply training-only physical unit consensus for fixed unit traits (zero leakage for unseen test units!)
    u_cons_df = art.unit_consensus_binary.reindex(uidx_all)
    for c in FIXED_UNIT_CONSENSUS_BINARY:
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

    # Apply causal forward-fill for durable appliance upgrades (in_unit_laundry, dishwasher, central_ac)
    if is_training:
        dur_df = pd.DataFrame({c: d[c] for c in DURABLE_UPGRADE_COLS})
        dur_df["unit_idx"] = uidx_all
        dur_df["day"] = df["day_since_2014"].to_numpy()
        dur_df["_pos"] = np.arange(n)
        dur_s = dur_df.sort_values(["unit_idx", "day", "_pos"])
        for c in DURABLE_UPGRADE_COLS:
            dur_s[c] = dur_s.groupby("unit_idx")[c].cummax()
        dur_ff = dur_s.sort_values("_pos")
        for c in DURABLE_UPGRADE_COLS:
            d[c] = dur_ff[c].to_numpy(dtype=np.float32)
    else:
        # For seen test units, carry forward last known training durable state (max with current listing, zero future leakage!)
        last_dur = art.unit_durable_last_state.reindex(uidx_all)
        for c in DURABLE_UPGRADE_COLS:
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
        prior_a: float = 1.0,
        prior_b: float = 0.01,
    ) -> None:
        nonlocal cursor
        mat32 = np.ascontiguousarray(mat, dtype=np.float32)
        assert mat32.shape == (n, len(names)), (
            f"Shape mismatch in {group_name}: {mat32.shape} vs {len(names)}"
        )
        assert np.isfinite(mat32).all(), f"Non-finite entries in block {group_name}"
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
                name=group_name,
                start=cursor,
                end=cursor + dim,
                precision_template=P_t,
                rank=rk,
                learn_lambda=learn_lambda,
                init_lambda=init_lambda,
                prior_a=prior_a,
                prior_b=prior_b,
            )
        )
        cursor += dim

    # =========================================================================
    # LAYER 0: Intercept & Explicit Policy Break Terms (weakly informative prior)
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
    # Treatment intensity for FARE Act: 1 - pre_fare_nofee_combined_share (historically broker-fee buildings!)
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
        ("boro_bk_main", d["boro_bk"]),
        ("boro_qn_main", d["boro_qn"]),
    ]
    add_block(
        "intercept_macro_breaks",
        [c[0] for c in b0_cols],
        np.column_stack([c[1] for c in b0_cols]),
        learn_lambda=False,
        init_lambda=0.0625,  # prior std = 4.0 (virtually flat!)
    )

    # =========================================================================
    # LAYER 1: Monthly Market-Wide Rent Index (2014-01 .. 2026-12, break-aware RW2)
    # =========================================================================
    m_idx = np.clip(df["month_idx"].to_numpy(dtype=np.int32), 0, art.n_months - 1)
    M_mat = np.zeros((n, art.n_months), dtype=np.float32)
    M_mat[np.arange(n), m_idx] = 1.0
    # Drop month_idx=60 (2019-01, pre-COVID benchmark month) so index is anchored at 0 in Jan 2019!
    ref_m = 60
    keep_m = [i for i in range(art.n_months) if i != ref_m]
    M_red = M_mat[:, keep_m]
    # Build RW2 on full 156 months with downweighted curvature at COVID (2020-03..06 -> idx 74..77) & FARE Act (2025-06 -> idx 137)
    P_rw2_full = _rw2_precision(
        art.n_months, break_indices=(74, 75, 76, 77, 137), break_weight=0.04, ridge=1e-4
    )
    P_rw2_red = P_rw2_full[np.ix_(keep_m, keep_m)]
    m_names = [f"month_{2014 + i // 12}_{i % 12 + 1:02d}" for i in keep_m]
    add_block(
        "monthly_trend",
        m_names,
        M_red,
        precision_template=P_rw2_red,
        rank=float(len(keep_m) - 1),
        learn_lambda=True,
        init_lambda=250.0,
        prior_a=2.0,
        prior_b=0.01,
    )

    # =========================================================================
    # LAYER 2: Borough x Time, Bedroom x Time & Borough x Fourier Seasonality
    # =========================================================================
    T_sp = _piecewise_linear_spline(year_float, art.seg_time_knots)  # (N, 27)
    # Reference knot at 2019.0 (index 10) dropped so deviations are relative to 2019.0
    k_ref = int(np.argmin(np.abs(art.seg_time_knots - 2019.0)))
    k_keep = [i for i in range(len(art.seg_time_knots)) if i != k_ref]
    T_red = T_sp[:, k_keep]
    P_seg_1 = _rw2_precision(
        len(art.seg_time_knots),
        break_indices=(12, 13, 22),
        break_weight=0.08,
        ridge=1e-3,
    )[np.ix_(k_keep, k_keep)]
    seg_specs = [
        ("bk_t", d["boro_bk"]),
        ("qn_t", d["boro_qn"]),
        ("bed0_t", d["bed_0"]),
        ("bed2_t", d["bed_2"]),
        ("bed3_t", d["bed_3"]),
        ("bed4p_t", d["bed_4plus"]),
    ]
    seg_mats = []
    seg_names = []
    n_k = len(k_keep)
    P_seg_all = np.zeros((len(seg_specs) * n_k, len(seg_specs) * n_k), dtype=np.float64)
    for si, (prefix, mult) in enumerate(seg_specs):
        seg_mats.append(T_red * mult[:, None])
        for ki in k_keep:
            seg_names.append(f"{prefix}_{art.seg_time_knots[ki]:.1f}")
        P_seg_all[si * n_k : (si + 1) * n_k, si * n_k : (si + 1) * n_k] = P_seg_1
    add_block(
        "boro_bed_time",
        seg_names,
        np.hstack(seg_mats),
        precision_template=P_seg_all,
        rank=float(len(seg_specs) * (n_k - 1)),
        learn_lambda=True,
        init_lambda=100.0,
        prior_a=2.0,
        prior_b=0.02,
    )

    # Smooth within-year seasonality (3 Fourier harmonics x 3 boroughs)
    doy = df["doy"].to_numpy(dtype=np.float64)
    ang = 2.0 * np.pi * doy / 365.25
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
        "seasonality",
        [c[0] for c in seas_cols],
        np.column_stack([c[1] for c in seas_cols]),
        learn_lambda=True,
        init_lambda=50.0,
    )

    # =========================================================================
    # LAYER 3: Neighborhood Random Intercepts (195 StreetEasy neighborhoods)
    # =========================================================================
    n_hoods = len(art.hood_names)
    H_mat = np.zeros((n, n_hoods), dtype=np.float32)
    h_idx = np.clip(df["hood_idx"].to_numpy(dtype=np.int32), 0, n_hoods - 1)
    H_mat[np.arange(n), h_idx] = 1.0
    add_block(
        "neighborhood_re",
        [f"hood__{nm}" for nm in art.hood_names],
        H_mat,
        learn_lambda=True,
        init_lambda=25.0,
        prior_a=1.0,
        prior_b=0.05,
    )

    # =========================================================================
    # LAYER 4 & 5: Multi-Scale 2D Whitened Matérn-3/2 Spatial GP S(x, y)
    # =========================================================================
    xy = np.column_stack(
        [df["x_km"].to_numpy(dtype=np.float32), df["y_km"].to_numpy(dtype=np.float32)]
    )
    if art.include_spatial:
        Phi1 = _matern32_basis(
            xy, art.knots_sp1, lengthscale=2.5, whitener=art.whitener_sp1
        )
        add_block(
            "spatial_gp_coarse",
            [f"sp1_{k:03d}" for k in range(len(art.knots_sp1))],
            Phi1,
            learn_lambda=True,
            init_lambda=50.0,
            prior_a=1.5,
            prior_b=0.05,
        )
        Phi2 = _matern32_basis(
            xy, art.knots_sp2, lengthscale=0.65, whitener=art.whitener_sp2
        )
        add_block(
            "spatial_gp_fine",
            [f"sp2_{k:03d}" for k in range(len(art.knots_sp2))],
            Phi2,
            learn_lambda=True,
            init_lambda=100.0,
            prior_a=1.5,
            prior_b=0.05,
        )

    # =========================================================================
    # LAYER 6: Spatiotemporal 2D WFH & Gentrification Drift GP S_drift(x, y, t)
    # =========================================================================
    if art.include_spatiotemporal:
        Phi_t = _matern32_basis(
            xy, art.knots_spt, lengthscale=3.0, whitener=art.whitener_spt
        )
        # 3 clean temporal regime bases:
        # (1) Pre-COVID secular gentrification (2014..2019, 0 in 2019+)
        tb_pre = np.clip((year_float - 2019.0) / 5.0, -1.2, 0.0).astype(np.float32)
        # (2) COVID acute shock pulse centered late-2020 (Midtown/FiDi collapse vs outer-boro resilience)
        tb_covid = np.exp(-0.5 * ((year_float - 2020.9) / 0.55) ** 2).astype(np.float32)
        # (3) Post-COVID permanent WFH shift & post-2021 trajectory (0 pre-2020, ramps smoothly post-2020)
        tb_post = np.clip((year_float - 2020.25) / 5.0, 0.0, 1.4).astype(np.float32)
        K_t = len(art.knots_spt)
        spt_mat = np.hstack(
            [
                Phi_t * tb_pre[:, None],
                Phi_t * tb_covid[:, None],
                Phi_t * tb_post[:, None],
            ]
        )
        spt_names = (
            [f"spt_pre_{k:02d}" for k in range(K_t)]
            + [f"spt_covid_{k:02d}" for k in range(K_t)]
            + [f"spt_post_{k:02d}" for k in range(K_t)]
        )
        add_block(
            "spatiotemporal_drift_gp",
            spt_names,
            spt_mat,
            learn_lambda=True,
            init_lambda=200.0,
            prior_a=2.0,
            prior_b=0.02,
        )

    # =========================================================================
    # LAYER 7: Causal Structural Effects (ZERO shrinkage bias: weak prior std=2.0!)
    # =========================================================================
    causal_cols: list[tuple[str, np.ndarray]] = []

    # --- 7a. Urban & Geospatial Amenities L_b ---
    gtfs_mid = np.clip(df["gtfs_midtown_min"].to_numpy(dtype=np.float32), 0.0, 90.0)
    gtfs_fidi = np.clip(df["gtfs_fidi_min"].to_numpy(dtype=np.float32), 0.0, 90.0)
    causal_cols.extend(
        [
            ("urban_gtfs_mid_0_20m", np.minimum(gtfs_mid, 20.0) / 10.0),
            ("urban_gtfs_mid_20_40m", np.clip(gtfs_mid - 20.0, 0.0, 20.0) / 10.0),
            ("urban_gtfs_mid_40p", np.maximum(gtfs_mid - 40.0, 0.0) / 10.0),
            ("urban_gtfs_fidi_per10m", gtfs_fidi / 10.0),
        ]
    )
    d_sub = np.clip(df["dist_subway_km"].to_numpy(dtype=np.float32), 0.0, 5.0)
    causal_cols.extend(
        [
            ("urban_dist_subway_0_300m", np.minimum(d_sub, 0.3)),
            ("urban_dist_subway_300_800m", np.clip(d_sub - 0.3, 0.0, 0.5)),
            ("urban_dist_subway_800p", np.maximum(d_sub - 0.8, 0.0)),
            (
                "urban_log1p_routes_400m",
                np.log1p(df["subway_routes_400m"].to_numpy(dtype=np.float32)),
            ),
            (
                "urban_log1p_routes_800m",
                np.log1p(df["subway_routes_800m"].to_numpy(dtype=np.float32)),
            ),
            (
                "urban_log_jobs_3km_2019",
                np.nan_to_num(
                    df["log_jobs_access_3km_2019"].to_numpy(dtype=np.float32), nan=12.0
                )
                - 12.0,
            ),
            (
                "urban_jobs_growth_19_23",
                np.nan_to_num(
                    df["jobs_growth_19_23"].to_numpy(dtype=np.float32), nan=0.0
                ),
            ),
        ]
    )
    d_mp = df["dist_major_park_km"].to_numpy(dtype=np.float32)
    d_cp = df["dist_central_park_km"].to_numpy(dtype=np.float32)
    d_pp = df["dist_prospect_park_km"].to_numpy(dtype=np.float32)
    d_wf = df["dist_waterfront_km"].to_numpy(dtype=np.float32)
    d_el = df["dist_elevated_track_m"].to_numpy(dtype=np.float32)
    d_tr = df["dist_through_truck_m"].to_numpy(dtype=np.float32)
    causal_cols.extend(
        [
            ("urban_major_park_front_50m", d["major_park_front_50m"]),
            (
                "urban_major_park_50_150m",
                ((d_mp > 0.05) & (d_mp <= 0.15)).astype(np.float32),
            ),
            (
                "urban_major_park_150_400m",
                ((d_mp > 0.15) & (d_mp <= 0.40)).astype(np.float32),
            ),
            ("urban_any_park_front_50m", d["any_park_front_50m"]),
            ("urban_central_park_150m", (d_cp <= 0.15).astype(np.float32)),
            (
                "urban_central_park_150_400m",
                ((d_cp > 0.15) & (d_cp <= 0.40)).astype(np.float32),
            ),
            ("urban_prospect_park_150m", (d_pp <= 0.15).astype(np.float32)),
            (
                "urban_prospect_park_150_400m",
                ((d_pp > 0.15) & (d_pp <= 0.40)).astype(np.float32),
            ),
            ("urban_waterfront_100m", (d_wf <= 0.10).astype(np.float32)),
            (
                "urban_waterfront_100_300m",
                ((d_wf > 0.10) & (d_wf <= 0.30)).astype(np.float32),
            ),
            ("urban_elev_track_40m", (d_el <= 40.0).astype(np.float32)),
            (
                "urban_elev_track_40_100m",
                ((d_el > 40.0) & (d_el <= 100.0)).astype(np.float32),
            ),
            (
                "urban_elev_track_100_200m",
                ((d_el > 100.0) & (d_el <= 200.0)).astype(np.float32),
            ),
            ("urban_through_truck_35m", d["on_through_truck_35m"]),
            (
                "urban_through_truck_35_100m",
                ((d_tr > 35.0) & (d_tr <= 100.0)).astype(np.float32),
            ),
            ("urban_local_truck_35m", d["on_local_truck_35m"]),
            ("urban_historic_district", d["in_historic_district"]),
            ("urban_individual_landmark", d["is_individual_landmark"]),
            ("urban_flood_zone", d["pluto_flood_zone"]),
        ]
    )

    # --- 7b. Building Structural Capital, Amenities & Regulation B_b, Reg_b ---
    ures = np.nan_to_num(df["pluto_units_res"].to_numpy(dtype=np.float32), nan=12.0)
    tfl = np.nan_to_num(df["total_floors"].to_numpy(dtype=np.float32), nan=5.0)
    afh = df["avg_floor_height_ft"].to_numpy(dtype=np.float32)
    afh_ok = np.isfinite(afh)
    afh_c = np.where(afh_ok, afh - 11.0, 0.0).astype(np.float32)
    rapu = df["res_area_per_unit"].to_numpy(dtype=np.float32)
    rapu_ok = np.isfinite(rapu) & (rapu > 0)
    log_rapu_c = np.where(
        rapu_ok, np.log(np.where(rapu_ok, rapu, 850.0)) - np.log(850.0), 0.0
    ).astype(np.float32)
    lcov = df["lot_coverage"].to_numpy(dtype=np.float32)
    lcov_c = np.where(np.isfinite(lcov), lcov - 0.65, 0.0).astype(np.float32)

    causal_cols.extend(
        [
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
            ("bldg_log1p_units", np.log1p(np.maximum(ures, 0.0)) - np.log1p(20.0)),
            ("bldg_log1p_floors", np.log1p(np.maximum(tfl, 0.0)) - np.log1p(5.0)),
            ("bldg_avg_floor_ht_ft", afh_c / 3.0),
            ("bldg_log_res_area_per_unit", log_rapu_c),
            ("bldg_has_ground_retail", d["has_ground_retail"]),
            (
                "bldg_retail_share",
                np.nan_to_num(df["retail_share"].to_numpy(dtype=np.float32), nan=0.0),
            ),
            ("bldg_lot_coverage", lcov_c),
            ("bldg_elevator", d["bldg_elevator"]),
            ("bldg_doorman_full", d["bldg_doorman_full"]),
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
                np.nan_to_num(
                    df["bldg_rs_text_share"].to_numpy(dtype=np.float32), nan=0.0
                ),
            ),
            (
                "reg_bldg_income_restr_share",
                np.nan_to_num(
                    df["bldg_income_restricted_share"].to_numpy(dtype=np.float32),
                    nan=0.0,
                ),
            ),
        ]
    )

    # --- 7c. Unit Physical Capital X_u & Nonlinear Floor x Elevator Curve ---
    causal_cols.extend(
        [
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
    )

    # Clean Orthogonal Nonlinear Floor x Elevator Structural Curve (ref = Floor 2 for both!)
    # Uses training-only unit consensus floor to eliminate within-unit missing-floor attenuation!
    fl_raw = df["floor_num"].to_numpy(dtype=np.float32)
    fl_cons = art.unit_consensus_floor.reindex(uidx_all).to_numpy(dtype=np.float32)
    fl = np.where(np.isfinite(fl_cons), fl_cons, fl_raw)
    has_fl = np.isfinite(fl) & (fl >= 0) & (fl <= 110)
    fl_val = np.where(has_fl, np.maximum(fl, 1.0), 2.0)
    elev = d["bldg_elevator"] > 0.5
    wu = ~elev
    tfl_pos = np.where(np.isfinite(tfl) & (tfl >= 2), tfl, np.nan)
    is_top = has_fl & np.isfinite(tfl_pos) & (fl_val >= tfl_pos - 0.5) & (tfl_pos >= 3)

    causal_cols.extend(
        [
            ("floor_missing", (~has_fl).astype(np.float32)),
            # Walk-up staircase curve (strictly relative to Floor 2, mutually exclusive bins!)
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
            # Elevator height/light/view curve (strictly relative to Floor 2, mutually exclusive non-overlapping bins!)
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

    # --- 7d. Orthogonalized Interior Floor Area Mediator (using training-only unit-consensus log_sqft!) ---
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
    lsq_cons = art.unit_consensus_log_sqft.reindex(uidx_all).to_numpy(dtype=np.float32)
    lsq_eff = np.where(np.isfinite(lsq_cons), lsq_cons, lsq_raw)
    has_sq_eff = np.isfinite(lsq_eff) & (lsq_eff > 4.5) & (lsq_eff < 9.5)
    d["has_sqft"] = has_sq_eff.astype(np.float32)
    lsq_resid = np.where(has_sq_eff, np.clip(lsq_eff - exp_sq, -1.5, 1.5), 0.0).astype(
        np.float32
    )

    # Lookup training building mean for log_sqft_resid
    bidx = df["bldg_idx"].to_numpy()
    uidx = df["unit_idx"].to_numpy()
    hidx = df["hood_idx"].to_numpy()

    bldg_lsq_mean = (
        art.bldg_means_unit["log_sqft_resid"].reindex(bidx).to_numpy(dtype=np.float32)
    )
    # Zero-leakage fallback for unseen buildings: set building mean = own value so within-bldg dev = 0
    bldg_lsq_mean = np.where(np.isfinite(bldg_lsq_mean), bldg_lsq_mean, lsq_resid)
    if art.include_mundlak:
        causal_cols.extend(
            [
                ("unit_log_sqft_resid_wb", lsq_resid - bldg_lsq_mean),
                ("mundlak_bldg_log_sqft_resid", bldg_lsq_mean),
                ("unit_has_sqft", d["has_sqft"]),
            ]
        )
    else:
        causal_cols.extend(
            [
                ("unit_log_sqft_resid", lsq_resid),
                ("unit_has_sqft", d["has_sqft"]),
            ]
        )

    # Private outdoor, views & unit architecture
    causal_cols.extend(
        [
            ("unit_balcony", d["balcony"]),
            ("unit_terrace", d["terrace"]),
            ("unit_private_garden", d["private_garden"]),
            ("unit_private_roof", d["private_roof"]),
            ("unit_patio", d["patio"]),
            ("unit_private_outdoor_other", d["private_outdoor_other"]),
            ("unit_view_park", d["view_park"]),
            ("unit_view_water", d["view_water"]),
            ("unit_view_skyline", d["view_skyline"]),
            ("unit_view_city", d["view_city"]),
            ("unit_view_garden", d["view_garden"]),
            ("unit_duplex_triplex", d["duplex_triplex"]),
            ("unit_penthouse", d["penthouse"]),
            ("unit_is_loft", d["is_loft"]),
            ("unit_railroad", d["railroad"]),
            ("unit_basement_garden", d["basement_garden"]),
            ("unit_flex_convertible", d["flex_convertible"]),
            ("unit_alcove", d["alcove"]),
            ("unit_high_ceilings", d["high_ceilings"]),
            ("unit_exposed_brick", d["exposed_brick"]),
            ("unit_fireplace", d["fireplace"]),
        ]
    )

    # --- 7e. Time-Varying Unit Amenities & Condition M_ut (3-Way Mundlak Decomposition!) ---
    if art.include_mundlak:
        u_m_df = art.unit_means_3way.reindex(uidx)
        b_m_df = art.bldg_means_3way.reindex(bidx)
        for c in MUNDLAK_3WAY_COLS:
            x = d[c]
            xb = b_m_df[c].to_numpy(dtype=np.float32)
            xu = u_m_df[c].to_numpy(dtype=np.float32)
            # Zero-leakage fallbacks for unseen units / unseen buildings:
            # Seen building, unseen unit -> xu = x (within-unit=0, within-bldg=x-xb)
            # Unseen building -> xb = x, xu = x (within-unit=0, within-bldg=0, bldg_mean=x)
            xb_clean = np.where(np.isfinite(xb), xb, x)
            xu_clean = np.where(np.isfinite(xu), xu, x)
            causal_cols.append((f"tv_{c}__within_unit", x - xu_clean))
            causal_cols.append((f"tv_{c}__within_bldg", xu_clean - xb_clean))
            causal_cols.append((f"mundlak_bldg_{c}", xb_clean))

        # Building-level Mundlak controls for fixed unit traits (de-confounds X_u from alpha_b!)
        bu_df = art.bldg_means_unit.reindex(bidx)
        for c in MUNDLAK_UNIT_TO_BLDG_COLS:
            xb = bu_df[c].to_numpy(dtype=np.float32)
            xb_clean = np.where(np.isfinite(xb), xb, d[c])
            causal_cols.append((f"mundlak_bldg_{c}", xb_clean))

        # Neighborhood-level Mundlak controls for building traits (de-confounds B_b from hood sorting!)
        hb_df = art.hood_means_bldg.reindex(hidx)
        for c in MUNDLAK_BLDG_TO_HOOD_COLS:
            xh = hb_df[c].to_numpy(dtype=np.float32)
            xh_clean = np.where(np.isfinite(xh), xh, d[c])
            causal_cols.append((f"mundlak_hood_{c}", xh_clean))
    else:
        for c in MUNDLAK_3WAY_COLS:
            causal_cols.append((f"tv_{c}", d[c]))

    add_block(
        "causal_structural_effects",
        [c[0] for c in causal_cols],
        np.column_stack([c[1] for c in causal_cols]),
        learn_lambda=False,
        init_lambda=0.25,  # prior std = 2.0 (weakly informative, zero shrinkage bias!)
    )

    Z = np.hstack(blocks).astype(np.float32)
    H, h_names = build_heteroskedasticity_matrix(df)

    if is_training:
        art.col_names = col_names
        art.col_groups = col_groups
        art.prior_groups = prior_groups
        art.h_col_names = h_names

    return Z, H
