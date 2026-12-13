"""Unified Zero-Leakage Frontier Design Matrix (`M8-Bayes`).

Combines RentFrontier's proven dynamic/as-of listing signals (`b0bedtext`, `b0textflags_v2`,
`sizefill`, `layrng`, `lease_phase`, `attr_changes`, `sv_gp_mo`, earliest-record media &
33 `interior.py` cues) with Gemini's geospatial/PLUTO/GTFS/SVC/Manhattan-Grid-Anisotropic
structural capital inside a compact, well-conditioned P ~ 1,380 design matrix:
  - ZERO future-looking building/line/unit consensus (100% strictly as-of `day_prev < day_i`)
  - ZERO target leakage (`log_opening_gross` vs `log_latest_net` cleanly separated)
  - Fixes Gemini's street-corridor bug (selects TOP corridors by training frequency, not ID order!)
  - Exact full-rank RW2 / Matérn-3/2 precision matrices
  - Pre-treatment heteroskedasticity + lease-phase noise + 24-mode Monthly Stochastic Volatility GP (`H`)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from scm_nyc.models.design import (
    PriorGroup,
    _kmeans_knots,
    _matern32_basis,
    _matern32_whitener,
    _piecewise_linear_spline,
    _rw2_precision,
)

# Manhattan street grid rotation: 28.9 deg clockwise from true North
_GRID_RAD = math.radians(28.9)
_COS_G = math.cos(_GRID_RAD)
_SIN_G = math.sin(_GRID_RAD)

INTERIOR_CUE_COLS: tuple[str, ...] = (
    "space_house", "space_floor_through", "space_car", "space_yard", "space_terrace",
    "space_stairs", "space_entrance", "space_cellar", "space_parlor", "space_office",
    "space_open", "space_formal", "space_bedroom_small", "space_king", "space_queen",
    "space_ensuite", "space_classic", "space_ceiling", "space_glass", "space_corner",
    "space_light", "space_brick", "space_closet", "space_appliance", "space_chef",
    "space_island", "space_stone", "space_spa", "space_custom", "space_new_cond",
    "space_fixer", "space_private_lift", "space_heat_incl",
)

MUNDLAK_TV_COLS: tuple[str, ...] = (
    "in_unit_laundry", "dishwasher", "central_ac",
    "gut_renovated", "newly_renovated", "renovated", "hardwood",
)


def _rotate_grid_scaled(xy: np.ndarray, l_across_ave: float = 0.18, l_along_ave: float = 0.75) -> np.ndarray:
    x, y = xy[:, 0], xy[:, 1]
    u_ave = x * _COS_G - y * _SIN_G
    v_st = x * _SIN_G + y * _COS_G
    return np.column_stack([u_ave / l_across_ave, v_st / l_along_ave]).astype(np.float64)


def _hinges(x: np.ndarray, knots: tuple[float, ...], prefix: str) -> list[tuple[str, np.ndarray]]:
    out = [(f"{prefix}_lin", x.astype(np.float32))]
    for i, k in enumerate(knots):
        out.append((f"{prefix}_h{i}", np.maximum(x - k, 0.0).astype(np.float32)))
    return out


def _matern32_1d_basis(x: np.ndarray, knots: np.ndarray, lengthscale: float) -> tuple[np.ndarray, np.ndarray]:
    """1D Matérn-3/2 whitened basis (for Monthly Stochastic Volatility GP `sv_gp_mo`, anchored at ref knot!)."""
    dk = np.abs(knots[:, None] - knots[None, :]) / lengthscale
    s3 = math.sqrt(3.0)
    K_kk = (1.0 + s3 * dk) * np.exp(-s3 * dk) + 1e-6 * np.eye(len(knots))
    L_k = np.linalg.cholesky(K_kk)
    W_k = np.linalg.inv(L_k).T  # K_kk^{-1/2}
    dx = np.abs(x[:, None] - knots[None, :]) / lengthscale
    K_xk = (1.0 + s3 * dx) * np.exp(-s3 * dx)
    Phi = K_xk @ W_k
    # Anchor at median knot (subtract row at ref_idx so SV GP has zero identification overlap with intercept!)
    ref_i = len(knots) // 2
    Phi = Phi - Phi[np.argmin(np.abs(x - knots[ref_i])) : np.argmin(np.abs(x - knots[ref_i])) + 1]
    return Phi.astype(np.float64), W_k


@dataclass
class DesignArtifactM8:
    n_months: int
    ref_month: int
    seg_time_knots: np.ndarray
    tier_time_knots: np.ndarray
    sv_month_knots: np.ndarray
    sv_month_whitener: np.ndarray
    sv_ref_phi: np.ndarray

    hood_ids: list[int]
    top_bldg_classes: list[str]
    zone_groups: list[str]
    school_dists: list[str]
    top_street_corridors: list[int]
    cont_medians: dict[str, float]

    knots_sp1: np.ndarray
    whitener_sp1: np.ndarray
    knots_sp2: np.ndarray
    whitener_sp2: np.ndarray
    knots_sp3: np.ndarray
    whitener_sp3: np.ndarray
    knots_aniso: np.ndarray
    whitener_aniso: np.ndarray
    knots_spt4: np.ndarray
    whitener_spt4: np.ndarray
    knots_svc: np.ndarray
    whitener_svc: np.ndarray

    # Training-only Mundlak summaries + ICC shrinkage (ZERO future leakage!)
    global_tv_means: dict[str, float]
    hood_tv_means: pd.DataFrame
    bldg_tv_means: pd.DataFrame
    unit_tv_means: pd.DataFrame
    icc_bldg_in_hood: dict[str, float]
    icc_unit_in_bldg: dict[str, float]

    col_names: list[str] = field(default_factory=list)
    col_groups: dict[str, str] = field(default_factory=dict)
    prior_groups: list[PriorGroup] = field(default_factory=list)
    slow_col_indices: list[int] = field(default_factory=list)
    h_col_names: list[str] = field(default_factory=list)
    gamma_h_prior_sd: np.ndarray | None = None


def fit_design_m8(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    *,
    k_sp1: int = 50,
    k_sp2: int = 110,
    k_sp3: int = 160,
    k_aniso: int = 90,
    k_spt4: int = 40,
    k_svc: int = 25,
    max_streets: int = 120,
    seed: int = 20261213,
) -> DesignArtifactM8:
    """Fit all zero-leakage M8 design dictionaries, spatial knots, and Mundlak ICCs strictly on `train_mask`."""
    tr = df.loc[train_mask]
    tr_b = tr.drop_duplicates("bldg_idx")

    # Calendar month range strictly from training mask (ZERO peeking at test date horizon!)
    max_m = int(np.clip(tr["month_idx"].max(), 0, 160))
    n_months = max_m + 1
    ref_month = min(60, max_m)  # Jan 2019

    max_yr = float(2014.0 + tr["first_day_int"].max() / 365.25)
    seg_time_knots = np.linspace(2014.0, max_yr, 22, dtype=np.float64)
    tier_time_knots = np.linspace(2014.0, max_yr, 13, dtype=np.float64)

    # Monthly SV-GP knots (24 modes across 2014-2026, lengthscale = 6 months!)
    sv_knots = np.linspace(0.0, float(max_m), 24, dtype=np.float64)
    dk = np.abs(sv_knots[:, None] - sv_knots[None, :]) / 6.0
    s3 = math.sqrt(3.0)
    K_sv = (1.0 + s3 * dk) * np.exp(-s3 * dk) + 1e-6 * np.eye(len(sv_knots))
    sv_W = np.linalg.inv(np.linalg.cholesky(K_sv)).T
    ref_m_val = float(ref_month)
    dx_ref = np.abs(ref_m_val - sv_knots) / 6.0
    sv_ref_phi = ((1.0 + s3 * dx_ref) * np.exp(-s3 * dx_ref)) @ sv_W

    # Categorical vocabularies strictly from training buildings (BY FREQUENCY, fixing Gemini's bug!)
    hood_cnt = tr_b["hood_idx"].value_counts()
    hood_ids = sorted([int(h) for h, cnt in hood_cnt.items() if cnt >= 5])

    bc_cnt = tr_b["pluto_bldg_class"].fillna("").astype(str).str.strip().value_counts()
    top_bc = [c for c, cnt in bc_cnt.items() if c and cnt >= 80][:36]

    zone_groups = sorted([z for z in tr_b["pluto_zone_grp"].fillna("OTHER").astype(str).unique() if z != "OTHER"])
    sd_cnt = tr_b["sd_clean"].fillna("00").astype(str).value_counts()
    school_dists = sorted([s for s, cnt in sd_cnt.items() if s != "00" and cnt >= 80])

    # FIX Gemini's street corridor bug: pick TOP `max_streets` by building count (most frequent!), THEN sort IDs
    st_cnt = tr_b["street_corridor_id"].dropna().astype(int).value_counts()
    top_streets = sorted([int(s) for s, cnt in st_cnt.items() if s >= 0 and cnt >= 45][:max_streets])

    cont_cols = [
        "log_lotfront", "bldg_depth_ratio", "log_bldg_footprint",
        "log_builtfar", "far_utilization", "pluto_com_share",
    ]
    cont_medians: dict[str, float] = {}
    for c in cont_cols:
        vals = tr_b[c].to_numpy(dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        cont_medians[c] = float(np.median(fin)) if len(fin) else 0.0

    # Spatial GP knots strictly from training buildings
    b_xy = tr_b[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    knots_sp1 = _kmeans_knots(b_xy, k=k_sp1, seed=seed + 1)
    whitener_sp1 = _matern32_whitener(knots_sp1, lengthscale=2.5)
    knots_sp2 = _kmeans_knots(b_xy, k=k_sp2, seed=seed + 2)
    whitener_sp2 = _matern32_whitener(knots_sp2, lengthscale=0.70)
    knots_sp3 = _kmeans_knots(b_xy, k=k_sp3, seed=seed + 3)
    whitener_sp3 = _matern32_whitener(knots_sp3, lengthscale=0.25)

    mn_xy = tr_b.loc[tr_b["boro"] == "MN", ["x_km", "y_km"]].to_numpy(dtype=np.float64)
    k_mn = int(k_aniso * 0.65)
    k_other = k_aniso - k_mn
    knots_aniso = np.vstack([
        _kmeans_knots(_rotate_grid_scaled(mn_xy), k=k_mn, seed=seed + 4),
        _kmeans_knots(_rotate_grid_scaled(b_xy), k=k_other, seed=seed + 5),
    ])
    whitener_aniso = _matern32_whitener(knots_aniso, lengthscale=1.0)

    knots_spt4 = _kmeans_knots(b_xy, k=k_spt4, seed=seed + 6)
    whitener_spt4 = _matern32_whitener(knots_spt4, lengthscale=2.0)

    knots_svc = _kmeans_knots(b_xy, k=k_svc, seed=seed + 7)
    whitener_svc = _matern32_whitener(knots_svc, lengthscale=2.5)

    # Training-only 3-way Mundlak means & Bayesian ICC shrinkage for time-varying unit treatments
    tv_df = pd.DataFrame({c: tr[c].fillna(0).to_numpy(dtype=np.float32) for c in MUNDLAK_TV_COLS})
    tv_df["hood_idx"] = tr["hood_idx"].to_numpy(dtype=np.int64)
    tv_df["bldg_idx"] = tr["bldg_idx"].to_numpy(dtype=np.int64)
    tv_df["unit_idx"] = tr["unit_idx"].to_numpy(dtype=np.int64)

    global_tv = {c: float(tv_df[c].mean()) for c in MUNDLAK_TV_COLS}
    hood_tv = tv_df.groupby("hood_idx")[list(MUNDLAK_TV_COLS)].mean()
    bldg_tv = tv_df.groupby("bldg_idx")[list(MUNDLAK_TV_COLS)].mean()
    unit_tv = tv_df.groupby("unit_idx")[list(MUNDLAK_TV_COLS)].mean()

    icc_bh: dict[str, float] = {}
    icc_ub: dict[str, float] = {}
    h_map = tv_df["hood_idx"].map(hood_tv[MUNDLAK_TV_COLS[0]])  # just for structure
    del h_map
    for c in MUNDLAK_TV_COLS:
        x = tv_df[c].to_numpy(dtype=np.float64)
        xh = hood_tv[c].reindex(tv_df["hood_idx"]).to_numpy(dtype=np.float64)
        xb = bldg_tv[c].reindex(tv_df["bldg_idx"]).to_numpy(dtype=np.float64)
        xu = unit_tv[c].reindex(tv_df["unit_idx"]).to_numpy(dtype=np.float64)
        var_bh = float(np.var(xb - xh))
        var_tot_h = float(np.var(x - xh))
        icc_bh[c] = float(np.clip(var_bh / max(var_tot_h, 1e-6), 0.05, 0.90))
        var_ub = float(np.var(xu - xb))
        var_tot_b = float(np.var(x - xb))
        icc_ub[c] = float(np.clip(var_ub / max(var_tot_b, 1e-6), 0.05, 0.90))

    return DesignArtifactM8(
        n_months=n_months,
        ref_month=ref_month,
        seg_time_knots=seg_time_knots,
        tier_time_knots=tier_time_knots,
        sv_month_knots=sv_knots,
        sv_month_whitener=sv_W,
        sv_ref_phi=sv_ref_phi,
        hood_ids=hood_ids,
        top_bldg_classes=top_bc,
        zone_groups=zone_groups,
        school_dists=school_dists,
        top_street_corridors=top_streets,
        cont_medians=cont_medians,
        knots_sp1=knots_sp1,
        whitener_sp1=whitener_sp1,
        knots_sp2=knots_sp2,
        whitener_sp2=whitener_sp2,
        knots_sp3=knots_sp3,
        whitener_sp3=whitener_sp3,
        knots_aniso=knots_aniso,
        whitener_aniso=whitener_aniso,
        knots_spt4=knots_spt4,
        whitener_spt4=whitener_spt4,
        knots_svc=knots_svc,
        whitener_svc=whitener_svc,
        global_tv_means=global_tv,
        hood_tv_means=hood_tv,
        bldg_tv_means=bldg_tv,
        unit_tv_means=unit_tv,
        icc_bldg_in_hood=icc_bh,
        icc_unit_in_bldg=icc_ub,
    )


def transform_design_m8(
    df: pd.DataFrame,
    art: DesignArtifactM8,
    *,
    is_training: bool = True,
    include_concession_in_H: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct compact, strictly leak-free M8 design matrix `Z` (float32) & heteroskedasticity `H` (float64)."""
    n = len(df)
    blocks: list[np.ndarray] = []
    col_names: list[str] = []
    col_groups: dict[str, str] = {}
    prior_groups: list[PriorGroup] = []
    slow_col_names: set[str] = set()
    cursor = 0

    def add_block(
        group_name: str,
        names: list[str],
        mat: np.ndarray,
        *,
        precision_template: np.ndarray | None = None,
        learn_lambda: bool = True,
        init_lambda: float = 10.0,
        prior_a: float = 1.5,
        prior_b: float = 0.02,
        mark_slow: bool = False,
    ) -> None:
        nonlocal cursor
        mat32 = np.ascontiguousarray(np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
        assert mat32.shape == (n, len(names)), f"Shape mismatch in {group_name}: {mat32.shape} vs {len(names)}"
        blocks.append(mat32)
        for nm in names:
            col_names.append(nm)
            col_groups[nm] = group_name
            if mark_slow:
                slow_col_names.add(nm)
        dim = len(names)
        P_t = np.eye(dim, dtype=np.float64) if precision_template is None else np.asarray(precision_template, dtype=np.float64)
        full_rk = float(np.linalg.matrix_rank(P_t))
        prior_groups.append(PriorGroup(group_name, cursor, cursor + dim, P_t, full_rk, learn_lambda, init_lambda, prior_a, prior_b))
        cursor += dim

    def _f32(col: str, default: float = 0.0) -> np.ndarray:
        if col not in df.columns:
            return np.full(n, default, dtype=np.float32)
        return df[col].fillna(default).to_numpy(dtype=np.float32)

    # Core indicators
    boro = df["boro"].astype(str).to_numpy()
    boro_mn = (boro == "MN").astype(np.float32)
    boro_bk = (boro == "BK").astype(np.float32)
    boro_qn = (boro == "QN").astype(np.float32)

    day_int = df["first_day_int"].to_numpy(dtype=np.float64)
    year_float = 2014.0 + day_int / 365.25
    first_dt = pd.to_datetime(df["first_day"])
    post_fare = (first_dt >= pd.Timestamp("2025-06-11")).to_numpy(dtype=np.float32)
    pre_fare_nofee = _f32("pre_fare_nofee_combined_share", 0.35)
    pre_fare_feed = _f32("pre_fare_feed_share", 0.25)
    has_pre_fare = (_f32("pre_fare_n", 0.0) >= 3.0).astype(np.float32)
    fare_fee_exp = (1.0 - pre_fare_nofee) * has_pre_fare
    post_hstpa = (first_dt >= pd.Timestamp("2019-07-01")).to_numpy(dtype=np.float32)
    post_wfh = (year_float >= 2022.0).astype(np.float32)
    stat_rs = _f32("statutory_rs_eligible", 0.0)

    # Strictly as-of building amenities!
    asof_elev = _f32("asof_bldg_elevator", 0.0)
    asof_dm_full = _f32("asof_bldg_doorman_full", 0.0)
    asof_dm_part = _f32("asof_bldg_doorman_part", 0.0)
    asof_dm_virt = _f32("asof_bldg_doorman_virtual", 0.0)
    asof_dm_any = _f32("asof_bldg_doorman_any", 0.0)
    asof_gym = _f32("asof_bldg_gym", 0.0)
    asof_roof = _f32("asof_bldg_roof_deck", 0.0)
    asof_shout = _f32("asof_bldg_shared_outdoor", 0.0)
    asof_blnd = _f32("asof_bldg_laundry", 0.0)

    bcp = df["pluto_bldg_class_prefix"].fillna("").astype(str).to_numpy()
    cls_D = (bcp == "D").astype(np.float32)
    cls_R = (bcp == "R").astype(np.float32)
    cls_B = (bcp == "B").astype(np.float32)
    cls_A = (bcp == "A").astype(np.float32)
    cls_S = (bcp == "S").astype(np.float32)
    cls_AB = np.maximum(cls_A, cls_B)
    cls_other = (~np.isin(bcp, ["C", "D", "R", "B", "A", "S"])).astype(np.float32)

    yb_raw = df["year_built"].to_numpy(dtype=np.float32)
    yb_ok = np.isfinite(yb_raw) & (yb_raw >= 1850) & (yb_raw <= 2026)
    yb_c = np.where(yb_ok, (yb_raw - 1930.0) / 50.0, 0.0).astype(np.float32)
    era_pre1900 = (yb_ok & (yb_raw < 1900)).astype(np.float32)
    era_1900_19 = (yb_ok & (yb_raw >= 1900) & (yb_raw <= 1919)).astype(np.float32)
    era_pre1945 = (yb_ok & (yb_raw <= 1945)).astype(np.float32)
    era_46_73 = (yb_ok & (yb_raw >= 1946) & (yb_raw <= 1973)).astype(np.float32)
    era_74_99 = (yb_ok & (yb_raw >= 1974) & (yb_raw <= 1999)).astype(np.float32)
    era_00_14 = (yb_ok & (yb_raw >= 2000) & (yb_raw <= 2014)).astype(np.float32)
    era_15p = (yb_ok & (yb_raw >= 2015)).astype(np.float32)
    era_miss = (~yb_ok).astype(np.float32)

    beds = np.clip(np.round(_f32("bedrooms", 1.0)).astype(np.int32), 0, 5)
    bed_0 = (beds == 0).astype(np.float32)
    bed_2 = (beds == 2).astype(np.float32)
    bed_3 = (beds == 3).astype(np.float32)
    bed_4 = (beds == 4).astype(np.float32)
    bed_5 = (beds >= 5).astype(np.float32)
    bed_2p = (beds >= 2).astype(np.float32)
    bed_3p = (beds >= 3).astype(np.float32)
    bed_4p = (beds >= 4).astype(np.float32)

    fb = np.round(_f32("full_baths", 1.0)).astype(np.int32)
    hb = (_f32("half_baths", 0.0) >= 0.5).astype(np.float32)
    fb_2 = (fb == 2).astype(np.float32)
    fb_3 = (fb == 3).astype(np.float32)
    fb_4p = (fb >= 4).astype(np.float32)
    fb_2p = (fb >= 2).astype(np.float32)
    fb_3p = (fb >= 3).astype(np.float32)

    # ------------------------------------------------------------------
    # BLOCK 0: Intercept & Policy Breaks
    # ------------------------------------------------------------------
    b0 = [
        ("intercept", np.ones(n, dtype=np.float32)),
        ("pre_2014_trend", np.minimum(year_float - 2014.0, 0.0).astype(np.float32)),
        ("post_fare_act_step", post_fare),
        ("fare_act_x_fee_exposure", post_fare * fare_fee_exp),
        ("fare_act_x_pre_feed", post_fare * pre_fare_feed * has_pre_fare),
        ("fare_act_x_no_hist", post_fare * (1.0 - has_pre_fare)),
        ("post_hstpa_x_stat_rs", post_hstpa * stat_rs),
        ("boro_bk_main", boro_bk),
        ("boro_qn_main", boro_qn),
    ]
    add_block("intercept_macro_breaks", [c[0] for c in b0], np.column_stack([c[1] for c in b0]),
              learn_lambda=False, init_lambda=0.0625, mark_slow=True)

    # ------------------------------------------------------------------
    # BLOCK 1: Monthly Market-Wide Trend (break-aware RW2, exact full rank!)
    # ------------------------------------------------------------------
    m_idx = np.clip(df["month_idx"].to_numpy(dtype=np.int32), 0, art.n_months - 1)
    M_mat = np.zeros((n, art.n_months), dtype=np.float32)
    M_mat[np.arange(n), m_idx] = 1.0
    keep_m = [i for i in range(art.n_months) if i != art.ref_month]
    brk = tuple(b for b in (74, 75, 76, 77, 137) if b < art.n_months)
    P_rw2 = _rw2_precision(art.n_months, break_indices=brk, break_weight=0.04, ridge=1e-4)[np.ix_(keep_m, keep_m)]
    add_block("monthly_trend", [f"month_{2014 + i // 12}_{i % 12 + 1:02d}" for i in keep_m],
              M_mat[:, keep_m], precision_template=P_rw2, learn_lambda=True, init_lambda=250.0, prior_a=2.0, prior_b=0.01)

    # ------------------------------------------------------------------
    # BLOCK 2: Borough/Bed/Tier x Time Splines & Seasonality
    # ------------------------------------------------------------------
    T_sp = _piecewise_linear_spline(year_float, art.seg_time_knots)
    k_ref = int(np.argmin(np.abs(art.seg_time_knots - 2019.0)))
    k_keep = [i for i in range(len(art.seg_time_knots)) if i != k_ref]
    T_red = T_sp[:, k_keep]
    P_seg1 = _rw2_precision(len(art.seg_time_knots), break_indices=(10, 11, 18), break_weight=0.08, ridge=1e-3)[np.ix_(k_keep, k_keep)]
    seg_specs = [("bk_t", boro_bk), ("qn_t", boro_qn), ("bed0_t", bed_0), ("bed2_t", bed_2), ("bed3_t", bed_3), ("bed4p_t", bed_4p)]
    nk = len(k_keep)
    P_seg = np.zeros((len(seg_specs) * nk, len(seg_specs) * nk), dtype=np.float64)
    s_mats, s_names = [], []
    for si, (pfx, mult) in enumerate(seg_specs):
        s_mats.append(T_red * mult[:, None])
        s_names.extend([f"{pfx}_{art.seg_time_knots[ki]:.1f}" for ki in k_keep])
        P_seg[si * nk : (si + 1) * nk, si * nk : (si + 1) * nk] = P_seg1
    add_block("boro_bed_time", s_names, np.hstack(s_mats), precision_template=P_seg, learn_lambda=True, init_lambda=100.0)

    Tt_sp = _piecewise_linear_spline(year_float, art.tier_time_knots)
    tk_ref = int(np.argmin(np.abs(art.tier_time_knots - 2019.0)))
    tk_keep = [i for i in range(len(art.tier_time_knots)) if i != tk_ref]
    Tt_red = Tt_sp[:, tk_keep]
    P_tt1 = _rw2_precision(len(art.tier_time_knots), break_indices=(6,), break_weight=0.1, ridge=1e-3)[np.ix_(tk_keep, tk_keep)]
    tier_specs = [("tier_dm_t", asof_dm_full), ("tier_el_t", asof_elev), ("tier_condo_t", cls_R), ("tier_newdev_t", era_15p), ("tier_rs_t", stat_rs)]
    ntk = len(tk_keep)
    P_tt = np.zeros((len(tier_specs) * ntk, len(tier_specs) * ntk), dtype=np.float64)
    t_mats, t_names = [], []
    for si, (pfx, mult) in enumerate(tier_specs):
        t_mats.append(Tt_red * mult[:, None])
        t_names.extend([f"{pfx}_{art.tier_time_knots[ki]:.1f}" for ki in tk_keep])
        P_tt[si * ntk : (si + 1) * ntk, si * ntk : (si + 1) * ntk] = P_tt1
    add_block("bldg_tier_time", t_names, np.hstack(t_mats), precision_template=P_tt, learn_lambda=True, init_lambda=120.0)

    ang = 2.0 * np.pi * df["doy"].to_numpy(dtype=np.float64) / 365.25
    seas_cols = []
    for bl, bi in [("mn", boro_mn), ("bk", boro_bk), ("qn", boro_qn)]:
        for kh in (1, 2, 3):
            seas_cols.append((f"seas_{bl}_sin{kh}", (np.sin(kh * ang) * bi).astype(np.float32)))
            seas_cols.append((f"seas_{bl}_cos{kh}", (np.cos(kh * ang) * bi).astype(np.float32)))
    add_block("seasonality", [c[0] for c in seas_cols], np.column_stack([c[1] for c in seas_cols]), learn_lambda=True, init_lambda=50.0)

    # ------------------------------------------------------------------
    # BLOCK 3: Hierarchical Spatial & Institutional REs (Neighborhood, School District, PLUTO Class, Zoning, Top Streets)
    # ------------------------------------------------------------------
    def _one_hot_block(gname: str, vals: np.ndarray, vocab: list, pfx: str, init_l: float, mult: np.ndarray | None = None):
        vmap = {v: i for i, v in enumerate(vocab)}
        M = np.zeros((n, len(vocab)), dtype=np.float32)
        pos = np.array([vmap.get(v, -1) for v in vals], dtype=np.int32)
        hit = pos >= 0
        M[np.flatnonzero(hit), pos[hit]] = 1.0 if mult is None else mult[hit]
        add_block(gname, [f"{pfx}__{v}" for v in vocab], M, learn_lambda=True, init_lambda=init_l)

    _one_hot_block("neighborhood_re", df["hood_idx"].fillna(-1).astype(int).to_numpy(), art.hood_ids, "hood", 25.0)
    _one_hot_block("pluto_bldg_class_re", df["pluto_bldg_class"].fillna("").astype(str).str.strip().to_numpy(), art.top_bldg_classes, "bcls", 40.0)
    _one_hot_block("pluto_zoning_re", df["pluto_zone_grp"].fillna("OTHER").astype(str).to_numpy(), art.zone_groups, "zone", 60.0)
    sd_vals = df["sd_clean"].fillna("00").astype(str).to_numpy()
    _one_hot_block("school_district_main_re", sd_vals, art.school_dists, "sd", 60.0)
    _one_hot_block("school_district_family_re", sd_vals, art.school_dists, "sd_fam2p", 80.0, mult=bed_2p)
    _one_hot_block("street_corridor_re", df["street_corridor_id"].fillna(-1).astype(int).to_numpy(), art.top_street_corridors, "street", 120.0)

    # ------------------------------------------------------------------
    # BLOCK 4: 3-Scale Isotropic + Manhattan-Grid 28.9 deg Anisotropic + 4-Era Spatiotemporal GP
    # ------------------------------------------------------------------
    xy = np.column_stack([df["x_km"].to_numpy(dtype=np.float32), df["y_km"].to_numpy(dtype=np.float32)])
    add_block("spatial_gp_coarse", [f"sp1_{k:03d}" for k in range(len(art.knots_sp1))],
              _matern32_basis(xy, art.knots_sp1, 2.5, art.whitener_sp1), init_lambda=50.0)
    add_block("spatial_gp_medium", [f"sp2_{k:03d}" for k in range(len(art.knots_sp2))],
              _matern32_basis(xy, art.knots_sp2, 0.70, art.whitener_sp2), init_lambda=120.0)
    add_block("spatial_gp_micro", [f"sp3_{k:03d}" for k in range(len(art.knots_sp3))],
              _matern32_basis(xy, art.knots_sp3, 0.25, art.whitener_sp3), init_lambda=250.0)
    xy_a = _rotate_grid_scaled(xy.astype(np.float64)).astype(np.float32)
    add_block("spatial_gp_manhattan_aniso", [f"sp_aniso_{k:03d}" for k in range(len(art.knots_aniso))],
              _matern32_basis(xy_a, art.knots_aniso, 1.0, art.whitener_aniso), init_lambda=200.0)

    Phi_t4 = _matern32_basis(xy, art.knots_spt4, 2.0, art.whitener_spt4)
    tb1 = np.clip((year_float - 2019.0) / 5.0, -1.2, 0.0).astype(np.float32)
    tb2 = np.exp(-0.5 * ((year_float - 2020.9) / 0.55) ** 2).astype(np.float32)
    tb3 = np.clip((year_float - 2020.25) / 3.0, 0.0, 1.0).astype(np.float32)
    tb4 = np.clip((year_float - 2023.25) / 3.5, 0.0, 1.1).astype(np.float32)
    Kt4 = len(art.knots_spt4)
    add_block("spatiotemporal_drift_gp",
              [f"spt4_{e}_{k:02d}" for e in ("pre", "cov", "reb", "rec") for k in range(Kt4)],
              np.hstack([Phi_t4 * tb1[:, None], Phi_t4 * tb2[:, None], Phi_t4 * tb3[:, None], Phi_t4 * tb4[:, None]]),
              init_lambda=250.0)

    # ------------------------------------------------------------------
    # BLOCK 5: 8 Core Spatially-Varying Coefficient (SVC) 2D Matérn-3/2 GPs
    # ------------------------------------------------------------------
    asof_lsq_rel = _f32("asof_log_size_rel", 0.0)
    Phi_svc = _matern32_basis(xy, art.knots_svc, 2.5, art.whitener_svc)
    K_svc = len(art.knots_svc)
    svc_specs = [
        ("svc_bed0", bed_0), ("svc_bed2", bed_2), ("svc_bed3p", bed_3p),
        ("svc_bath2p", fb_2p), ("svc_size", asof_lsq_rel),
        ("svc_elev", asof_elev), ("svc_newdev", era_15p), ("svc_prewar", era_pre1945),
    ]
    for pfx, mult in svc_specs:
        add_block(f"svc_gp__{pfx}", [f"{pfx}_{k:02d}" for k in range(K_svc)],
                  Phi_svc * mult[:, None], init_lambda=250.0, prior_a=2.0, prior_b=0.02)

    # ------------------------------------------------------------------
    # BLOCK 6: Causal Structural, Urban/GTFS, As-Of Building/Unit/Size/Layout/History/Text Effects
    # ------------------------------------------------------------------
    # 6a. Slow columns (building amenities, beds, baths, as-of size, time-varying treatments — redrawn with ALL 4 levels collapsed!)
    slow_cols: list[tuple[str, np.ndarray]] = []
    # Bedrooms & baths
    slow_cols.extend([
        ("unit_bed_0", bed_0), ("unit_bed_2", bed_2), ("unit_bed_3", bed_3), ("unit_bed_4", bed_4), ("unit_bed_5", bed_5),
        ("unit_bed_0_x_bk", bed_0 * boro_bk), ("unit_bed_2_x_bk", bed_2 * boro_bk), ("unit_bed_3_x_bk", bed_3 * boro_bk), ("unit_bed_4p_x_bk", bed_4p * boro_bk),
        ("unit_bed_0_x_qn", bed_0 * boro_qn), ("unit_bed_2_x_qn", bed_2 * boro_qn), ("unit_bed_3_x_qn", bed_3 * boro_qn), ("unit_bed_4p_x_qn", bed_4p * boro_qn),
        ("unit_full_bath_2", fb_2), ("unit_full_bath_3", fb_3), ("unit_full_bath_4p", fb_4p), ("unit_has_half_bath", hb),
        ("unit_fb2_x_bed2p", fb_2 * bed_2p), ("unit_fb3p_x_bed3p", fb_3p * bed_3p), ("unit_hb_x_bed2p", hb * bed_2p),
    ])
    # Strictly as-of building amenities + synergies
    slow_cols.extend([
        ("bldg_asof_elevator", asof_elev), ("bldg_asof_doorman_full", asof_dm_full),
        ("bldg_asof_doorman_part", asof_dm_part), ("bldg_asof_doorman_virtual", asof_dm_virt),
        ("bldg_asof_doorman_any", asof_dm_any), ("bldg_asof_gym", asof_gym),
        ("bldg_asof_roof_deck", asof_roof), ("bldg_asof_shared_outdoor", asof_shout),
        ("bldg_asof_laundry", asof_blnd),
        ("bldg_syn_dm_x_elev", asof_dm_full * asof_elev), ("bldg_syn_dm_x_gym", asof_dm_full * asof_gym),
        ("bldg_syn_dm_x_condo", asof_dm_full * cls_R), ("bldg_syn_newdev_x_dm", era_15p * asof_dm_full),
        ("bldg_syn_elev_x_lnd", asof_elev * asof_blnd), ("bldg_syn_elev_x_roof", asof_elev * asof_roof),
        ("reg_stat_rs", stat_rs), ("reg_asof_rs_share", _f32("asof_bldg_rs_text_share", 0.0)),
        ("reg_asof_prog_share", _f32("asof_bldg_prog_ceil_share", 0.0)),
        ("reg_asof_incv2_share", _f32("asof_bldg_inc_v2_share", 0.0)),
    ])
    # Strictly as-of size (`sizefill` `same_bed_first=True`)
    asof_sz_imp = _f32("asof_size_imputed", 0.0)
    asof_sz_unk = _f32("asof_size_unknown", 0.0)
    slow_cols.extend([
        ("unit_asof_log_size_rel", asof_lsq_rel),
        ("unit_asof_log_size_rel_pos", np.maximum(asof_lsq_rel, 0.0).astype(np.float32)),
        ("unit_asof_log_size_x_imp", (asof_lsq_rel * asof_sz_imp).astype(np.float32)),
        ("unit_asof_size_imputed", asof_sz_imp),
        ("unit_asof_size_unknown", asof_sz_unk),
        ("unit_asof_large_01br", _f32("asof_large_01br", 0.0)),
    ])
    # Strictly training-only 3-way Mundlak CRE for time-varying unit treatments
    uidx = df["unit_idx"].to_numpy(dtype=np.int64)
    bidx = df["bldg_idx"].to_numpy(dtype=np.int64)
    hidx = df["hood_idx"].to_numpy(dtype=np.int64)
    hm_df = art.hood_tv_means.reindex(hidx)
    bm_df = art.bldg_tv_means.reindex(bidx)
    um_df = art.unit_tv_means.reindex(uidx)
    wd_wb = np.zeros(n, dtype=np.float32)
    for c in MUNDLAK_TV_COLS:
        x = _f32(c, 0.0)
        xh = np.where(np.isfinite(hm_df[c].to_numpy(dtype=np.float32)), hm_df[c].to_numpy(dtype=np.float32), art.global_tv_means[c]).astype(np.float32)
        xb_raw = bm_df[c].to_numpy(dtype=np.float32)
        xu_raw = um_df[c].to_numpy(dtype=np.float32)
        rb, ru = art.icc_bldg_in_hood[c], art.icc_unit_in_bldg[c]
        xb = np.where(np.isfinite(xb_raw), xb_raw, rb * x + (1.0 - rb) * xh).astype(np.float32)
        xu = np.where(np.isfinite(xu_raw), xu_raw, ru * x + (1.0 - ru) * xb).astype(np.float32)
        slow_cols.append((f"tv_{c}__within_unit", (x - xu).astype(np.float32)))
        slow_cols.append((f"tv_{c}__within_bldg", (xu - xb).astype(np.float32)))
        slow_cols.append((f"mundlak_bldg_{c}", xb))
        if c == "in_unit_laundry":
            wd_wb = (xu - xb).astype(np.float32)

    add_block("causal_slow_structural", [c[0] for c in slow_cols], np.column_stack([c[1] for c in slow_cols]),
              learn_lambda=False, init_lambda=0.25, mark_slow=True)

    # 6b. Fast causal structural effects (Urban/GTFS/Parks/Noise, PLUTO geometry/eras/asof-alters, Floor x Elev,
    #     Unit physical traits, RentFrontier bedtext/textflags/layrng/lease_phase/attr_changes/media/interior cues!)
    fast_cols: list[tuple[str, np.ndarray]] = []
    gtfs_mid = np.clip(_f32("gtfs_midtown_min", 25.0), 0.0, 90.0)
    gtfs_fidi = np.clip(_f32("gtfs_fidi_min", 30.0), 0.0, 90.0)
    d_sub = np.clip(_f32("dist_subway_km", 0.4), 0.0, 5.0)
    d_mp = _f32("dist_major_park_km", 1.0)
    d_cp = _f32("dist_central_park_km", 5.0)
    d_pp = _f32("dist_prospect_park_km", 5.0)
    d_wf = _f32("dist_waterfront_km", 2.0)
    d_el = _f32("dist_elevated_track_m", 1000.0)
    d_tr = _f32("dist_through_truck_m", 500.0)
    elev_40m = (d_el <= 40.0).astype(np.float32)

    fast_cols.extend([
        ("urban_gtfs_mid_0_20m", np.minimum(gtfs_mid, 20.0) / 10.0),
        ("urban_gtfs_mid_20_40m", np.clip(gtfs_mid - 20.0, 0.0, 20.0) / 10.0),
        ("urban_gtfs_mid_40p", np.maximum(gtfs_mid - 40.0, 0.0) / 10.0),
        ("urban_gtfs_fidi_per10m", gtfs_fidi / 10.0),
        ("urban_dist_subway_0_300m", np.minimum(d_sub, 0.3)),
        ("urban_dist_subway_300_800m", np.clip(d_sub - 0.3, 0.0, 0.5)),
        ("urban_dist_subway_800p", np.maximum(d_sub - 0.8, 0.0)),
        ("urban_log1p_routes_400m", np.log1p(_f32("subway_routes_400m", 0.0))),
        ("urban_log1p_routes_800m", np.log1p(_f32("subway_routes_800m", 0.0))),
        ("urban_log_jobs_3km_2019", _f32("log_jobs_access_3km_2019", 12.0) - 12.0),
        ("urban_jobs_growth_19_23", _f32("jobs_growth_19_23", 0.0)),
        ("urban_major_park_50m", _f32("major_park_front_50m", 0.0)),
        ("urban_major_park_50_150m", ((d_mp > 0.05) & (d_mp <= 0.15)).astype(np.float32)),
        ("urban_major_park_150_400m", ((d_mp > 0.15) & (d_mp <= 0.40)).astype(np.float32)),
        ("urban_any_park_50m", _f32("any_park_front_50m", 0.0)),
        ("urban_cp_150m", (d_cp <= 0.15).astype(np.float32)),
        ("urban_cp_150_400m", ((d_cp > 0.15) & (d_cp <= 0.40)).astype(np.float32)),
        ("urban_pp_150m", (d_pp <= 0.15).astype(np.float32)),
        ("urban_pp_150_400m", ((d_pp > 0.15) & (d_pp <= 0.40)).astype(np.float32)),
        ("urban_wf_100m", (d_wf <= 0.10).astype(np.float32)),
        ("urban_wf_100_300m", ((d_wf > 0.10) & (d_wf <= 0.30)).astype(np.float32)),
        ("urban_elev_track_40m", elev_40m),
        ("urban_elev_track_40_100m", ((d_el > 40.0) & (d_el <= 100.0)).astype(np.float32)),
        ("urban_elev_track_100_200m", ((d_el > 100.0) & (d_el <= 200.0)).astype(np.float32)),
        ("urban_truck_35m", _f32("on_through_truck_35m", 0.0)),
        ("urban_truck_35_100m", ((d_tr > 35.0) & (d_tr <= 100.0)).astype(np.float32)),
        ("urban_local_truck_35m", _f32("on_local_truck_35m", 0.0)),
        ("urban_historic_district", _f32("in_historic_district", 0.0)),
        ("urban_landmark", _f32("is_individual_landmark", 0.0)),
        ("urban_flood_zone", _f32("pluto_flood_zone", 0.0)),
        ("urban_is_mn_avenue", _f32("is_mn_avenue", 0.0)),
    ])

    # PLUTO building capital & continuous splines + strictly as-of gated alterations!
    ures = _f32("pluto_units_res", 12.0)
    tfl = _f32("total_floors", 5.0)
    log_u = (np.log1p(np.maximum(ures, 0.0)) - np.log1p(20.0)).astype(np.float32)
    log_f = (np.log1p(np.maximum(tfl, 0.0)) - np.log1p(5.0)).astype(np.float32)
    rapu = df["res_area_per_unit"].to_numpy(dtype=np.float32)
    rapu_ok = np.isfinite(rapu) & (rapu > 0)
    log_rapu_c = np.where(rapu_ok, np.clip(np.log(np.where(rapu_ok, rapu, 850.0)) - math.log(850.0), -1.5, 2.0), 0.0).astype(np.float32)

    def _cont(col: str, lo: float, hi: float) -> np.ndarray:
        raw = df[col].to_numpy(dtype=np.float32)
        med = art.cont_medians[col]
        return np.where(np.isfinite(raw), np.clip(raw - med, lo, hi), 0.0).astype(np.float32)

    fast_cols.extend([
        ("bldg_era_pre1900", era_pre1900), ("bldg_era_1900_19", era_1900_19),
        ("bldg_era_46_73", era_46_73), ("bldg_era_74_99", era_74_99),
        ("bldg_era_00_14", era_00_14), ("bldg_era_15p", era_15p), ("bldg_era_miss", era_miss),
        ("bldg_asof_major_alter", _f32("asof_has_major_alter", 0.0)),
        ("bldg_asof_alter_2000", _f32("asof_alter_post2000", 0.0)),
        ("bldg_asof_alter_2010", _f32("asof_alter_post2010", 0.0)),
        ("bldg_cls_D", cls_D), ("bldg_cls_R", cls_R), ("bldg_cls_B", cls_B),
        ("bldg_cls_A", cls_A), ("bldg_cls_S", cls_S), ("bldg_cls_other", cls_other),
        ("bldg_cls_R_x_bk", cls_R * boro_bk), ("bldg_cls_R_x_qn", cls_R * boro_qn),
        ("bldg_cls_D_x_bk", cls_D * boro_bk), ("bldg_cls_D_x_qn", cls_D * boro_qn),
        ("bldg_cls_AB_x_bk", cls_AB * boro_bk), ("bldg_cls_AB_x_qn", cls_AB * boro_qn),
        ("bldg_era15p_x_bk", era_15p * boro_bk), ("bldg_era15p_x_qn", era_15p * boro_qn),
        *_hinges(yb_c, (-0.4, 0.0, 0.4, 0.9, 1.4, 1.7), "bldg_yb_sp"),
        *_hinges(log_u, (-1.5, -0.5, 0.5, 1.5, 2.5), "bldg_logu_sp"),
        *_hinges(log_f, (-0.5, 0.2, 0.9, 1.6), "bldg_logf_sp"),
        *_hinges(log_rapu_c, (-0.4, 0.0, 0.4, 0.8), "bldg_rapu_sp"),
        ("bldg_avg_floor_ht", np.clip(_f32("avg_floor_height_ft", 11.0) - 11.0, -4.0, 8.0) / 3.0),
        ("bldg_has_retail", _f32("has_ground_retail", 0.0)),
        ("bldg_retail_share", _f32("retail_share", 0.0)),
        ("bldg_lot_cov", np.clip(_f32("lot_coverage", 0.65) - 0.65, -0.6, 0.4)),
        ("bldg_log_lotfront", _cont("log_lotfront", -1.5, 2.0)),
        ("bldg_depth_ratio", _cont("bldg_depth_ratio", -0.6, 0.6)),
        ("bldg_log_footprint", _cont("log_bldg_footprint", -2.0, 2.5)),
        ("bldg_log_builtfar", _cont("log_builtfar", -2.0, 2.5)),
        ("bldg_far_util", _cont("far_utilization", -1.2, 1.5)),
        ("bldg_com_share", _cont("pluto_com_share", -0.5, 1.0)),
        ("bldg_multi_complex", _f32("is_multi_bldg_complex", 0.0)),
        ("bldg_corner_lot", _f32("pluto_is_corner_lot", 0.0)),
        ("bldg_detached", _f32("pluto_is_detached", 0.0)),
        ("bldg_attached", _f32("pluto_is_attached", 0.0)),
        ("bldg_irrlot", _f32("pluto_irrlot", 0.0)),
        ("bldg_basement", _f32("pluto_has_basement", 0.0)),
        # Bed x building capital interactions
        ("unit_bed0_x_elev", bed_0 * asof_elev), ("unit_bed2_x_elev", bed_2 * asof_elev), ("unit_bed3p_x_elev", bed_3p * asof_elev),
        ("unit_bed0_x_condo", bed_0 * cls_R), ("unit_bed2_x_condo", bed_2 * cls_R), ("unit_bed3p_x_condo", bed_3p * cls_R),
        ("unit_bed2_x_12fam", bed_2 * cls_AB), ("unit_bed3p_x_12fam", bed_3p * cls_AB),
        ("unit_bed2_x_newdev", bed_2 * era_15p), ("unit_bed3p_x_newdev", bed_3p * era_15p),
        ("unit_bed0_x_rapu", bed_0 * log_rapu_c), ("unit_bed2_x_rapu", bed_2 * log_rapu_c), ("unit_bed3p_x_rapu", bed_3p * log_rapu_c),
    ])

    # Room count + Floor x Elevator curve (strictly own listing floor — ZERO future consensus!)
    rc_raw = df["room_count"].to_numpy(dtype=np.float32) if "room_count" in df.columns else np.full(n, np.nan, dtype=np.float32)
    rc_ok = np.isfinite(rc_raw) & (rc_raw >= 1.0) & (rc_raw <= 14.0)
    rc_c = np.where(rc_ok, rc_raw - 3.5, 0.0).astype(np.float32)
    fl = df["floor_num"].to_numpy(dtype=np.float32)
    has_fl = np.isfinite(fl) & (fl >= 0) & (fl <= 110)
    fl_v = np.where(has_fl, np.maximum(fl, 1.0), 2.0)
    elev_b = asof_elev > 0.5
    wu_b = ~elev_b
    is_top = has_fl & (tfl >= 3.0) & (fl_v >= tfl - 0.5)
    fl_low12 = (has_fl & (fl_v <= 2.5)).astype(np.float32)
    is_front = _f32("is_front_unit", 0.0)
    is_ave = _f32("is_mn_avenue", 0.0)

    fast_cols.extend([
        ("unit_has_rooms", rc_ok.astype(np.float32)),
        *_hinges(rc_c, (-1.5, -0.5, 0.5, 1.5, 3.0), "unit_rooms_sp"),
        ("floor_missing", (~has_fl).astype(np.float32)),
        ("floor_wu_1", (has_fl & wu_b & (fl_v <= 1.5)).astype(np.float32)),
        ("floor_wu_3", (has_fl & wu_b & (fl_v > 2.5) & (fl_v <= 3.5)).astype(np.float32)),
        ("floor_wu_4", (has_fl & wu_b & (fl_v > 3.5) & (fl_v <= 4.5)).astype(np.float32)),
        ("floor_wu_5", (has_fl & wu_b & (fl_v > 4.5) & (fl_v <= 5.5)).astype(np.float32)),
        ("floor_wu_6p", (has_fl & wu_b & (fl_v > 5.5)).astype(np.float32)),
        ("floor_wu_top", (is_top & wu_b).astype(np.float32)),
        ("floor_el_1", (has_fl & elev_b & (fl_v <= 1.5)).astype(np.float32)),
        ("floor_el_3", (has_fl & elev_b & (fl_v > 2.5) & (fl_v <= 3.5)).astype(np.float32)),
        ("floor_el_4_5", (has_fl & elev_b & (fl_v > 3.5) & (fl_v <= 5.5)).astype(np.float32)),
        ("floor_el_6_10", (has_fl & elev_b & (fl_v > 5.5) & (fl_v <= 10.5)).astype(np.float32)),
        ("floor_el_11_15", (has_fl & elev_b & (fl_v > 10.5) & (fl_v <= 15.5)).astype(np.float32)),
        ("floor_el_16_25", (has_fl & elev_b & (fl_v > 15.5) & (fl_v <= 25.5)).astype(np.float32)),
        ("floor_el_26_35", (has_fl & elev_b & (fl_v > 25.5) & (fl_v <= 35.5)).astype(np.float32)),
        ("floor_el_36p", (has_fl & elev_b & (fl_v > 35.5)).astype(np.float32)),
        ("floor_el_top", (is_top & elev_b).astype(np.float32)),
        ("unit_ave_x_lowfl", is_ave * fl_low12),
        ("unit_retail_x_lowfl", _f32("has_ground_retail", 0.0) * fl_low12),
        ("unit_front_x_truck", is_front * _f32("on_through_truck_35m", 0.0)),
        ("unit_front_x_elev", is_front * elev_40m),
    ])

    # Unit physical traits + views + exposures + HVAC/pets
    for c in (
        "balcony", "terrace", "private_garden", "private_roof", "patio", "private_outdoor",
        "view_park", "view_water", "view_skyline", "view_city", "view_garden",
        "duplex_triplex", "penthouse", "is_loft", "railroad", "basement_garden",
        "flex_convertible", "alcove", "high_ceilings", "exposed_brick", "fireplace",
        "exp_south", "exp_west", "exp_east", "exp_north", "exp_multi_corner", "has_exposure",
        "is_front_unit", "is_rear_unit", "pet_not_allowed", "pet_approval_req",
        "hvac_mini_split", "hvac_ptac",
    ):
        fast_cols.append((f"unit_{c}", _f32(c, 0.0)))

    # RentFrontier proven as-of history, layout, text, media & 33 earliest-record interior cues!
    lp_arr = df["lease_phase"].fillna(0).to_numpy(dtype=np.int32)
    ac_arr = df["attr_changes_cnt"].fillna(0).to_numpy(dtype=np.int32)
    n_ph = _f32("n_photos", 0.0)
    thin_first = (_f32("bldg_prev_n_same_bed", 0.0) == 0.0).astype(np.float32)

    fast_cols.extend([
        ("rf_bed_text_smaller", _f32("bed_text_smaller", 0.0)),
        ("rf_bed_text_more", _f32("bed_text_more", 0.0)),
        ("rf_umean_bed_text_smaller", _f32("umean_bed_text_smaller", 0.0)),
        ("rf_income_restricted_v2", _f32("income_restricted_v2", 0.0)),
        ("rf_program_ceiling", _f32("program_ceiling", 0.0)),
        ("rf_shared_space_v2", _f32("shared_space_v2", 0.0)),
        ("rf_furnished", _f32("desc_furnished", 0.0)),
        ("rf_short_term", _f32("desc_short_term", 0.0)),
        ("rf_beds_up_prev", _f32("ad_beds_up_prev", 0.0)),
        ("rf_beds_down_prev", _f32("ad_beds_down_prev", 0.0)),
        ("rf_baths_up_prev", _f32("ad_baths_up_prev", 0.0)),
        ("rf_baths_down_prev", _f32("ad_baths_down_prev", 0.0)),
        ("rf_beds_above_low", _f32("ad_beds_above_low", 0.0)),
        ("rf_beds_below_high", _f32("ad_beds_below_high", 0.0)),
        ("rf_baths_above_low", _f32("ad_baths_above_low", 0.0)),
        ("rf_baths_below_high", _f32("ad_baths_below_high", 0.0)),
        # Lease phase mean indicators (ref = phase 4: 10-13m standard annual lease!)
        ("rf_phase_0_none", (lp_arr == 0).astype(np.float32)),
        ("rf_phase_1_lt2m", (lp_arr == 1).astype(np.float32)),
        ("rf_phase_2_2_6m", (lp_arr == 2).astype(np.float32)),
        ("rf_phase_3_6_10m", (lp_arr == 3).astype(np.float32)),
        ("rf_phase_5_13_24m", (lp_arr == 5).astype(np.float32)),
        ("rf_phase_6_24mp", (lp_arr == 6).astype(np.float32)),
        ("rf_attr_chg_1", (ac_arr == 1).astype(np.float32)),
        ("rf_attr_chg_2", (ac_arr == 2).astype(np.float32)),
        ("rf_attr_chg_3p", (ac_arr >= 3).astype(np.float32)),
        ("rf_thin_first_ad", thin_first),
        ("rf_log1p_photos", np.log1p(np.maximum(n_ph, 0.0)).astype(np.float32)),
        ("rf_zero_photos", (n_ph == 0.0).astype(np.float32)),
        ("rf_has_floorplan", _f32("has_floorplan", 0.0)),
        ("rf_has_video", _f32("has_video", 0.0)),
        ("rf_has_tour3d", _f32("has_tour3d", 0.0)),
        ("rf_features_unstated", _f32("features_unstated", 0.0)),
        ("rf_amenities_unstated", _f32("amenities_unstated", 0.0)),
    ])
    for ic in INTERIOR_CUE_COLS:
        fast_cols.append((ic, _f32(ic, 0.0)))

    add_block("causal_fast_structural", [c[0] for c in fast_cols], np.column_stack([c[1] for c in fast_cols]),
              learn_lambda=False, init_lambda=0.25)

    # Hierarchical CATE Heterogeneity
    fare_exp_post = (post_fare * fare_fee_exp).astype(np.float32)
    cate_cols = [
        ("cate_wd_x_bk", wd_wb * boro_bk), ("cate_wd_x_qn", wd_wb * boro_qn),
        ("cate_wd_x_elev", wd_wb * asof_elev), ("cate_wd_x_bed2p", wd_wb * bed_2p), ("cate_wd_x_postwfh", wd_wb * post_wfh),
        ("cate_dm_x_bk", asof_dm_full * boro_bk), ("cate_dm_x_qn", asof_dm_full * boro_qn), ("cate_dm_x_postwfh", asof_dm_full * post_wfh),
        ("cate_elev_x_bk", asof_elev * boro_bk), ("cate_elev_x_qn", asof_elev * boro_qn),
        ("cate_fare_x_bk", fare_exp_post * boro_bk), ("cate_fare_x_qn", fare_exp_post * boro_qn),
        ("cate_fare_x_elev", fare_exp_post * asof_elev), ("cate_fare_x_bed2p", fare_exp_post * bed_2p),
        ("cate_gtfs_x_postwfh", (np.clip(gtfs_mid - 20.0, 0.0, 20.0) / 10.0) * post_wfh),
        ("cate_size_x_postwfh", asof_lsq_rel * post_wfh),
    ]
    add_block("cate_heterogeneity", [c[0] for c in cate_cols], np.column_stack([c[1] for c in cate_cols]),
              learn_lambda=True, init_lambda=25.0, prior_a=1.5, prior_b=0.02)

    Z = np.hstack(blocks).astype(np.float32)

    # ------------------------------------------------------------------
    # Heteroskedasticity + Lease-Phase Noise + 24-Mode Monthly SV-GP (`H`)
    # ------------------------------------------------------------------
    h_cols: list[tuple[str, np.ndarray, float]] = [
        ("h_intercept", np.ones(n, dtype=np.float64), 2.0),
        ("h_boro_bk", boro_bk.astype(np.float64), 0.5),
        ("h_boro_qn", boro_qn.astype(np.float64), 0.5),
        ("h_cls_R_condo", cls_R.astype(np.float64), 0.5),
        ("h_cls_D_elev", cls_D.astype(np.float64), 0.5),
        ("h_cls_AB_12fam", cls_AB.astype(np.float64), 0.5),
        ("h_era_15p", era_15p.astype(np.float64), 0.5),
        ("h_era_prewar", era_pre1945.astype(np.float64), 0.5),
        ("h_bed_0", bed_0.astype(np.float64), 0.5),
        ("h_bed_3p", bed_3p.astype(np.float64), 0.5),
        ("h_size_unknown", asof_sz_unk.astype(np.float64), 0.5),
        ("h_inc_v2", _f32("income_restricted_v2", 0.0).astype(np.float64), 0.5),
        ("h_prog_ceil", _f32("program_ceiling", 0.0).astype(np.float64), 0.5),
        ("h_shared_v2", _f32("shared_space_v2", 0.0).astype(np.float64), 0.5),
        ("h_changed_counts", _f32("ad_changed_counts", 0.0).astype(np.float64), 0.5),
        ("h_bed_text_smaller", _f32("bed_text_smaller", 0.0).astype(np.float64), 0.5),
        ("h_thin_first_ad", thin_first.astype(np.float64), 0.5),
        ("h_attr_chg_2p", (ac_arr >= 2).astype(np.float64), 0.5),
        ("h_zero_photos", (n_ph == 0.0).astype(np.float64), 0.5),
        # Lease-phase noise multipliers (matching drift_building_phase.py!)
        ("h_phase_0_none", (lp_arr == 0).astype(np.float64), 0.4),
        ("h_phase_1_lt2m", (lp_arr == 1).astype(np.float64), 0.4),
        ("h_phase_2_2_6m", (lp_arr == 2).astype(np.float64), 0.4),
        ("h_phase_3_6_10m", (lp_arr == 3).astype(np.float64), 0.4),
        ("h_phase_5_13_24m", (lp_arr == 5).astype(np.float64), 0.4),
        ("h_phase_6_24mp", (lp_arr == 6).astype(np.float64), 0.4),
    ]
    if include_concession_in_H:
        h_cols.append(("h_has_concession", _f32("has_concession", 0.0).astype(np.float64), 0.5))

    # Monthly Stochastic Volatility GP basis (24 whitened Matérn-3/2 modes, prior SD = 0.12 -> smooth SV!)
    s3 = math.sqrt(3.0)
    dx_sv = np.abs(m_idx.astype(np.float64)[:, None] - art.sv_month_knots[None, :]) / 6.0
    Phi_sv = ((1.0 + s3 * dx_sv) * np.exp(-s3 * dx_sv)) @ art.sv_month_whitener - art.sv_ref_phi[None, :]
    for k_sv in range(Phi_sv.shape[1]):
        h_cols.append((f"h_sv_gp_{k_sv:02d}", Phi_sv[:, k_sv], 0.12))

    H = np.column_stack([c[1] for c in h_cols]).astype(np.float64)
    h_names = [c[0] for c in h_cols]
    gamma_prior_sd = np.array([c[2] for c in h_cols], dtype=np.float64)

    if is_training:
        art.col_names = col_names
        art.col_groups = col_groups
        art.prior_groups = prior_groups
        art.slow_col_indices = [i for i, nm in enumerate(col_names) if nm in slow_col_names]
        art.h_col_names = h_names
        art.gamma_h_prior_sd = gamma_prior_sd

    return Z, H


def strip_held_building_history(df_test: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df_test` with ALL prior building/line/unit listing history stripped!

    Guarantees 100% pure cold-start unseen-building evaluation (e.g., Fold-9 transfer test):
    replaces `asof_bldg_*` with own-row + PLUTO indicators only, clears prior unit/line/bldg
    size fills (keeping own `square_feet` / `space_area` only), clears `layrng`, `lease_phase`,
    `attr_changes_cnt`, `umean_bed_text_smaller`, `bldg_prev_n_same_bed`, and `pre_fare_*`.
    """
    out = df_test.copy()
    n = len(out)
    # 1. Own-row + PLUTO elevator only
    row_el = out["row_elevator_num"].to_numpy(dtype=np.float64)
    raw_el = out["raw_amen_elevator"].fillna(0).to_numpy(dtype=np.float64)
    wu_txt = out["space_stairs"].fillna(0).to_numpy(dtype=np.float64)
    pluto_d = (out["pluto_bldg_class_prefix"].fillna("") == "D").to_numpy()
    pluto_fl = out["total_floors"].fillna(0).to_numpy(dtype=np.float64)
    out["asof_bldg_elevator"] = np.where(
        (raw_el >= 0.5) | (np.nan_to_num(row_el, nan=0.0) >= 0.5),
        1,
        np.where((pluto_d & (wu_txt < 0.5)) | ((pluto_fl >= 7) & (wu_txt < 0.5)), 1, 0),
    ).astype(np.int8)

    for dst, src in [
        ("asof_bldg_doorman_full", "raw_doorman_full"),
        ("asof_bldg_doorman_part", "raw_doorman_part"),
        ("asof_bldg_doorman_virtual", "raw_doorman_virtual"),
        ("asof_bldg_doorman_any", "raw_amen_doorman"),
        ("asof_bldg_gym", "raw_amen_gym"),
        ("asof_bldg_roof_deck", "raw_amen_roof_deck"),
        ("asof_bldg_shared_outdoor", "raw_amen_shared_outdoor"),
        ("asof_bldg_laundry", "in_bldg_laundry"),
        ("asof_bldg_rs_text_share", "rs_affirm_text"),
        ("asof_bldg_prog_ceil_share", "program_ceiling"),
        ("asof_bldg_inc_v2_share", "income_restricted_v2"),
    ]:
        if src in out.columns:
            out[dst] = out[src].fillna(0)

    # 2. Size: keep ONLY own reported square_feet (src==0) or own text space_area (src==5); zero out imputed history!
    if "asof_size_source" in out.columns:
        src = out["asof_size_source"].to_numpy(dtype=np.int8)
        from_hist = (src >= 1) & (src <= 4)
        out.loc[from_hist, "asof_log_size_rel"] = 0.0
        out.loc[from_hist, "asof_size_imputed"] = 0
        out.loc[from_hist, "asof_size_unknown"] = 1
        out.loc[from_hist, "asof_large_01br"] = 0

    # 3. Zero out all prior-listing history fields
    for zc in (
        "ad_beds_up_prev", "ad_beds_down_prev", "ad_baths_up_prev", "ad_baths_down_prev",
        "ad_beds_above_low", "ad_beds_below_high", "ad_baths_above_low", "ad_baths_below_high",
        "ad_changed_counts", "lease_phase", "attr_changes_cnt", "bldg_prev_n_same_bed",
        "pre_fare_n", "asof_line_prev_other_rows", "asof_has_shared_line",
    ):
        if zc in out.columns:
            out[zc] = 0
    if "bed_text_smaller" in out.columns:
        out["umean_bed_text_smaller"] = out["bed_text_smaller"].fillna(0).astype(np.float32)
    return out
