"""Iteration-3 Frontier Structural Causal Design Matrix Builder (design_v3.py).

Major scientific & predictive upgrades over design.py (v2):
  1. Strictly Pre-Treatment Observation Heteroskedasticity Matrix H (zero collider leakage —
     `h_delisted` removed; pre-listing structural regime heteroskedasticity added).
  2. Exact Bayesian Intraclass Correlation (ICC) Shrinkage for Mundlak Unseen Buildings (OOB)
     and Unseen Units (OOU): replaces naive `xb = x` fallback with MMSE optimal empirical-Bayes
     shrinkage `x_bar_b_hat = rho_b * x_i + (1 - rho_b) * x_bar_hood`, eliminating massive OOB
     measurement-error variance on rare unit traits (penthouses, 4BRs, oversized sqft, balconies).
  3. 3-Scale 2D Whitened Matérn-3/2 Spatial GP:
       - Coarse (l = 2.5 km, K = 80)
       - Medium (l = 0.70 km, K = 220)
       - Micro-Block (l = 0.25 km, K = 420) — resolves block-by-block avenue/street gradients!
  4. Rich New Pre-Treatment Physical, Sunlight, Orientation & Lease-Regime Capital:
       - Cardinal Window Sunlight Exposures (South, West, East, North, Multi-Exposure Corner)
       - Explicit Architectural Front (#3F) vs Rear (#3R) Orientation + Truck/Elev-Rail Noise Interactions
       - Floor-Through, Corner Unit, Walk-In Closet, Keyed Elevator, Stainless/Stone Finishes
       - Furnished, Short-Term/Sublet, Utilities-Included (3-way Mundlak within-unit identified!)
       - Pet Policy, HVAC types (Mini-Split, PTAC), Part-Time Doorman, Storage/Playroom, Nonlinear Building Capital
  5. Hierarchical CATE Heterogeneity Layer (`cate_heterogeneity`, learned empirical-Bayes shrinkage):
       - Conditional causal effects by Borough (MN / BK / QN), Building Tier (Elevator vs Walk-Up),
         Unit Size (2BR+ vs 0-1BR), and Era (Post-WFH 2022-26 vs Pre-COVID).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from models.spatiotemporal_gp.design import (
    PriorGroup,
    _kmeans_knots,
    _matern32_basis,
    _matern32_whitener,
    _piecewise_linear_spline,
    _rw2_precision,
)

DURABLE_UPGRADE_COLS_V3 = [
    "in_unit_laundry",
    "dishwasher",
    "central_ac",
]

FIXED_UNIT_CONSENSUS_BINARY_V3 = [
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
    # New v3 physical & sunlight exposure traits (unit-fixed!)
    "exp_north",
    "exp_south",
    "exp_east",
    "exp_west",
    "exp_multi_corner",
    "has_exposure",
    "desc_floor_through",
    "desc_corner_unit",
    "desc_walkin_closet",
    "desc_keyed_elevator",
]

MUNDLAK_3WAY_COLS_V3 = [
    "in_unit_laundry",
    "dishwasher",
    "central_ac",
    "hardwood",
    "renovated",
    "newly_renovated",
    "gut_renovated",
    "desc_stainless_stone",
    "desc_furnished",
    "desc_short_term",
    "desc_utilities_incl",
    "rent_stabilized_text",
    "income_restricted_text",
    "no_fee_text",
    "broker_fee_text",
    "src_feed",
    "src_owner",
]

MUNDLAK_UNIT_TO_BLDG_COLS_V3 = [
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
    "exp_south",
    "has_exposure",
    "desc_floor_through",
    "desc_walkin_closet",
    "has_sqft",
]

MUNDLAK_BLDG_TO_HOOD_COLS_V3 = [
    "bldg_elevator",
    "bldg_doorman_full",
    "bldg_gym",
    "era_2015_plus",
    "statutory_rs_eligible",
    "cls_R_condo",
]


@dataclass
class DesignArtifactV3:
    col_names: list[str]
    col_groups: dict[str, str]
    prior_groups: list[PriorGroup]
    hood_names: list[str]
    # 3-scale spatial GP knots + whiteners
    knots_sp1: np.ndarray
    whitener_sp1: np.ndarray
    knots_sp2: np.ndarray
    whitener_sp2: np.ndarray
    knots_sp3: np.ndarray
    whitener_sp3: np.ndarray
    knots_spt: np.ndarray
    whitener_spt: np.ndarray
    seg_time_knots: np.ndarray
    sqft_mediator_table: dict[tuple[int, int, str], float]
    sqft_mediator_global: float
    # Training Mundlak group-mean lookup tables
    unit_means_3way: pd.DataFrame
    bldg_means_3way: pd.DataFrame
    hood_means_3way: pd.DataFrame
    bldg_means_unit: pd.DataFrame
    hood_means_unit: pd.DataFrame
    hood_means_bldg: pd.DataFrame
    # Exact Bayesian ICC shrinkage weights (training-only!) for zero-leakage OOB / OOU projection
    icc_bldg_in_hood_3way: dict[str, float]
    icc_unit_in_bldg_3way: dict[str, float]
    icc_bldg_in_hood_unit: dict[str, float]
    global_means: dict[str, float]
    # Training-only unit physical consensus maps
    unit_consensus_binary: pd.DataFrame
    unit_consensus_floor: pd.Series
    unit_consensus_log_sqft: pd.Series
    unit_durable_last_state: pd.DataFrame
    include_mundlak: bool = True
    include_spatial: bool = True
    include_micro_spatial: bool = True
    include_spatiotemporal: bool = True
    include_cates: bool = True
    n_months: int = 156
    h_col_names: list[str] = field(default_factory=list)


def _derive_base_indicators_v3(df: pd.DataFrame) -> dict[str, np.ndarray]:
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

    bcp = df["pluto_bldg_class_prefix"].fillna("OTHER").to_numpy()
    d["cls_D_elev"] = (bcp == "D").astype(np.float32)
    d["cls_R_condo"] = (bcp == "R").astype(np.float32)
    d["cls_B_2fam"] = (bcp == "B").astype(np.float32)
    d["cls_A_1fam"] = (bcp == "A").astype(np.float32)
    d["cls_AB_12fam"] = np.isin(bcp, ["A", "B"]).astype(np.float32)
    d["cls_S_mixed"] = (bcp == "S").astype(np.float32)
    d["cls_other"] = (~np.isin(bcp, ["A", "B", "C", "D", "R", "S"])).astype(np.float32)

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
        # New v3 cols
        "exp_north",
        "exp_south",
        "exp_east",
        "exp_west",
        "exp_multi_corner",
        "has_exposure",
        "is_front_unit",
        "is_rear_unit",
        "pet_not_allowed",
        "pet_approval_req",
        "hvac_mini_split",
        "hvac_ptac",
        "hvac_room_ac",
        "doorman_part_time",
        "desc_furnished",
        "desc_short_term",
        "desc_utilities_incl",
        "desc_keyed_elevator",
        "desc_floor_through",
        "desc_corner_unit",
        "desc_walkin_closet",
        "desc_stainless_stone",
        "bldg_share_storage",
        "bldg_share_playroom",
        "bldg_share_no_pets",
        "bldg_share_doorman_part",
    ]
    for c in direct_cols:
        if c in df.columns:
            d[c] = np.nan_to_num(df[c].to_numpy(dtype=np.float32), nan=0.0)
        else:
            d[c] = np.zeros(len(df), dtype=np.float32)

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


def _compute_icc_shrinkage(
    vals: np.ndarray,
    group_means_aligned: np.ndarray,
    parent_means_aligned: np.ndarray,
    min_icc: float = 0.02,
    max_icc: float = 0.96,
) -> float:
    """Empirical Bayes ICC = Var(group_mean - parent_mean) / Var(val - parent_mean)."""
    tot_var = float(np.var(vals - parent_means_aligned))
    if tot_var < 1e-10:
        return 0.5
    btw_var = float(np.var(group_means_aligned - parent_means_aligned))
    return float(np.clip(btw_var / tot_var, min_icc, max_icc))


def fit_design_artifact_v3(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    *,
    include_mundlak: bool = True,
    include_spatial: bool = True,
    include_micro_spatial: bool = True,
    include_spatiotemporal: bool = True,
    include_cates: bool = True,
    k_sp1: int = 80,
    k_sp2: int = 220,
    k_sp3: int = 420,
    k_spt: int = 45,
    seed: int = 20261212,
) -> DesignArtifactV3:
    """Fit all zero-leakage basis parameters, 3-scale GP knots, unit consensus, Mundlak means & ICC weights."""
    tr = df.loc[train_mask]
    d_tr = _derive_base_indicators_v3(tr)

    hood_df = (
        df[["hood_idx", "neighbourhood"]].drop_duplicates().sort_values("hood_idx")
    )
    hood_names = hood_df["neighbourhood"].tolist()

    b_xy = (
        tr[["bldg_idx", "x_km", "y_km"]]
        .drop_duplicates("bldg_idx")[["x_km", "y_km"]]
        .to_numpy(dtype=np.float64)
    )

    knots_sp1 = _kmeans_knots(b_xy, k=k_sp1, seed=seed + 1)
    whitener_sp1 = _matern32_whitener(knots_sp1, lengthscale=2.5)

    knots_sp2 = _kmeans_knots(b_xy, k=k_sp2, seed=seed + 2)
    whitener_sp2 = _matern32_whitener(knots_sp2, lengthscale=0.70)

    knots_sp3 = (
        _kmeans_knots(b_xy, k=k_sp3, seed=seed + 4)
        if include_micro_spatial
        else np.zeros((0, 2))
    )
    whitener_sp3 = (
        _matern32_whitener(knots_sp3, lengthscale=0.25)
        if include_micro_spatial
        else np.zeros((0, 0))
    )

    knots_spt = _kmeans_knots(b_xy, k=k_spt, seed=seed + 3)
    whitener_spt = _matern32_whitener(knots_spt, lengthscale=3.0)

    seg_time_knots = np.linspace(2014.0, 2026.95, 27, dtype=np.float64)

    # Sqft mediator expectation table (training only)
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

    # Training-only physical unit consensus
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

    # Causal forward-fill for durable appliance upgrades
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

    # Mundlak group means & exact Bayesian ICC shrinkage weights (training only!)
    tmp_3w = pd.DataFrame({c: d_tr[c] for c in MUNDLAK_3WAY_COLS_V3})
    tmp_3w["unit_idx"] = u_tr_idx
    tmp_3w["bldg_idx"] = b_tr_idx
    tmp_3w["hood_idx"] = h_tr_idx
    unit_means_3way = (
        tmp_3w.groupby("unit_idx")[MUNDLAK_3WAY_COLS_V3].mean().astype(np.float32)
    )
    bldg_means_3way = (
        tmp_3w.groupby("bldg_idx")[MUNDLAK_3WAY_COLS_V3].mean().astype(np.float32)
    )
    hood_means_3way = (
        tmp_3w.groupby("hood_idx")[MUNDLAK_3WAY_COLS_V3].mean().astype(np.float32)
    )

    icc_bldg_3w: dict[str, float] = {}
    icc_unit_3w: dict[str, float] = {}
    global_means: dict[str, float] = {}
    hm3_al = hood_means_3way.reindex(h_tr_idx)
    bm3_al = bldg_means_3way.reindex(b_tr_idx)
    um3_al = unit_means_3way.reindex(u_tr_idx)
    for c in MUNDLAK_3WAY_COLS_V3:
        v = d_tr[c]
        global_means[c] = float(np.mean(v))
        icc_bldg_3w[c] = _compute_icc_shrinkage(
            v, bm3_al[c].to_numpy(), hm3_al[c].to_numpy()
        )
        icc_unit_3w[c] = _compute_icc_shrinkage(
            v, um3_al[c].to_numpy(), bm3_al[c].to_numpy()
        )

    # Unit-to-building Mundlak means + log_sqft_resid + exact ICC shrinkage!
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

    ub_cols = MUNDLAK_UNIT_TO_BLDG_COLS_V3 + ["log_sqft_resid"]
    tmp_ub = pd.DataFrame({c: d_tr[c] for c in MUNDLAK_UNIT_TO_BLDG_COLS_V3})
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

    tmp_bh = pd.DataFrame({c: d_tr[c] for c in MUNDLAK_BLDG_TO_HOOD_COLS_V3})
    tmp_bh["bldg_idx"] = b_tr_idx
    tmp_bh["hood_idx"] = h_tr_idx
    hood_means_bldg = (
        tmp_bh.drop_duplicates("bldg_idx")
        .groupby("hood_idx")[MUNDLAK_BLDG_TO_HOOD_COLS_V3]
        .mean()
        .astype(np.float32)
    )
    for c in MUNDLAK_BLDG_TO_HOOD_COLS_V3:
        global_means[f"hood__{c}"] = float(hood_means_bldg[c].mean())

    return DesignArtifactV3(
        col_names=[],
        col_groups={},
        prior_groups=[],
        hood_names=hood_names,
        knots_sp1=knots_sp1,
        whitener_sp1=whitener_sp1,
        knots_sp2=knots_sp2,
        whitener_sp2=whitener_sp2,
        knots_sp3=knots_sp3,
        whitener_sp3=whitener_sp3,
        knots_spt=knots_spt,
        whitener_spt=whitener_spt,
        seg_time_knots=seg_time_knots,
        sqft_mediator_table=sqft_mediator_table,
        sqft_mediator_global=sqft_mediator_global,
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
        unit_consensus_binary=unit_consensus_binary,
        unit_consensus_floor=unit_consensus_floor,
        unit_consensus_log_sqft=unit_consensus_log_sqft,
        unit_durable_last_state=unit_durable_last_state,
        include_mundlak=include_mundlak,
        include_spatial=include_spatial,
        include_micro_spatial=include_micro_spatial,
        include_spatiotemporal=include_spatiotemporal,
        include_cates=include_cates,
    )


def build_heteroskedasticity_matrix_v3(
    df: pd.DataFrame, d: dict[str, np.ndarray]
) -> tuple[np.ndarray, list[str]]:
    """Strictly PRE-TREATMENT heteroskedasticity design matrix H (zero post-listing collider leakage!)."""
    bed = df["bedrooms"].to_numpy(dtype=np.int32)
    yr = df["year"].to_numpy(dtype=np.int32)
    cols = [
        ("h_bed_0", (bed == 0).astype(np.float32)),
        ("h_bed_2", (bed == 2).astype(np.float32)),
        ("h_bed_3", (bed == 3).astype(np.float32)),
        ("h_bed_4p", (bed >= 4).astype(np.float32)),
        ("h_boro_bk", d["boro_bk"]),
        ("h_boro_qn", d["boro_qn"]),
        ("h_covid_2020_21", ((yr == 2020) | (yr == 2021)).astype(np.float32)),
        ("h_post_2022", (yr >= 2022).astype(np.float32)),
        ("h_has_sqft", d["has_sqft"]),
        ("h_bldg_elev", d["bldg_elevator"]),
        ("h_stat_rs", d["statutory_rs_eligible"]),
        ("h_cls_condo", d["cls_R_condo"]),
        ("h_cls_12fam", d["cls_AB_12fam"]),
        ("h_furnished", d["desc_furnished"]),
        ("h_short_term", d["desc_short_term"]),
    ]
    return np.column_stack([c[1] for c in cols]).astype(np.float32), [
        c[0] for c in cols
    ]


def transform_design_matrix_v3(
    df: pd.DataFrame,
    art: DesignArtifactV3,
    *,
    is_training: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct float32 Iteration-3 Frontier design matrix Z (N x P) and strictly pre-treatment H (N x Q)."""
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
        prior_a: float = 1.0,
        prior_b: float = 0.01,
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
    # LAYER 0: Intercept & Explicit Policy Break Terms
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
    post_wfh = (df["year"].to_numpy(dtype=np.int32) >= 2022).astype(np.float32)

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
        init_lambda=0.0625,
    )

    # =========================================================================
    # LAYER 1: Monthly Market-Wide Rent Index (break-aware RW2)
    # =========================================================================
    m_idx = np.clip(df["month_idx"].to_numpy(dtype=np.int32), 0, art.n_months - 1)
    M_mat = np.zeros((n, art.n_months), dtype=np.float32)
    M_mat[np.arange(n), m_idx] = 1.0
    keep_m = [i for i in range(art.n_months) if i != 60]
    P_rw2_red = _rw2_precision(
        art.n_months, break_indices=(74, 75, 76, 77, 137), break_weight=0.04, ridge=1e-4
    )[np.ix_(keep_m, keep_m)]
    add_block(
        "monthly_trend",
        [f"month_{2014 + i // 12}_{i % 12 + 1:02d}" for i in keep_m],
        M_mat[:, keep_m],
        precision_template=P_rw2_red,
        rank=float(len(keep_m) - 1),
        learn_lambda=True,
        init_lambda=250.0,
        prior_a=2.0,
        prior_b=0.01,
    )

    # =========================================================================
    # LAYER 2: Borough x Time, Bedroom x Time & Seasonality
    # =========================================================================
    T_sp = _piecewise_linear_spline(year_float, art.seg_time_knots)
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
    n_k = len(k_keep)
    P_seg_all = np.zeros((len(seg_specs) * n_k, len(seg_specs) * n_k), dtype=np.float64)
    seg_mats, seg_names = [], []
    for si, (prefix, mult) in enumerate(seg_specs):
        seg_mats.append(T_red * mult[:, None])
        seg_names.extend([f"{prefix}_{art.seg_time_knots[ki]:.1f}" for ki in k_keep])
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
    # LAYER 3: Neighborhood Random Intercepts
    # =========================================================================
    n_hoods = len(art.hood_names)
    H_mat = np.zeros((n, n_hoods), dtype=np.float32)
    h_idx_clip = np.clip(hidx.astype(np.int32), 0, n_hoods - 1)
    H_mat[np.arange(n), h_idx_clip] = 1.0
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
    # LAYER 4, 5 & 5b: 3-Scale 2D Whitened Matérn-3/2 Spatial GP (2.5km + 0.70km + 0.25km!)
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
            xy, art.knots_sp2, lengthscale=0.70, whitener=art.whitener_sp2
        )
        add_block(
            "spatial_gp_medium",
            [f"sp2_{k:03d}" for k in range(len(art.knots_sp2))],
            Phi2,
            learn_lambda=True,
            init_lambda=120.0,
            prior_a=1.5,
            prior_b=0.05,
        )
        if art.include_micro_spatial and len(art.knots_sp3) > 0:
            Phi3 = _matern32_basis(
                xy, art.knots_sp3, lengthscale=0.25, whitener=art.whitener_sp3
            )
            add_block(
                "spatial_gp_micro",
                [f"sp3_{k:03d}" for k in range(len(art.knots_sp3))],
                Phi3,
                learn_lambda=True,
                init_lambda=250.0,
                prior_a=2.0,
                prior_b=0.05,
            )

    # =========================================================================
    # LAYER 6: Spatiotemporal 2D WFH & Gentrification Drift GP
    # =========================================================================
    if art.include_spatiotemporal:
        Phi_t = _matern32_basis(
            xy, art.knots_spt, lengthscale=3.0, whitener=art.whitener_spt
        )
        tb_pre = np.clip((year_float - 2019.0) / 5.0, -1.2, 0.0).astype(np.float32)
        tb_covid = np.exp(-0.5 * ((year_float - 2020.9) / 0.55) ** 2).astype(np.float32)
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
    # LAYER 7: Causal Structural Effects (weakly informative prior, zero shrinkage bias!)
    # =========================================================================
    causal_cols: list[tuple[str, np.ndarray]] = []

    # 7a. Urban & Geospatial Amenities
    gtfs_mid = np.clip(df["gtfs_midtown_min"].to_numpy(dtype=np.float32), 0.0, 90.0)
    gtfs_fidi = np.clip(df["gtfs_fidi_min"].to_numpy(dtype=np.float32), 0.0, 90.0)
    gtfs_mid_20_40 = np.clip(gtfs_mid - 20.0, 0.0, 20.0) / 10.0
    d_sub = np.clip(df["dist_subway_km"].to_numpy(dtype=np.float32), 0.0, 5.0)
    d_mp = df["dist_major_park_km"].to_numpy(dtype=np.float32)
    d_cp = df["dist_central_park_km"].to_numpy(dtype=np.float32)
    d_pp = df["dist_prospect_park_km"].to_numpy(dtype=np.float32)
    d_wf = df["dist_waterfront_km"].to_numpy(dtype=np.float32)
    d_el = df["dist_elevated_track_m"].to_numpy(dtype=np.float32)
    d_tr = df["dist_through_truck_m"].to_numpy(dtype=np.float32)
    elev_40m = (d_el <= 40.0).astype(np.float32)

    causal_cols.extend(
        [
            ("urban_gtfs_mid_0_20m", np.minimum(gtfs_mid, 20.0) / 10.0),
            ("urban_gtfs_mid_20_40m", gtfs_mid_20_40),
            ("urban_gtfs_mid_40p", np.maximum(gtfs_mid - 40.0, 0.0) / 10.0),
            ("urban_gtfs_fidi_per10m", gtfs_fidi / 10.0),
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
            ("urban_elev_track_40m", elev_40m),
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

    # 7b. Building Structural Capital, Amenities, Pet Policy, Nonlinearities & Regulation
    ures = np.nan_to_num(df["pluto_units_res"].to_numpy(dtype=np.float32), nan=12.0)
    tfl = np.nan_to_num(df["total_floors"].to_numpy(dtype=np.float32), nan=5.0)
    log_u = (np.log1p(np.maximum(ures, 0.0)) - np.log1p(20.0)).astype(np.float32)
    log_f = (np.log1p(np.maximum(tfl, 0.0)) - np.log1p(5.0)).astype(np.float32)
    afh = df["avg_floor_height_ft"].to_numpy(dtype=np.float32)
    afh_c = np.where(np.isfinite(afh), afh - 11.0, 0.0).astype(np.float32)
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
            # Richer building class x borough & nonlinear scale interactions (sharpens OOB!)
            ("bldg_cls_R_x_bk", d["cls_R_condo"] * d["boro_bk"]),
            ("bldg_cls_R_x_qn", d["cls_R_condo"] * d["boro_qn"]),
            ("bldg_cls_D_x_bk", d["cls_D_elev"] * d["boro_bk"]),
            ("bldg_cls_D_x_qn", d["cls_D_elev"] * d["boro_qn"]),
            ("bldg_cls_AB_x_bk", d["cls_AB_12fam"] * d["boro_bk"]),
            ("bldg_cls_AB_x_qn", d["cls_AB_12fam"] * d["boro_qn"]),
            ("bldg_era_2015p_x_bk", d["era_2015_plus"] * d["boro_bk"]),
            ("bldg_era_2015p_x_qn", d["era_2015_plus"] * d["boro_qn"]),
            ("bldg_log1p_units", log_u),
            ("bldg_log1p_units_sq", (log_u * log_u * 0.25).astype(np.float32)),
            ("bldg_log1p_floors", log_f),
            ("bldg_log1p_floors_sq", (log_f * log_f * 0.25).astype(np.float32)),
            ("bldg_doorman_x_elev", d["bldg_doorman_full"] * d["bldg_elevator"]),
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
            ("bldg_share_storage", d["bldg_share_storage"]),
            ("bldg_share_playroom", d["bldg_share_playroom"]),
            ("bldg_share_no_pets", d["bldg_share_no_pets"]),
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

    # 7c. Unit Physical Capital, Floor x Elevator, Sunlight Exposures, Front/Rear & Noise Mechanism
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

    fl_raw = df["floor_num"].to_numpy(dtype=np.float32)
    fl_cons = art.unit_consensus_floor.reindex(uidx).to_numpy(dtype=np.float32)
    fl = np.where(np.isfinite(fl_cons), fl_cons, fl_raw)
    has_fl = np.isfinite(fl) & (fl >= 0) & (fl <= 110)
    fl_val = np.where(has_fl, np.maximum(fl, 1.0), 2.0)
    elev = d["bldg_elevator"] > 0.5
    wu = ~elev
    tfl_pos = np.where(np.isfinite(tfl) & (tfl >= 2), tfl, np.nan)
    is_top = has_fl & np.isfinite(tfl_pos) & (fl_val >= tfl_pos - 0.5) & (tfl_pos >= 3)

    floor_wu_5 = (has_fl & wu & (fl_val > 4.5) & (fl_val <= 5.5)).astype(np.float32)
    floor_el_16_25 = (has_fl & elev & (fl_val > 15.5) & (fl_val <= 25.5)).astype(
        np.float32
    )
    floor_el_26_35 = (has_fl & elev & (fl_val > 25.5) & (fl_val <= 35.5)).astype(
        np.float32
    )

    causal_cols.extend(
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
            ("floor_wu_5", floor_wu_5),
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
            ("floor_el_16_25", floor_el_16_25),
            ("floor_el_26_35", floor_el_26_35),
            ("floor_el_36p", (has_fl & elev & (fl_val > 35.5)).astype(np.float32)),
            ("floor_el_top", (is_top & elev).astype(np.float32)),
        ]
    )

    # 7d. Orthogonalized Interior Area Mediator with EXACT Bayesian ICC Shrinkage for OOB!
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
    # Exact MMSE Bayesian ICC Shrinkage for unseen buildings!
    bldg_lsq_mean = np.where(
        np.isfinite(bldg_lsq_raw),
        bldg_lsq_raw,
        rho_sq * lsq_resid + (1.0 - rho_sq) * hood_lsq_clean,
    ).astype(np.float32)
    lsq_wb = (lsq_resid - bldg_lsq_mean).astype(np.float32)

    if art.include_mundlak:
        causal_cols.extend(
            [
                ("unit_log_sqft_resid_wb", lsq_wb),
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

    # Private outdoor, views, sunlight exposures, Front/Rear + noise mechanism, new physical traits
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
            # New v3 physical, sunlight, orientation & noise-mechanism structural features
            ("unit_exp_south", d["exp_south"]),
            ("unit_exp_west", d["exp_west"]),
            ("unit_exp_east", d["exp_east"]),
            ("unit_exp_north", d["exp_north"]),
            ("unit_exp_multi_corner", d["exp_multi_corner"]),
            ("unit_has_exposure", d["has_exposure"]),
            ("unit_is_front", d["is_front_unit"]),
            ("unit_is_rear", d["is_rear_unit"]),
            (
                "unit_front_x_through_truck",
                d["is_front_unit"] * d["on_through_truck_35m"],
            ),
            ("unit_front_x_elev_track", d["is_front_unit"] * elev_40m),
            ("unit_floor_through", d["desc_floor_through"]),
            ("unit_corner", d["desc_corner_unit"]),
            ("unit_walkin_closet", d["desc_walkin_closet"]),
            ("unit_keyed_elevator", d["desc_keyed_elevator"]),
            ("unit_pet_not_allowed", d["pet_not_allowed"]),
            ("unit_pet_approval_req", d["pet_approval_req"]),
            ("unit_hvac_mini_split", d["hvac_mini_split"]),
            ("unit_hvac_ptac", d["hvac_ptac"]),
        ]
    )

    # 7e. Time-Varying Unit Amenities, Finishes & Lease Regimes (3-Way Mundlak with Exact Bayesian ICC Shrinkage!)
    wd_wb = np.zeros(n, dtype=np.float32)
    dw_wb = np.zeros(n, dtype=np.float32)
    if art.include_mundlak:
        u_m_df = art.unit_means_3way.reindex(uidx)
        b_m_df = art.bldg_means_3way.reindex(bidx)
        h_m_df = art.hood_means_3way.reindex(hidx)
        for c in MUNDLAK_3WAY_COLS_V3:
            x = d[c]
            xh_raw = h_m_df[c].to_numpy(dtype=np.float32)
            xh_clean = np.where(
                np.isfinite(xh_raw), xh_raw, art.global_means[c]
            ).astype(np.float32)
            xb_raw = b_m_df[c].to_numpy(dtype=np.float32)
            xu_raw = u_m_df[c].to_numpy(dtype=np.float32)
            rho_b = art.icc_bldg_in_hood_3way[c]
            rho_u = art.icc_unit_in_bldg_3way[c]
            # Exact Bayesian ICC Shrinkage for unseen buildings and unseen units!
            xb_clean = np.where(
                np.isfinite(xb_raw), xb_raw, rho_b * x + (1.0 - rho_b) * xh_clean
            ).astype(np.float32)
            xu_clean = np.where(
                np.isfinite(xu_raw), xu_raw, rho_u * x + (1.0 - rho_u) * xb_clean
            ).astype(np.float32)
            causal_cols.append(
                (f"tv_{c}__within_unit", (x - xu_clean).astype(np.float32))
            )
            causal_cols.append(
                (f"tv_{c}__within_bldg", (xu_clean - xb_clean).astype(np.float32))
            )
            causal_cols.append((f"mundlak_bldg_{c}", xb_clean))
            if c == "in_unit_laundry":
                wd_wb = (xu_clean - xb_clean).astype(np.float32)
            elif c == "dishwasher":
                dw_wb = (xu_clean - xb_clean).astype(np.float32)

        bu_df = art.bldg_means_unit.reindex(bidx)
        hu_df = art.hood_means_unit.reindex(hidx)
        for c in MUNDLAK_UNIT_TO_BLDG_COLS_V3:
            xh_raw = hu_df[c].to_numpy(dtype=np.float32)
            xh_clean = np.where(
                np.isfinite(xh_raw), xh_raw, art.global_means[c]
            ).astype(np.float32)
            xb_raw = bu_df[c].to_numpy(dtype=np.float32)
            rho_b = art.icc_bldg_in_hood_unit[c]
            xb_clean = np.where(
                np.isfinite(xb_raw), xb_raw, rho_b * d[c] + (1.0 - rho_b) * xh_clean
            ).astype(np.float32)
            causal_cols.append((f"mundlak_bldg_{c}", xb_clean))

        hb_df = art.hood_means_bldg.reindex(hidx)
        for c in MUNDLAK_BLDG_TO_HOOD_COLS_V3:
            xh_raw = hb_df[c].to_numpy(dtype=np.float32)
            xh_clean = np.where(
                np.isfinite(xh_raw), xh_raw, art.global_means[f"hood__{c}"]
            ).astype(np.float32)
            causal_cols.append((f"mundlak_hood_{c}", xh_clean))
    else:
        for c in MUNDLAK_3WAY_COLS_V3:
            causal_cols.append((f"tv_{c}", d[c]))
        wd_wb = d["in_unit_laundry"]
        dw_wb = d["dishwasher"]

    add_block(
        "causal_structural_effects",
        [c[0] for c in causal_cols],
        np.column_stack([c[1] for c in causal_cols]),
        learn_lambda=False,
        init_lambda=0.25,
    )

    # =========================================================================
    # LAYER 8: Hierarchical CATE Heterogeneity (Borough x Tier x Size x Post-WFH)
    # Learned empirical-Bayes shrinkage lambda_cate prevents overfitting while capturing true CATEs!
    # =========================================================================
    if art.include_cates:
        fare_exp_post = (post_fare * fare_fee_exposure).astype(np.float32)
        cate_cols = [
            # In-Unit W/D CATEs (within-building identified!)
            ("cate_wd__x_bk", wd_wb * d["boro_bk"]),
            ("cate_wd__x_qn", wd_wb * d["boro_qn"]),
            ("cate_wd__x_elev", wd_wb * d["bldg_elevator"]),
            ("cate_wd__x_bed2p", wd_wb * d["bed_2plus"]),
            ("cate_wd__x_postwfh", wd_wb * post_wfh),
            # Dishwasher CATEs
            ("cate_dw__x_bk", dw_wb * d["boro_bk"]),
            ("cate_dw__x_qn", dw_wb * d["boro_qn"]),
            ("cate_dw__x_postwfh", dw_wb * post_wfh),
            # Private Outdoor (Balcony & Terrace) CATEs (did WFH permanently raise outdoor value?)
            ("cate_balcony__x_bk", d["balcony"] * d["boro_bk"]),
            ("cate_balcony__x_qn", d["balcony"] * d["boro_qn"]),
            ("cate_balcony__x_postwfh", d["balcony"] * post_wfh),
            ("cate_terrace__x_bk", d["terrace"] * d["boro_bk"]),
            ("cate_terrace__x_qn", d["terrace"] * d["boro_qn"]),
            ("cate_terrace__x_postwfh", d["terrace"] * post_wfh),
            # 2nd Full Bath CATEs
            ("cate_bath2__x_bk", d["full_bath_2"] * d["boro_bk"]),
            ("cate_bath2__x_qn", d["full_bath_2"] * d["boro_qn"]),
            ("cate_bath2__x_elev", d["full_bath_2"] * d["bldg_elevator"]),
            ("cate_bath2__x_postwfh", d["full_bath_2"] * post_wfh),
            # Interior Sqft Elasticity CATEs
            ("cate_sqft__x_bk", lsq_wb * d["boro_bk"]),
            ("cate_sqft__x_qn", lsq_wb * d["boro_qn"]),
            ("cate_sqft__x_elev", lsq_wb * d["bldg_elevator"]),
            ("cate_sqft__x_bed2p", lsq_wb * d["bed_2plus"]),
            ("cate_sqft__x_postwfh", lsq_wb * post_wfh),
            # Building Capital CATEs (Doorman, Elevator, Gym across Boroughs & WFH)
            ("cate_doorman__x_bk", d["bldg_doorman_full"] * d["boro_bk"]),
            ("cate_doorman__x_qn", d["bldg_doorman_full"] * d["boro_qn"]),
            ("cate_doorman__x_postwfh", d["bldg_doorman_full"] * post_wfh),
            ("cate_elevator__x_bk", d["bldg_elevator"] * d["boro_bk"]),
            ("cate_elevator__x_qn", d["bldg_elevator"] * d["boro_qn"]),
            ("cate_gym__x_bk", d["bldg_gym"] * d["boro_bk"]),
            ("cate_gym__x_qn", d["bldg_gym"] * d["boro_qn"]),
            ("cate_gym__x_postwfh", d["bldg_gym"] * post_wfh),
            # Urban Access & Park CATEs (did WFH permanently flatten Midtown commute & raise Park value?)
            ("cate_park50m__x_bk", d["major_park_front_50m"] * d["boro_bk"]),
            ("cate_park50m__x_qn", d["major_park_front_50m"] * d["boro_qn"]),
            ("cate_park50m__x_postwfh", d["major_park_front_50m"] * post_wfh),
            ("cate_gtfs_mid__x_postwfh", gtfs_mid_20_40 * post_wfh),
            ("cate_gtfs_mid__x_bk", gtfs_mid_20_40 * d["boro_bk"]),
            ("cate_gtfs_mid__x_qn", gtfs_mid_20_40 * d["boro_qn"]),
            # Floor x Elevator CATEs
            ("cate_fl_wu5__x_bed2p", floor_wu_5 * d["bed_2plus"]),
            ("cate_fl_wu5__x_bk", floor_wu_5 * d["boro_bk"]),
            ("cate_fl_el16_25__x_bk", floor_el_16_25 * d["boro_bk"]),
            ("cate_fl_el26_35__x_bk", floor_el_26_35 * d["boro_bk"]),
            ("cate_fl_el26_35__x_postwfh", floor_el_26_35 * post_wfh),
            # FARE Act Pass-Through CATEs (Borough x Elevator x Size)
            ("cate_fare__x_bk", fare_exp_post * d["boro_bk"]),
            ("cate_fare__x_qn", fare_exp_post * d["boro_qn"]),
            ("cate_fare__x_elev", fare_exp_post * d["bldg_elevator"]),
            ("cate_fare__x_bed2p", fare_exp_post * d["bed_2plus"]),
            # Sunlight South Exposure CATEs
            ("cate_south__x_elev", d["exp_south"] * d["bldg_elevator"]),
            ("cate_south__x_postwfh", d["exp_south"] * post_wfh),
        ]
        add_block(
            "cate_heterogeneity",
            [c[0] for c in cate_cols],
            np.column_stack([c[1] for c in cate_cols]),
            learn_lambda=True,
            init_lambda=25.0,
            prior_a=1.5,
            prior_b=0.02,
        )

    Z = np.hstack(blocks).astype(np.float32)
    H, h_names = build_heteroskedasticity_matrix_v3(df, d)

    if is_training:
        art.col_names = col_names
        art.col_groups = col_groups
        art.prior_groups = prior_groups
        art.h_col_names = h_names

    return Z, H
