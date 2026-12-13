"""Iteration-5 Frontier Design Matrix (`M5a`): Rich 5-Borough PLUTO Structural Capital,
NYC DOE School District x Family Interactions, Street-Corridor REs & 16 SVC 2D GPs.

Extends `design_v4` strictly with zero-leakage, pre-treatment municipal physical & institutional
capital (no post-treatment colliders, no black-box trees inside Z):
  - Top 38 exact NYC DOF `pluto_bldg_class` REs (distinguishing D4 co-op vs R4 condo vs D7/C1/C6/S2)
  - NYC Zoning tier (`pluto_zone_grp`), 62 NYPD Police Precincts, 26 NYC DOE Community School Districts
    + School District x Family (2BR+) interaction REs
  - Continuous PLUTO geometry & capital: lot frontage, building depth ratio, footprint area,
    built FAR & FAR utilization, commercial share, corner lot, attached/detached, major alteration
    era, Manhattan Avenue indicator (+ Ground-Floor Avenue noise interaction)
  - Iconic Street-Corridor Random Effects (~240 corridors with >= 45 training buildings)
  - 5 additional Spatially-Varying Coefficient (SVC) 2D Matérn-3/2 GPs (16 total SVC 2D GPs):
    In-Unit W/D, Co-op (D4/C6), High Floor (10+), Corner Lot, and Manhattan Avenue!
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from scm_nyc.models.design import PriorGroup, _matern32_basis
from scm_nyc.models.design_v4 import (
    DesignArtifactV4,
    fit_design_artifact_v4,
    transform_design_matrix_v4,
)


@dataclass
class DesignArtifactV5:
    base_v4: DesignArtifactV4
    col_names: list[str]
    col_groups: dict[str, str]
    prior_groups: list[PriorGroup]
    h_col_names: list[str]
    top_bldg_classes: list[str]
    zone_groups: list[str]
    school_dists: list[str]
    police_prcts: list[str]
    top_street_corridors: list[int]
    cont_medians: dict[str, float]


def fit_design_artifact_v5(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    *,
    seed: int = 20261212,
) -> DesignArtifactV5:
    """Fit all zero-leakage v5 design artifacts strictly on `train_mask`."""
    base_v4 = fit_design_artifact_v4(df, train_mask, seed=seed)
    tr = df.loc[train_mask]
    tr_b = tr.drop_duplicates("bldg_idx")

    # Top 38 exact NYC DOF building classes with >= 100 training buildings
    bc_cnt = tr_b["pluto_bldg_class"].fillna("").astype(str).str.strip().value_counts()
    top_bc = [c for c, cnt in bc_cnt.items() if c and cnt >= 100][:38]

    zone_groups = sorted([z for z in tr_b["pluto_zone_grp"].fillna("OTHER").astype(str).unique() if z != "OTHER"])
    sd_cnt = tr_b["sd_clean"].fillna("00").astype(str).value_counts()
    school_dists = sorted([s for s, cnt in sd_cnt.items() if s != "00" and cnt >= 100])
    pp_cnt = tr_b["pp_clean"].fillna("0").astype(str).value_counts()
    police_prcts = sorted([p for p, cnt in pp_cnt.items() if p != "0" and cnt >= 100])

    # Street corridors with >= 45 training buildings (empirical-Bayes shrunk REs)
    st_cnt = tr_b["street_corridor_id"].value_counts()
    top_streets = sorted([int(s) for s, cnt in st_cnt.items() if cnt >= 45])[:260]

    cont_cols = [
        "log_lotfront", "bldg_depth_ratio", "log_bldg_footprint",
        "log_builtfar", "far_utilization", "pluto_com_share",
    ]
    cont_medians: dict[str, float] = {}
    for c in cont_cols:
        vals = tr_b[c].to_numpy(dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        cont_medians[c] = float(np.median(fin)) if len(fin) else 0.0

    return DesignArtifactV5(
        base_v4=base_v4,
        col_names=[],
        col_groups={},
        prior_groups=[],
        h_col_names=[],
        top_bldg_classes=top_bc,
        zone_groups=zone_groups,
        school_dists=school_dists,
        police_prcts=police_prcts,
        top_street_corridors=top_streets,
        cont_medians=cont_medians,
    )


def transform_design_matrix_v5(
    df: pd.DataFrame,
    art5: DesignArtifactV5,
    *,
    is_training: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct Iteration-5 Frontier design matrix Z (N x ~3,130) & strictly pre-treatment H."""
    Z4, H = transform_design_matrix_v4(df, art5.base_v4, is_training=is_training)
    n = len(df)
    art4 = art5.base_v4

    blocks: list[np.ndarray] = [Z4]
    col_names = list(art4.col_names)
    col_groups = dict(art4.col_groups)
    prior_groups = list(art4.prior_groups)
    cursor = Z4.shape[1]

    def add_block(
        group_name: str,
        names: list[str],
        mat: np.ndarray,
        *,
        learn_lambda: bool = True,
        init_lambda: float = 50.0,
        prior_a: float = 1.5,
        prior_b: float = 0.02,
    ) -> None:
        nonlocal cursor
        mat32 = np.ascontiguousarray(mat, dtype=np.float32)
        assert mat32.shape == (n, len(names)), f"Shape mismatch in {group_name}: {mat32.shape} vs {len(names)}"
        assert np.isfinite(mat32).all(), f"Non-finite entries in {group_name}"
        blocks.append(mat32)
        for nm in names:
            col_names.append(nm)
            col_groups[nm] = group_name
        dim = len(names)
        prior_groups.append(
            PriorGroup(group_name, cursor, cursor + dim, np.eye(dim, dtype=np.float64), float(dim), learn_lambda, init_lambda, prior_a, prior_b)
        )
        cursor += dim

    # 1. Exact NYC DOF Building Class REs (top 38 classes)
    bc_s = df["pluto_bldg_class"].fillna("").astype(str).str.strip().to_numpy()
    bc_map = {c: i for i, c in enumerate(art5.top_bldg_classes)}
    M_bc = np.zeros((n, len(art5.top_bldg_classes)), dtype=np.float32)
    for c, ci in bc_map.items():
        M_bc[bc_s == c, ci] = 1.0
    add_block("pluto_bldg_class_re", [f"bldg_cls_exact__{c}" for c in art5.top_bldg_classes], M_bc, init_lambda=40.0)

    # 2. NYC Zoning Group + Police Precinct + School District (Main + Family 2BR+ Interaction!)
    zg_s = df["pluto_zone_grp"].fillna("OTHER").astype(str).to_numpy()
    M_zg = np.zeros((n, len(art5.zone_groups)), dtype=np.float32)
    for zi, z in enumerate(art5.zone_groups):
        M_zg[zg_s == z, zi] = 1.0
    add_block("pluto_zoning_re", [f"bldg_zone__{z}" for z in art5.zone_groups], M_zg, init_lambda=60.0)

    pp_s = df["pp_clean"].fillna("0").astype(str).to_numpy()
    M_pp = np.zeros((n, len(art5.police_prcts)), dtype=np.float32)
    for pi, p in enumerate(art5.police_prcts):
        M_pp[pp_s == p, pi] = 1.0
    add_block("police_precinct_re", [f"urban_prct__{p}" for p in art5.police_prcts], M_pp, init_lambda=80.0)

    sd_s = df["sd_clean"].fillna("00").astype(str).to_numpy()
    bed2p = (df["bedrooms"].to_numpy(dtype=np.int32) >= 2).astype(np.float32)
    M_sd = np.zeros((n, len(art5.school_dists)), dtype=np.float32)
    M_sd_fam = np.zeros((n, len(art5.school_dists)), dtype=np.float32)
    for si, s in enumerate(art5.school_dists):
        m = (sd_s == s)
        M_sd[m, si] = 1.0
        M_sd_fam[m, si] = bed2p[m]
    add_block("school_district_main_re", [f"urban_sd__{s}" for s in art5.school_dists], M_sd, init_lambda=60.0)
    add_block("school_district_family_re", [f"urban_sd_fam2p__{s}" for s in art5.school_dists], M_sd_fam, init_lambda=80.0)

    # 3. Continuous Pre-Treatment PLUTO Geometry, Alterations, Corner Lot, & Avenue Frontage
    def _cont(col: str, clip_lo: float, clip_hi: float) -> np.ndarray:
        raw = df[col].to_numpy(dtype=np.float32)
        med = art5.cont_medians[col]
        return np.where(np.isfinite(raw), np.clip(raw - med, clip_lo, clip_hi), 0.0).astype(np.float32)

    is_corner = df["pluto_is_corner_lot"].fillna(0).to_numpy(dtype=np.float32)
    is_det = df["pluto_is_detached"].fillna(0).to_numpy(dtype=np.float32)
    is_att = df["pluto_is_attached"].fillna(0).to_numpy(dtype=np.float32)
    is_irr = df["pluto_irrlot"].fillna(0).to_numpy(dtype=np.float32)
    has_bsmt = df["pluto_has_basement"].fillna(0).to_numpy(dtype=np.float32)
    has_alt = df["has_major_alter"].fillna(0).to_numpy(dtype=np.float32)
    alt_2000 = df["alter_post2000"].fillna(0).to_numpy(dtype=np.float32)
    alt_2010 = df["alter_post2010"].fillna(0).to_numpy(dtype=np.float32)
    is_ave = df["is_mn_avenue"].fillna(0).to_numpy(dtype=np.float32)
    is_multi_b = df["is_multi_bldg_complex"].fillna(0).to_numpy(dtype=np.float32)
    fl_raw = df["floor_num"].to_numpy(dtype=np.float32)
    fl_low12 = (np.isfinite(fl_raw) & (fl_raw <= 2.5)).astype(np.float32)
    fl_high10p = (np.isfinite(fl_raw) & (fl_raw >= 10.0)).astype(np.float32)
    has_ret = df["has_ground_retail"].fillna(0).to_numpy(dtype=np.float32)

    pluto_geo_cols = [
        ("bldg_log_lotfront", _cont("log_lotfront", -1.5, 2.0)),
        ("bldg_depth_ratio", _cont("bldg_depth_ratio", -0.6, 0.6)),
        ("bldg_log_footprint", _cont("log_bldg_footprint", -2.0, 2.5)),
        ("bldg_log_builtfar", _cont("log_builtfar", -2.0, 2.5)),
        ("bldg_far_utilization", _cont("far_utilization", -1.2, 1.5)),
        ("bldg_com_share", _cont("pluto_com_share", -0.5, 1.0)),
        ("bldg_multi_bldg_complex", is_multi_b),
        ("bldg_corner_lot", is_corner),
        ("bldg_detached", is_det),
        ("bldg_attached", is_att),
        ("bldg_irregular_lot", is_irr),
        ("bldg_has_basement", has_bsmt),
        ("bldg_has_major_alter", has_alt),
        ("bldg_alter_post2000", alt_2000),
        ("bldg_alter_post2010", alt_2010),
        ("urban_is_mn_avenue", is_ave),
        ("unit_mn_avenue_x_low_floor", is_ave * fl_low12),
        ("unit_ground_retail_x_low_floor", has_ret * fl_low12),
    ]
    add_block("pluto_physical_capital_v5", [c[0] for c in pluto_geo_cols], np.column_stack([c[1] for c in pluto_geo_cols]), init_lambda=10.0)

    # 4. Iconic NYC Street-Corridor Random Effects (~240 corridors with >= 45 bldgs)
    st_ids = df["street_corridor_id"].fillna(-1).to_numpy(dtype=np.int32)
    st_map = {sid: i for i, sid in enumerate(art5.top_street_corridors)}
    M_st = np.zeros((n, len(art5.top_street_corridors)), dtype=np.float32)
    st_pos = np.array([st_map.get(int(s), -1) for s in st_ids], dtype=np.int32)
    hit = st_pos >= 0
    M_st[np.where(hit)[0], st_pos[hit]] = 1.0
    add_block("street_corridor_re", [f"street_corr_{sid}" for sid in art5.top_street_corridors], M_st, init_lambda=120.0)

    # 5. Five Additional Spatially-Varying Coefficient (SVC) 2D GPs (11 -> 16 total SVC GPs!)
    xy = np.column_stack([df["x_km"].to_numpy(dtype=np.float32), df["y_km"].to_numpy(dtype=np.float32)])
    Phi_svc = _matern32_basis(xy, art4.knots_svc, lengthscale=2.5, whitener=art4.whitener_svc)
    K_svc = len(art4.knots_svc)
    idx4 = {nm: i for i, nm in enumerate(art4.col_names)}
    wd_wb_col = Z4[:, idx4["tv_in_unit_laundry__within_bldg"]]
    is_coop = np.isin(bc_s, ["D4", "C6"]).astype(np.float32)

    extra_svcs = [
        ("svc_laundry_wb", wd_wb_col),
        ("svc_coop_d4c6", is_coop),
        ("svc_high_floor10p", fl_high10p),
        ("svc_corner_lot", is_corner),
        ("svc_mn_avenue", is_ave),
    ]
    for prefix, mult in extra_svcs:
        add_block(
            f"svc_gp__{prefix}",
            [f"{prefix}_{k:02d}" for k in range(K_svc)],
            Phi_svc * mult[:, None],
            learn_lambda=True,
            init_lambda=250.0,
            prior_a=2.0,
            prior_b=0.02,
        )

    Z5 = np.hstack(blocks).astype(np.float32)
    if is_training:
        art5.col_names = col_names
        art5.col_groups = col_groups
        art5.prior_groups = prior_groups
        art5.h_col_names = list(art4.h_col_names)

    return Z5, H
