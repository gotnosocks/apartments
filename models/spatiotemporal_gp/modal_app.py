"""Modal Massively Parallel GPU Orchestration for Spatiotemporal Location Premium Study (ST0 -> ST4).

Two clean, fault-isolated stages mounting `nyc-scm-v1-vol` and writing strictly under
`/vol/outputs/spatiotemporal/` (never touching prior M0-M7 artifacts):

  Stage 1 (`--stage ablation`):
      15 parallel H100-80GB containers: 5 spatiotemporal designs (ST0..ST4) x 3 zero-leakage
      holdout experiments (`expA`, `expB_oot2026`, `expC_spatial`), sharing the exact same lean
      non-geographic structural control core & 3-level collapsed Student-t entity hierarchy.
      Reports BOTH no-kriging and with-kriging metrics across all standard regimes plus surgical
      spatiotemporal slices (East River corridor, high/low seasonality summer-winter, era breakdown,
      Roosevelt Island, and 2026 quarterly horizon calibration).

  Stage 2 (`--stage full_fit --variant <WINNER>`):
      4 parallel H100-80GB chains (250 warmup + 400 post-warmup = 1,600 draws) on all 2,722,210
      listings + CPU aggregation producing Split-Rhat/ESS diagnostics, exact Space-Time DAG
      Variance Decomposition, 2D NYC Spatiotemporal Location Premium Atlas (2014-2026 with
      posterior uncertainty & Pr(Delta > 0)), 2D Spatially-Varying Seasonality Surface, and
      Top-44 Iconic Neighborhood Quarterly Trajectories (2014Q1-2026Q4 with 95% CIs).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import modal

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

APP_NAME = "nyc-rent-scm-spatiotemporal"
VOL_NAME = "nyc-scm-v1-vol"
OUT_ROOT = "/vol/outputs/spatiotemporal"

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
    )
    .add_local_python_source("models")
)

HIGH_SEAS_HOODS = frozenset(
    {
        "Morningside Heights",
        "Manhattan Valley",
        "Little Italy",
        "Financial District",
        "Fulton/Seaport",
        "Hudson Yards",
        "Chinatown",
        "Battery Park City",
    }
)

LOW_SEAS_HOODS = frozenset(
    {
        "Midwood",
        "Stuyvesant Town/PCV",
        "Hudson Square",
        "Fort Hamilton",
        "DUMBO",
        "Briarwood",
        "Brighton Beach",
        "Jackson Heights",
    }
)

ICONIC_HOODS = [
    "West Village",
    "Greenwich Village",
    "Soho",
    "Tribeca",
    "Chelsea",
    "Flatiron",
    "East Village",
    "Lower East Side",
    "Financial District",
    "Battery Park City",
    "Hudson Yards",
    "Hell's Kitchen",
    "Midtown",
    "Upper West Side",
    "Upper East Side",
    "Yorkville",
    "Lenox Hill",
    "Morningside Heights",
    "Central Harlem",
    "East Harlem",
    "Washington Heights",
    "Stuyvesant Town/PCV",
    "Roosevelt Island",
    "Williamsburg",
    "Greenpoint",
    "DUMBO",
    "Brooklyn Heights",
    "Cobble Hill",
    "Carroll Gardens",
    "Park Slope",
    "Fort Greene",
    "Bedford-Stuyvesant",
    "Crown Heights",
    "Bushwick",
    "Prospect Heights",
    "Bay Ridge",
    "Midwood",
    "Long Island City",
    "Hunters Point",
    "Astoria",
    "Sunnyside",
    "Jackson Heights",
    "Forest Hills",
    "Flushing",
]


def _compute_east_river_corridor_mask(
    df: pd.DataFrame, radius_km: float = 1.6
) -> np.ndarray:
    """Flag buildings within `radius_km` of the opposite East River bank (+ Roosevelt Island)."""
    import numpy as np
    from scipy.spatial import cKDTree

    from models.spatiotemporal_gp.spatiotemporal import classify_landmass

    b_uniq = df[["bldg_idx", "boro", "neighbourhood", "x_km", "y_km"]].drop_duplicates(
        "bldg_idx"
    )
    lm_b = classify_landmass(
        b_uniq["boro"].to_numpy(), b_uniq["neighbourhood"].to_numpy()
    )
    xy_b = b_uniq[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    mn_xy = xy_b[lm_b == 0]
    bk_xy = xy_b[lm_b == 1]

    t_mn = cKDTree(mn_xy)
    t_bk = cKDTree(bk_xy)
    near_river_b = np.zeros(len(b_uniq), dtype=bool)
    near_river_b[lm_b == 2] = True
    d_mn, _ = t_bk.query(mn_xy, k=1, workers=-1)
    near_river_b[lm_b == 0] = d_mn <= radius_km
    d_bk, _ = t_mn.query(bk_xy, k=1, workers=-1)
    near_river_b[lm_b == 1] = d_bk <= radius_km

    river_set = set(b_uniq.loc[near_river_b, "bldg_idx"].to_numpy(dtype=np.int64))
    return df["bldg_idx"].isin(river_set).to_numpy()


def _kriging_mode_for_variant(variant: str) -> str:
    if variant == "ST0_legacy_3era":
        return "euclidean_static"
    if variant in ("ST4_nonsep_hood_stkrig", "ST5_hybrid_doubly_centered"):
        return "barrier_aniso_spatiotemporal"
    return "barrier_aniso_static"


def _extract_hyper_summary(
    hyp_all: np.ndarray,
    rhat_hyp: np.ndarray,
    ess_hyp: np.ndarray,
    prior_groups: list,
) -> dict[str, Any]:
    """Summarize scalar variance/tail hyperparameters and learned precision lambda_g (+ implied SD)."""
    base_names = [
        "sigma_0",
        "tau_u",
        "tau_l",
        "tau_b",
        "nu_eps",
        "nu_u",
        "nu_l",
        "nu_b",
    ]
    out: dict[str, Any] = {}
    for i, nm in enumerate(base_names):
        out[nm] = {
            "mean": round(float(hyp_all[:, i].mean()), 5),
            "sd": round(float(hyp_all[:, i].std()), 5),
            "rhat": round(float(rhat_hyp[i]), 4),
            "ess": round(float(ess_hyp[i]), 1),
        }
    lam_summary: dict[str, Any] = {}
    for gi, pg in enumerate(prior_groups):
        if not pg.learn_lambda:
            continue
        vals = hyp_all[:, 8 + gi]
        lam_m = float(vals.mean())
        lam_summary[pg.name] = {
            "dim": int(pg.end - pg.start),
            "lambda_mean": round(lam_m, 2),
            "implied_sd": round(1.0 / math.sqrt(max(lam_m, 1e-6)), 5),
        }
    out["prior_group_precisions"] = lam_summary
    return out


def _load_clean_mbq_panel_v3(path: str = "/vol/data/mbq_scm_panel_v3.parquet"):
    import numpy as np
    import pandas as pd

    df = pd.read_parquet(path)
    df["period"] = pd.to_datetime(df["period"])
    df["on_day"] = pd.to_datetime(df["on_day"])
    bin_cols = [
        "in_unit_laundry",
        "in_bldg_laundry",
        "dishwasher",
        "central_ac",
        "hardwood",
        "fireplace",
        "private_outdoor",
        "balcony",
        "terrace",
        "private_garden",
        "private_roof",
        "patio",
        "has_view",
        "view_park",
        "view_water",
        "view_skyline",
        "view_city",
        "view_garden",
        "gut_renovated",
        "newly_renovated",
        "renovated",
        "duplex_triplex",
        "penthouse",
        "is_loft",
        "railroad",
        "basement_garden",
        "flex_convertible",
        "alcove",
        "high_ceilings",
        "exposed_brick",
        "no_fee_text",
        "broker_fee_text",
        "rent_stabilized_text",
        "income_restricted_text",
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
        "pet_allowed",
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
        "has_shared_arch_line",
        "is_oob_lot",
        "is_oou_within_bldg",
        "is_within_unit_future",
        "is_oot_2026",
        "is_oob_spatial_block",
    ]
    for c in bin_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0).astype(np.int8)
    return df


def _rw2_forecast_2026_offsets(
    phi_draws: np.ndarray,
    col_names: list[str],
    m_idx_test: np.ndarray,
    draw_idxs: np.ndarray,
    seed: int = 20261212,
) -> np.ndarray:
    """Exact Bayesian RW2 posterior predictive drift forecast for 2026 months (month_idx 144..155)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    M = len(draw_idxs)
    name_to_i = {nm: i for i, nm in enumerate(col_names)}
    # Last 18 training months before 2026: 2024-07..2025-12 (month_idx 126..143)
    m_2025_12 = name_to_i.get("month_2025_12")
    m_2025_06 = name_to_i.get("month_2025_06")
    m_2024_12 = name_to_i.get("month_2024_12")
    if m_2025_12 is None or m_2024_12 is None:
        return np.zeros((len(m_idx_test), M), dtype=np.float64)

    phi_sub = phi_draws[draw_idxs]
    # Annualized pre-2026 monthly drift combining 12-month trend & recent 6-month trend (damped)
    # Note: 2025-06 had the FARE Act step, so 2025-07..2025-12 slope avoids conflating the June jump!
    m_2025_07 = name_to_i.get("month_2025_07", m_2025_06)
    base_12 = phi_sub[:, m_2025_12]
    slope_recent = (phi_sub[:, m_2025_12] - phi_sub[:, m_2025_07]) / 5.0
    slope_yr = (phi_sub[:, m_2025_12] - phi_sub[:, m_2024_12]) / 12.0
    # Smooth blended monthly drift (prior damped toward 0.25%/mo long-run NYC trend)
    drift_m = 0.50 * slope_yr + 0.35 * slope_recent + 0.15 * 0.0025

    # Estimate RW2 innovation scale from 2023-2025 monthly second differences
    innov_vars = []
    for k in range(110, 142):
        nm0 = f"month_{2014 + k // 12}_{k % 12 + 1:02d}"
        nm1 = f"month_{2014 + (k + 1) // 12}_{(k + 1) % 12 + 1:02d}"
        nm2 = f"month_{2014 + (k + 2) // 12}_{(k + 2) % 12 + 1:02d}"
        if (
            nm0 in name_to_i
            and nm1 in name_to_i
            and nm2 in name_to_i
            and k not in (135, 136, 137)
        ):
            d2 = (
                phi_sub[:, name_to_i[nm2]]
                - 2.0 * phi_sub[:, name_to_i[nm1]]
                + phi_sub[:, name_to_i[nm0]]
            )
            innov_vars.append(float(np.mean(d2**2)))
    rw_sd = math.sqrt(max(float(np.median(innov_vars)) if innov_vars else 1e-5, 1e-6))

    # Forward simulate 12 monthly offsets (month_idx 144..155) per posterior draw
    # Zero out whatever noisy untrained column exists for month_2026_* by replacing it
    h_steps = np.clip(m_idx_test - 143, 0, 12)  # 1..12 for Jan..Dec 2026
    traj = np.zeros((13, M), dtype=np.float64)
    traj[0] = base_12
    vel = drift_m.copy()
    for h in range(1, 13):
        vel = 0.96 * vel + rng.normal(0.0, rw_sd, size=M)
        traj[h] = traj[h - 1] + vel

    # Subtract whatever the untrained month_2026_* column already contributed (since Z_test has 1 in month_2026_*)
    offsets = traj[h_steps]  # (N_test, M)
    for mo in range(1, 13):
        nm = f"month_2026_{mo:02d}"
        if nm in name_to_i:
            mask_mo = m_idx_test == (143 + mo)
            if mask_mo.any():
                offsets[mask_mo] -= phi_sub[:, name_to_i[nm]][None, :]
    return offsets


def _rw2_forecast_2026_offsets_clean(
    phi_draws: np.ndarray,
    col_names: list[str],
    m_idx_test: np.ndarray,
    draw_idxs: np.ndarray,
    seed: int = 20261213,
) -> np.ndarray:
    """Clean RW2 posterior predictive forecast for 2026 using posterior-mean second differences for rw_sd."""
    import numpy as np

    rng = np.random.default_rng(seed)
    M = len(draw_idxs)
    name_to_i = {nm: i for i, nm in enumerate(col_names)}
    m_2025_12 = name_to_i.get("month_2025_12")
    m_2025_06 = name_to_i.get("month_2025_06")
    m_2024_12 = name_to_i.get("month_2024_12")
    if m_2025_12 is None or m_2024_12 is None:
        return np.zeros((len(m_idx_test), M), dtype=np.float64)

    phi_sub = phi_draws[draw_idxs]
    phi_mean = phi_draws.mean(axis=0)
    m_2025_07 = name_to_i.get("month_2025_07", m_2025_06)
    base_12 = phi_sub[:, m_2025_12]
    slope_recent = (phi_sub[:, m_2025_12] - phi_sub[:, m_2025_07]) / 5.0
    slope_yr = (phi_sub[:, m_2025_12] - phi_sub[:, m_2024_12]) / 12.0
    drift_m = 0.50 * slope_yr + 0.35 * slope_recent + 0.15 * 0.0025

    innov_vars = []
    for k in range(110, 142):
        nm0 = f"month_{2014 + k // 12}_{k % 12 + 1:02d}"
        nm1 = f"month_{2014 + (k + 1) // 12}_{(k + 1) % 12 + 1:02d}"
        nm2 = f"month_{2014 + (k + 2) // 12}_{(k + 2) % 12 + 1:02d}"
        if (
            nm0 in name_to_i
            and nm1 in name_to_i
            and nm2 in name_to_i
            and k not in (135, 136, 137)
        ):
            d2 = float(
                phi_mean[name_to_i[nm2]]
                - 2.0 * phi_mean[name_to_i[nm1]]
                + phi_mean[name_to_i[nm0]]
            )
            innov_vars.append(d2 * d2)
    rw_sd = math.sqrt(max(float(np.median(innov_vars)) if innov_vars else 1e-5, 1e-6))

    h_steps = np.clip(m_idx_test - 143, 0, 12)
    traj = np.zeros((13, M), dtype=np.float64)
    traj[0] = base_12
    vel = drift_m.copy()
    for h in range(1, 13):
        vel = 0.96 * vel + rng.normal(0.0, rw_sd, size=M)
        traj[h] = traj[h - 1] + vel

    offsets = traj[h_steps]
    for mo in range(1, 13):
        nm = f"month_2026_{mo:02d}"
        if nm in name_to_i:
            mask_mo = m_idx_test == (143 + mo)
            if mask_mo.any():
                offsets[mask_mo] -= phi_sub[:, name_to_i[nm]][None, :]
    return offsets


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


@app.function(
    image=image, gpu="H100", cpu=8, memory=65536, timeout=5400, volumes={"/vol": vol}
)
def run_st_oos_gpu(
    variant: str,
    exp_name: str,
    n_chains: int = 2,
    n_warmup: int = 160,
    n_samples: int = 220,
) -> dict[str, Any]:
    """Fit ONE spatiotemporal variant on ONE holdout experiment (`expA`, `expB_oot2026`, `expC_spatial`)."""
    import numpy as np

    from models.spatiotemporal_gp.collapsed_bayes import compute_split_rhat_ess
    from models.spatiotemporal_gp.collapsed_bayes_3level import (
        Collapsed3LevelHierarchicalSCM,
        Sampler3LevelConfig,
    )
    from models.spatiotemporal_gp.spatiotemporal import (
        classify_landmass,
        evaluate_posterior_predictive_st,
        fit_barrier_spatiotemporal_kriging,
        fit_spatiotemporal_artifact,
        simulate_rw1_st_diffusion_2026,
        summarize_slice_metrics,
        transform_spatiotemporal_design,
    )

    t0 = time.time()
    print(f"[{variant} | {exp_name}] Loading mbq_scm_panel_v3.parquet...")
    df = _load_clean_mbq_panel_v3("/vol/data/mbq_scm_panel_v3.parquet")
    N = len(df)
    y_all = df["log_latest_net"].to_numpy(dtype=np.float64)
    b_all = df["bldg_idx"].to_numpy(dtype=np.int64)
    l_all = df["line_idx"].to_numpy(dtype=np.int64)
    u_all = df["unit_idx"].to_numpy(dtype=np.int64)
    xy_all = np.column_stack(
        [df["x_km"].to_numpy(dtype=np.float64), df["y_km"].to_numpy(dtype=np.float64)]
    )
    lm_all = classify_landmass(df["boro"].to_numpy(), df["neighbourhood"].to_numpy())
    yr_all = 2014.0 + df["day_since_2014"].to_numpy(dtype=np.float64) / 365.25
    mo_all = df["month"].to_numpy(dtype=np.int32)
    hood_all = df["neighbourhood"].to_numpy()
    sh_line = df["has_shared_arch_line"].to_numpy(dtype=np.float32)
    east_river_all = _compute_east_river_corridor_mask(df, radius_km=1.6)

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
        is_oot = False
    elif exp_name == "expB_oot2026":
        tr_mask = df["is_oot_2026"].to_numpy() == 0
        te_all = ~tr_mask
        seen_u = set(df.loc[tr_mask, "unit_idx"].unique())
        seen_b = set(df.loc[tr_mask, "bldg_idx"].unique())
        m_su = te_all & df["unit_idx"].isin(seen_u).to_numpy()
        m_sb = te_all & df["bldg_idx"].isin(seen_b).to_numpy() & (~m_su)
        m_ub = te_all & (~df["bldg_idx"].isin(seen_b).to_numpy())
        eval_masks = [
            ("all_2026", te_all),
            ("2026_seen_unit", m_su),
            ("2026_seen_bldg_new_unit", m_sb),
            ("2026_unseen_bldg", m_ub),
        ]
        is_oot = True
    elif exp_name == "expC_spatial":
        te_sp = df["is_oob_spatial_block"].to_numpy() == 1
        tr_mask = ~te_sp
        eval_masks = [("oob_spatial_block", te_sp)]
        is_oot = False
    else:
        raise ValueError(exp_name)

    art = fit_spatiotemporal_artifact(df, tr_mask, variant=variant)
    df_tr = df.loc[tr_mask]
    Z_tr, H_tr = transform_spatiotemporal_design(df_tr, art, is_training=True)
    P = Z_tr.shape[1]
    print(
        f"[{variant} | {exp_name}] Built Z_tr=({int(tr_mask.sum()):,} x {P}), max_t={art.max_time_knot} in {time.time() - t0:.1f}s"
    )

    n_chunks = 38 if P >= 2000 else 32 if P >= 1500 else 26
    scm = Collapsed3LevelHierarchicalSCM(
        Z_tr,
        y_all[tr_mask],
        H_tr,
        b_all[tr_mask],
        l_all[tr_mask],
        u_all[tr_mask],
        art.prior_groups,
        art.col_names,
        art.h_col_names,
        device="cuda",
    )
    orig_b_ids = scm.orig_bldg_ids.copy()
    orig_l_ids = scm.orig_line_ids.copy()
    orig_u_ids = scm.orig_unit_ids.copy()

    cfg = Sampler3LevelConfig(
        n_warmup=n_warmup, n_samples=n_samples, n_chunks=n_chunks, print_every=80
    )
    chains = [scm.fit_chain(cfg, chain_id=c) for c in range(n_chains)]

    phi_ch = np.stack([r["phi_draws"] for r in chains], axis=0)
    hyp_ch = np.stack([r["hyper_draws"] for r in chains], axis=0)
    rhat_phi, ess_phi = compute_split_rhat_ess(phi_ch)
    rhat_hyp, ess_hyp = compute_split_rhat_ess(hyp_ch[:, :, :8])

    phi_all = phi_ch.reshape(-1, P)
    gam_all = np.concatenate([r["gamma_draws"] for r in chains], axis=0)
    hyp_all = hyp_ch.reshape(-1, hyp_ch.shape[2])

    ab_m = np.mean([r["alpha_b_mean"] for r in chains], axis=0)
    ab_s = np.sqrt(
        np.mean([r["alpha_b_sd"] ** 2 for r in chains], axis=0)
        + np.var([r["alpha_b_mean"] for r in chains], axis=0)
    )
    al_m = np.mean([r["alpha_l_mean"] for r in chains], axis=0)
    al_s = np.sqrt(
        np.mean([r["alpha_l_sd"] ** 2 for r in chains], axis=0)
        + np.var([r["alpha_l_mean"] for r in chains], axis=0)
    )
    al_act = chains[0]["alpha_l_active"]
    au_m = np.mean([r["alpha_u_mean"] for r in chains], axis=0)
    au_s = np.sqrt(
        np.mean([r["alpha_u_sd"] ** 2 for r in chains], axis=0)
        + np.var([r["alpha_u_mean"] for r in chains], axis=0)
    )

    # Optional micro-ST residual kriging on training dynamic residuals (y - Z phi - alpha_b) for ST4
    k_mode = _kriging_mode_for_variant(variant)
    dyn_resid_tr = None
    if k_mode == "barrier_aniso_spatiotemporal":
        phi_mean = phi_all.mean(axis=0).astype(np.float32)
        b_map = {int(bid): i for i, bid in enumerate(orig_b_ids)}
        ab_tr_row = ab_m[[b_map[int(b)] for b in b_all[tr_mask]]]
        mu_tr = (Z_tr @ phi_mean).astype(np.float64)
        dyn_resid_tr = y_all[tr_mask] - mu_tr - ab_tr_row

    krig = fit_barrier_spatiotemporal_kriging(
        df_tr,
        orig_b_ids,
        ab_m,
        ab_s,
        mode=k_mode,
        dyn_resid_tr=dyn_resid_tr,
        sigma_obs=float(hyp_all[:, 0].mean()),
        tau_unit=float(hyp_all[:, 1].mean()),
    )

    del Z_tr, H_tr, scm, chains

    te_union = np.zeros(N, dtype=bool)
    for _, mm in eval_masks:
        te_union |= mm
    df_te_u = df.loc[te_union]
    Z_te_u, H_te_u = transform_spatiotemporal_design(df_te_u, art, is_training=False)
    u_pos_map = np.full(N, -1, dtype=np.int64)
    u_pos_map[te_union] = np.arange(int(te_union.sum()))

    draw_idxs = np.linspace(0, len(phi_all) - 1, min(180, len(phi_all)), dtype=int)

    oot_off_u = None
    oot_rw2_u = None
    st_diff_sd = 0.0
    if is_oot:
        use_clean_rw2 = (
            variant.startswith("GP") or variant == "ST5_hybrid_doubly_centered"
        )
        rw2_fn = (
            _rw2_forecast_2026_offsets_clean
            if use_clean_rw2
            else _rw2_forecast_2026_offsets
        )
        oot_rw2_u = rw2_fn(
            phi_all,
            art.col_names,
            df_te_u["month_idx"].to_numpy(dtype=np.int32),
            draw_idxs,
            seed=20261213,
        )
        st_diff_u = simulate_rw1_st_diffusion_2026(
            df_te_u, art, hyp_all, draw_idxs, seed=20261214
        )
        st_diff_sd = float(np.std(st_diff_u))
        oot_off_u = oot_rw2_u + st_diff_u
        print(
            f"  [{variant} | OOT-2026] Forward spatial GP diffusion SD on 2026 test: {st_diff_sd:.4f} (rw2_sd={float(np.std(oot_rw2_u)):.4f})"
        )

    results_with_krig: dict[str, Any] = {}
    results_no_krig: dict[str, Any] = {}
    results_no_st_diff: dict[str, Any] = {}
    surgical_slices: dict[str, Any] = {}

    for sp_nm, sp_m in eval_masks:
        rel = u_pos_map[sp_m]
        extra_off = oot_off_u[rel] if oot_off_u is not None else None
        strict_past = (sp_nm == "within_unit_future") or is_oot
        causal_cut = 2026.0 if is_oot else None

        ev_nk = evaluate_posterior_predictive_st(
            Z_te_u[rel],
            H_te_u[rel],
            y_all[sp_m],
            b_all[sp_m],
            l_all[sp_m],
            u_all[sp_m],
            xy_all[sp_m],
            lm_all[sp_m],
            yr_all[sp_m],
            phi_draws=phi_all,
            gamma_draws=gam_all,
            hyper_draws=hyp_all,
            alpha_b_mean=ab_m,
            alpha_b_sd=ab_s,
            alpha_l_mean=al_m,
            alpha_l_sd=al_s,
            alpha_l_active=al_act,
            alpha_u_mean=au_m,
            alpha_u_sd=au_s,
            orig_bldg_ids=orig_b_ids,
            orig_line_ids=orig_l_ids,
            orig_unit_ids=orig_u_ids,
            kriging_model=None,
            has_shared_line_test=sh_line[sp_m],
            extra_pred_offset_draws=extra_off,
            n_mc_draws=len(draw_idxs),
            seed=20261213,
            return_point_preds=False,
        )
        results_no_krig[sp_nm] = ev_nk

        ev_wk = evaluate_posterior_predictive_st(
            Z_te_u[rel],
            H_te_u[rel],
            y_all[sp_m],
            b_all[sp_m],
            l_all[sp_m],
            u_all[sp_m],
            xy_all[sp_m],
            lm_all[sp_m],
            yr_all[sp_m],
            phi_draws=phi_all,
            gamma_draws=gam_all,
            hyper_draws=hyp_all,
            alpha_b_mean=ab_m,
            alpha_b_sd=ab_s,
            alpha_l_mean=al_m,
            alpha_l_sd=al_s,
            alpha_l_active=al_act,
            alpha_u_mean=au_m,
            alpha_u_sd=au_s,
            orig_bldg_ids=orig_b_ids,
            orig_line_ids=orig_l_ids,
            orig_unit_ids=orig_u_ids,
            kriging_model=krig,
            has_shared_line_test=sh_line[sp_m],
            extra_pred_offset_draws=extra_off,
            causal_time_cutoff=causal_cut,
            strict_past_only=strict_past,
            n_mc_draws=len(draw_idxs),
            seed=20261213,
            return_point_preds=True,
        )
        results_with_krig[sp_nm] = _strip_private(ev_wk)
        if is_oot and oot_rw2_u is not None:
            ev_nd = evaluate_posterior_predictive_st(
                Z_te_u[rel],
                H_te_u[rel],
                y_all[sp_m],
                b_all[sp_m],
                l_all[sp_m],
                u_all[sp_m],
                xy_all[sp_m],
                lm_all[sp_m],
                yr_all[sp_m],
                phi_draws=phi_all,
                gamma_draws=gam_all,
                hyper_draws=hyp_all,
                alpha_b_mean=ab_m,
                alpha_b_sd=ab_s,
                alpha_l_mean=al_m,
                alpha_l_sd=al_s,
                alpha_l_active=al_act,
                alpha_u_mean=au_m,
                alpha_u_sd=au_s,
                orig_bldg_ids=orig_b_ids,
                orig_line_ids=orig_l_ids,
                orig_unit_ids=orig_u_ids,
                kriging_model=krig,
                has_shared_line_test=sh_line[sp_m],
                extra_pred_offset_draws=oot_rw2_u[rel],
                causal_time_cutoff=causal_cut,
                strict_past_only=strict_past,
                n_mc_draws=len(draw_idxs),
                seed=20261213,
                return_point_preds=False,
            )
            results_no_st_diff[sp_nm] = ev_nd
        print(
            f"  [{variant} | {exp_name} | {sp_nm:22s}] "
            f"RMSE={ev_wk['rmse_log']:.4f} (noK={ev_nk['rmse_log']:.4f}) "
            f"MdAPE={ev_wk['mdape_pct']:.2f}% ELPD={ev_wk['elpd_mean']:+.4f} (noK={ev_nk['elpd_mean']:+.4f}) "
            f"Cov80={100 * ev_wk['cov80']:.1f}% Cov95={100 * ev_wk['cov95']:.1f}%"
        )

        # Surgical spatiotemporal diagnostic slices on flagship splits
        if sp_nm in (
            "oob_unseen_buildings",
            "within_unit_future",
            "all_2026",
            "2026_seen_unit",
            "oob_spatial_block",
        ):
            yt_s = y_all[sp_m]
            yh_s = ev_wk["_y_hat"]
            el_s = ev_wk["_elpd_vec"]
            c8_s = ev_wk["_cov80_vec"]
            c9_s = ev_wk["_cov95_vec"]
            lm_s = lm_all[sp_m]
            yr_s = yr_all[sp_m]
            mo_s = mo_all[sp_m]
            hd_s = hood_all[sp_m]
            er_s = east_river_all[sp_m]

            sl: dict[str, Any] = {
                "east_river_corridor": summarize_slice_metrics(
                    yt_s, yh_s, el_s, c8_s, c9_s, er_s
                ),
                "manhattan_island": summarize_slice_metrics(
                    yt_s, yh_s, el_s, c8_s, c9_s, lm_s == 0
                ),
                "bk_qn_landmass": summarize_slice_metrics(
                    yt_s, yh_s, el_s, c8_s, c9_s, lm_s == 1
                ),
                "roosevelt_island": summarize_slice_metrics(
                    yt_s, yh_s, el_s, c8_s, c9_s, lm_s == 2
                ),
            }
            is_sum_win = np.isin(mo_s, [6, 7, 8, 12, 1, 2])
            is_hi_seas = np.isin(hd_s, list(HIGH_SEAS_HOODS))
            is_lo_seas = np.isin(hd_s, list(LOW_SEAS_HOODS))
            sl["high_seas_hoods_sum_win"] = summarize_slice_metrics(
                yt_s, yh_s, el_s, c8_s, c9_s, is_hi_seas & is_sum_win
            )
            sl["low_seas_hoods_sum_win"] = summarize_slice_metrics(
                yt_s, yh_s, el_s, c8_s, c9_s, is_lo_seas & is_sum_win
            )

            if is_oot:
                for q_i, (m0, m1) in enumerate(
                    [(1, 3), (4, 6), (7, 9), (10, 12)], start=1
                ):
                    sl[f"2026_Q{q_i}"] = summarize_slice_metrics(
                        yt_s, yh_s, el_s, c8_s, c9_s, (mo_s >= m0) & (mo_s <= m1)
                    )
            else:
                for e_nm, y0, y1 in [
                    ("era_2014_2019", 2014.0, 2020.0),
                    ("era_2020_2021_covid", 2020.0, 2022.0),
                    ("era_2022_2023_rebound", 2022.0, 2024.0),
                    ("era_2024_2026_recent", 2024.0, 2027.5),
                ]:
                    sl[e_nm] = summarize_slice_metrics(
                        yt_s, yh_s, el_s, c8_s, c9_s, (yr_s >= y0) & (yr_s < y1)
                    )
            surgical_slices[sp_nm] = sl

    res = {
        "variant": variant,
        "exp_name": exp_name,
        "n_train": int(tr_mask.sum()),
        "n_params": int(P),
        "max_time_knot": float(art.max_time_knot),
        "oot_rw1_diffusion_sd": round(st_diff_sd, 5),
        "convergence": {
            "n_chains": n_chains,
            "n_warmup": n_warmup,
            "n_samples_per_chain": n_samples,
            "max_rhat_all_phi": round(float(np.max(rhat_phi)), 4),
            "p99_rhat_all_phi": round(float(np.quantile(rhat_phi, 0.99)), 4),
            "median_ess_phi": round(float(np.median(ess_phi)), 1),
            "min_ess_phi": round(float(np.min(ess_phi)), 1),
            "max_rhat_hyp8": round(float(np.max(rhat_hyp)), 4),
        },
        "hyperparameters": _extract_hyper_summary(
            hyp_all, rhat_hyp, ess_hyp, art.prior_groups
        ),
        "kriging": krig.summary_dict(),
        "metrics_with_kriging": results_with_krig,
        "metrics_no_kriging": results_no_krig,
        "metrics_no_st_diffusion": results_no_st_diff,
        "surgical_slices": surgical_slices,
        "wall_sec": round(time.time() - t0, 1),
    }
    out_p = Path(f"{OUT_ROOT}/oos_{variant}_{exp_name}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(f"[{variant} | {exp_name}] Saved {out_p} in {res['wall_sec']}s")
    return res


@app.function(
    image=image, gpu="H100", cpu=8, memory=65536, timeout=5400, volumes={"/vol": vol}
)
def run_st_full_chain_gpu(
    variant: str,
    chain_id: int,
    n_warmup: int = 250,
    n_samples: int = 400,
) -> dict[str, Any]:
    """Run ONE independent MCMC chain of the winning spatiotemporal model on ALL 2,722,210 rows."""
    import numpy as np

    from models.spatiotemporal_gp.collapsed_bayes_3level import (
        Collapsed3LevelHierarchicalSCM,
        Sampler3LevelConfig,
    )
    from models.spatiotemporal_gp.spatiotemporal import (
        fit_spatiotemporal_artifact,
        transform_spatiotemporal_design,
    )

    t0 = time.time()
    df = _load_clean_mbq_panel_v3("/vol/data/mbq_scm_panel_v3.parquet")
    all_mask = np.ones(len(df), dtype=bool)
    art = fit_spatiotemporal_artifact(df, all_mask, variant=variant)
    Z, H = transform_spatiotemporal_design(df, art, is_training=True)
    y = df["log_latest_net"].to_numpy(dtype=np.float64)
    b_idx = df["bldg_idx"].to_numpy(dtype=np.int64)
    l_idx = df["line_idx"].to_numpy(dtype=np.int64)
    u_idx = df["unit_idx"].to_numpy(dtype=np.int64)
    P = Z.shape[1]
    print(
        f"[Full {variant} Chain {chain_id}] Z=({len(df):,} x {P}) built in {time.time() - t0:.1f}s"
    )

    n_chunks = 38 if P >= 2000 else 32
    scm = Collapsed3LevelHierarchicalSCM(
        Z,
        y,
        H,
        b_idx,
        l_idx,
        u_idx,
        art.prior_groups,
        art.col_names,
        art.h_col_names,
        device="cuda",
    )
    cfg = Sampler3LevelConfig(
        n_warmup=n_warmup, n_samples=n_samples, n_chunks=n_chunks, print_every=50
    )
    res = scm.fit_chain(cfg, chain_id=chain_id)

    out_p = Path(f"{OUT_ROOT}/full_{variant}_chain_{chain_id}.npz")
    out_p.parent.mkdir(parents=True, exist_ok=True)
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
        col_names=np.array(art.col_names),
        n_active_lines=np.array([res["n_active_lines"]]),
    )
    vol.commit()
    wall = round(time.time() - t0, 1)
    print(f"[Full {variant} Chain {chain_id}] Saved {out_p} in {wall}s")
    return {"variant": variant, "chain_id": chain_id, "P": int(P), "wall_sec": wall}


@app.function(image=image, cpu=12, memory=65536, timeout=2400, volumes={"/vol": vol})
def aggregate_st_full_cpu(variant: str, n_chains: int = 4) -> dict[str, Any]:
    """Pool 4 full chains, verify Split-Rhat/ESS, compute Space-Time VD, and build 2D NYC ST Location Premium Atlas."""
    import numpy as np
    import pandas as pd

    from models.spatiotemporal_gp.collapsed_bayes import compute_split_rhat_ess
    from models.spatiotemporal_gp.spatiotemporal import (
        fit_barrier_spatiotemporal_kriging,
        fit_spatiotemporal_artifact,
        transform_spatiotemporal_design,
    )

    t0 = time.time()
    vol.reload()
    df = _load_clean_mbq_panel_v3("/vol/data/mbq_scm_panel_v3.parquet")
    df_bldgs = pd.read_parquet("/vol/data/mbq_buildings_enriched.parquet")
    all_mask = np.ones(len(df), dtype=bool)
    art = fit_spatiotemporal_artifact(df, all_mask, variant=variant)
    Z, H = transform_spatiotemporal_design(df, art, is_training=True)
    y = df["log_latest_net"].to_numpy(dtype=np.float64)
    b_idx = df["bldg_idx"].to_numpy(dtype=np.int64)
    l_idx = df["line_idx"].to_numpy(dtype=np.int64)
    u_idx = df["unit_idx"].to_numpy(dtype=np.int64)
    P = Z.shape[1]

    loaded = [
        np.load(f"{OUT_ROOT}/full_{variant}_chain_{c}.npz", allow_pickle=True)
        for c in range(n_chains)
    ]
    phi_ch = np.stack([z["phi_draws"].astype(np.float64) for z in loaded], axis=0)
    gam_ch = np.stack([z["gamma_draws"].astype(np.float64) for z in loaded], axis=0)
    hyp_ch = np.stack([z["hyper_draws"].astype(np.float64) for z in loaded], axis=0)

    rhat_phi, ess_phi = compute_split_rhat_ess(phi_ch)
    rhat_hyp, ess_hyp = compute_split_rhat_ess(hyp_ch[:, :, :8])
    rhat_gam, ess_gam = compute_split_rhat_ess(gam_ch)

    phi_all = phi_ch.reshape(-1, P)
    hyp_all = hyp_ch.reshape(-1, hyp_ch.shape[2])

    ab_m = np.mean([z["alpha_b_mean"].astype(np.float64) for z in loaded], axis=0)
    ab_s = np.sqrt(
        np.mean([z["alpha_b_sd"].astype(np.float64) ** 2 for z in loaded], axis=0)
        + np.var([z["alpha_b_mean"].astype(np.float64) for z in loaded], axis=0)
    )
    al_m = np.mean([z["alpha_l_mean"].astype(np.float64) for z in loaded], axis=0)
    au_m = np.mean([z["alpha_u_mean"].astype(np.float64) for z in loaded], axis=0)
    orig_b = loaded[0]["orig_bldg_ids"]
    orig_l = loaded[0]["orig_line_ids"]
    orig_u = loaded[0]["orig_unit_ids"]
    n_act_lines = int(loaded[0]["n_active_lines"][0])

    # 1. Exact Space-Time DAG Variance Decomposition
    phi_mean = phi_all.mean(axis=0).astype(np.float32)
    b_map = {int(bid): i for i, bid in enumerate(orig_b)}
    l_map = {int(lid): i for i, lid in enumerate(orig_l)}
    u_map = {int(uid): i for i, uid in enumerate(orig_u)}
    ab_row = ab_m[[b_map[int(b)] for b in b_idx]]
    al_row = al_m[[l_map[int(l)] for l in l_idx]]
    au_row = au_m[[u_map[int(u)] for u in u_idx]]
    mu_fixed = (Z @ phi_mean).astype(np.float64)
    eps_row = y - (mu_fixed + ab_row + al_row + au_row)

    layer_defs = [
        (
            "Citywide Macro Trend & Policy Breaks",
            lambda nm, g: (
                g
                in (
                    "core_macro_breaks",
                    "core_monthly_trend",
                    "core_bed_time",
                    "gp_seas_citywide",
                )
            ),
        ),
        (
            "Static Continuous Spatial GP (500-knot Matérn-3/2)",
            lambda nm, g: g.startswith("loc_sp_"),
        ),
        (
            "East River Landmass Mean Constants (2 cols)",
            lambda nm, g: g == "loc_landmass_mean",
        ),
        (
            "Static Discrete Neighborhood REs (190 Hoods)",
            lambda nm, g: g == "loc_neighborhood_re",
        ),
        (
            "Borough Main + Borough × Time Splines",
            lambda nm, g: g in ("loc_boro_main", "loc_boro_time"),
        ),
        (
            "Dynamic Macro-Fast ST-GP",
            lambda nm, g: (
                g
                in (
                    "gp_fast",
                    "st_fast_mn",
                    "st_fast_bkqn",
                    "st_sep_mn",
                    "st_sep_bkqn",
                    "st_legacy_3era_gp",
                )
            ),
        ),
        (
            "Dynamic Meso-Slow Gentrification ST-GP",
            lambda nm, g: g in ("gp_slow", "st_slow_mn", "st_slow_bkqn"),
        ),
        (
            "Discrete Neighborhood × Time Residual RW1",
            lambda nm, g: g == "st_hood_time_rw1",
        ),
        (
            "Spatially-Varying Seasonality GP (Matérn-3/2 × Fourier)",
            lambda nm, g: g.startswith("st_seas_") or g in ("gp_seas_h1", "gp_seas_h2"),
        ),
        ("Borough Baseline Seasonality", lambda nm, g: g == "loc_seasonality_boro"),
        (
            "Lean Physical Capital & Mundlak CRE Controls",
            lambda nm, g: g == "core_physical_and_mundlak",
        ),
    ]
    y_c = y - y.mean()
    var_y = float(np.var(y))
    vd_layers = []
    assigned = np.zeros(P, dtype=bool)
    for lbl, fn in layer_defs:
        idxs = [
            i
            for i, nm in enumerate(art.col_names)
            if (not assigned[i]) and fn(nm, art.col_groups[nm])
        ]
        assigned[idxs] = True
        comp = (
            (Z[:, idxs] @ phi_mean[idxs]).astype(np.float64)
            if idxs
            else np.zeros(len(df))
        )
        vd_layers.append(
            {
                "layer": lbl,
                "n_cols": len(idxs),
                "sd_log": round(float(np.std(comp)), 4),
                "variance_share_pct": round(
                    100.0 * float(np.mean((comp - comp.mean()) * y_c)) / var_y, 2
                ),
            }
        )
    for lbl, arr in [
        ("Unobserved Building Quality (alpha_b)", ab_row),
        ("Architectural Stack / Line Quality (alpha_l)", al_row),
        ("Unobserved Unit Quality (alpha_u)", au_row),
        ("Asking-Price & Search Friction (eps_i)", eps_row),
    ]:
        vd_layers.append(
            {
                "layer": lbl,
                "n_cols": 1,
                "sd_log": round(float(np.std(arr)), 4),
                "variance_share_pct": round(
                    100.0 * float(np.mean((arr - arr.mean()) * y_c)) / var_y, 2
                ),
            }
        )

    # Fit full barrier/aniso (+ micro-ST) kriging diagnostic on all 143k buildings
    k_mode = _kriging_mode_for_variant(variant)
    dyn_res_full = (
        (y - mu_fixed - ab_row) if k_mode == "barrier_aniso_spatiotemporal" else None
    )
    krig_full = fit_barrier_spatiotemporal_kriging(
        df,
        orig_b,
        ab_m,
        ab_s,
        mode=k_mode,
        dyn_resid_tr=dyn_res_full,
        sigma_obs=float(hyp_all[:, 0].mean()),
        tau_unit=float(hyp_all[:, 1].mean()),
    )

    del Z, H

    # 2. Extract 2D NYC Spatiotemporal Location Premium Atlas (2014..2026) with Posterior Uncertainty!
    # Build populated ~450m grid cells cleanly from mbq_buildings_enriched joined to hood_idx
    hood_to_idx = {nm: i for i, nm in enumerate(art.hood_names)}
    g = df_bldgs[
        ["x_km", "y_km", "latitude", "longitude", "boro", "neighbourhood"]
    ].copy()
    g["gx"] = np.round(g["x_km"] * 2.2) / 2.2
    g["gy"] = np.round(g["y_km"] * 2.2) / 2.2
    cells = g.groupby(["gx", "gy"], as_index=False).agg(
        lat=("latitude", "mean"),
        lon=("longitude", "mean"),
        n_bldgs=("boro", "size"),
        boro=("boro", lambda s: s.mode().iloc[0]),
        hood=("neighbourhood", lambda s: s.mode().iloc[0]),
    )
    cells = cells[cells["n_bldgs"] >= 5].reset_index(drop=True)
    cells["hood_idx"] = [hood_to_idx.get(h, 0) for h in cells["hood"]]

    # Helper: construct minimal template DataFrame for evaluating exact location-premium columns via transform_spatiotemporal_design
    template_row = df.iloc[[0]].copy()

    def _eval_location_surface_draws(
        pts_df: pd.DataFrame,
        dates_yr: list[float],
        phi_draws_sub: np.ndarray,
        *,
        doy_val: int = 182,
    ) -> dict[str, np.ndarray]:
        """Evaluate exact static, dynamic, total, and seasonality location premiums across (pts x dates x draws)."""
        G = len(pts_df)
        T = len(dates_yr)
        rows_list = []
        for yr_f in dates_yr:
            sub = pd.concat([template_row] * G, ignore_index=True)
            sub["x_km"] = pts_df["x_km"].to_numpy(dtype=np.float32)
            sub["y_km"] = pts_df["y_km"].to_numpy(dtype=np.float32)
            sub["boro"] = pts_df["boro"].to_numpy()
            sub["neighbourhood"] = pts_df["hood"].to_numpy()
            sub["hood_idx"] = pts_df["hood_idx"].to_numpy(dtype=np.int64)
            sub["bldg_idx"] = -999999  # unseen sentinel -> neutral core
            sub["unit_idx"] = -999999
            day_s = (yr_f - 2014.0) * 365.25
            sub["day_since_2014"] = np.float32(day_s)
            dt_ts = pd.Timestamp("2014-01-01") + pd.Timedelta(days=int(round(day_s)))
            sub["on_day"] = dt_ts
            sub["period"] = dt_ts.to_period("M").to_timestamp()
            sub["year"] = int(dt_ts.year)
            sub["month_idx"] = int(
                np.clip((dt_ts.year - 2014) * 12 + (dt_ts.month - 1), 0, 155)
            )
            sub["doy"] = int(doy_val)
            rows_list.append(sub)
        df_eval = pd.concat(rows_list, ignore_index=True)
        Z_ev, _ = transform_spatiotemporal_design(df_eval, art, is_training=False)

        static_idxs = [
            i
            for i, nm in enumerate(art.col_names)
            if art.col_groups[nm]
            in ("loc_boro_main", "loc_landmass_mean", "loc_neighborhood_re")
            or art.col_groups[nm].startswith("loc_sp_")
        ]
        dyn_idxs = [
            i
            for i, nm in enumerate(art.col_names)
            if art.col_groups[nm]
            in (
                "loc_boro_time",
                "gp_fast",
                "gp_slow",
                "st_fast_mn",
                "st_fast_bkqn",
                "st_slow_mn",
                "st_slow_bkqn",
                "st_sep_mn",
                "st_sep_bkqn",
                "st_hood_time_rw1",
                "st_legacy_3era_gp",
            )
        ]
        seas_idxs = [
            i
            for i, nm in enumerate(art.col_names)
            if art.col_groups[nm]
            in ("loc_seasonality_boro", "gp_seas_citywide", "gp_seas_h1", "gp_seas_h2")
            or art.col_groups[nm].startswith("st_seas_")
        ]
        gp_stat_idxs = [
            i
            for i, nm in enumerate(art.col_names)
            if art.col_groups[nm].startswith("loc_sp_")
            or art.col_groups[nm] == "loc_landmass_mean"
        ]
        gp_fast_idxs = [
            i
            for i, nm in enumerate(art.col_names)
            if art.col_groups[nm]
            in (
                "gp_fast",
                "st_fast_mn",
                "st_fast_bkqn",
                "st_sep_mn",
                "st_sep_bkqn",
                "st_legacy_3era_gp",
            )
        ]
        gp_slow_idxs = [
            i
            for i, nm in enumerate(art.col_names)
            if art.col_groups[nm] in ("gp_slow", "st_slow_mn", "st_slow_bkqn")
        ]
        gp_seas_idxs = [
            i
            for i, nm in enumerate(art.col_names)
            if art.col_groups[nm].startswith("st_seas_")
            or art.col_groups[nm] in ("gp_seas_h1", "gp_seas_h2")
        ]

        # Project draws -> (T, G, S)
        S = len(phi_draws_sub)
        phi_s32 = phi_draws_sub.astype(np.float32)

        def _proj(idxs: list[int]) -> np.ndarray:
            if not idxs:
                return np.zeros((T, G, S), dtype=np.float64)
            return (
                (Z_ev[:, idxs] @ phi_s32[:, idxs].T).astype(np.float64).reshape(T, G, S)
            )

        return {
            "static": _proj(static_idxs),
            "dynamic": _proj(dyn_idxs),
            "season": _proj(seas_idxs),
            "gp_static": _proj(gp_stat_idxs),
            "gp_fast": _proj(gp_fast_idxs),
            "gp_slow": _proj(gp_slow_idxs),
            "gp_seas": _proj(gp_seas_idxs),
        }

    draw_idx_atlas = np.linspace(0, len(phi_all) - 1, 320, dtype=int)
    phi_sub = phi_all[draw_idx_atlas]

    # Atlas dates: mid-years 2015.5, 2019.5, 2020.8 (COVID trough!), 2023.5, 2025.5, 2026.5
    atlas_dates = [2015.5, 2019.5, 2020.8, 2023.5, 2025.5, 2026.5]
    pts_cells = cells.rename(columns={"gx": "x_km", "gy": "y_km"})[
        ["x_km", "y_km", "boro", "hood", "hood_idx"]
    ]
    res_cells = _eval_location_surface_draws(
        pts_cells, atlas_dates, phi_sub, doy_val=182
    )

    # Center each date's surface across cells (weighted by n_bldgs) so 0 = NYC building-weighted avg!
    w_cell = cells["n_bldgs"].to_numpy(dtype=np.float64)
    w_cell = w_cell / w_cell.sum()

    def _center_surface(arr: np.ndarray) -> np.ndarray:
        return arr - np.tensordot(w_cell, arr, axes=([0], [1]))[:, None, :]

    tot_c = _center_surface(res_cells["static"] + res_cells["dynamic"])  # (T, G, S)
    gp_stat_c = _center_surface(
        res_cells["gp_static"]
    )  # pure continuous static Matérn-3/2 GP
    gp_fast_c = _center_surface(
        res_cells["gp_fast"]
    )  # pure continuous macro-fast ST-GP
    gp_slow_c = _center_surface(res_cells["gp_slow"])  # pure continuous meso-slow ST-GP
    gp_st_c = gp_fast_c + gp_slow_c  # pure continuous dynamic ST-GP!
    gp_tot_c = _center_surface(
        res_cells["gp_static"] + res_cells["gp_fast"] + res_cells["gp_slow"]
    )

    # Seasonality amplitude: Summer (doy=200, mid-July) minus Winter (doy=15, mid-Jan), centered relative to NYC avg
    ev_sum = _eval_location_surface_draws(pts_cells, [2024.5], phi_sub, doy_val=200)
    ev_win = _eval_location_surface_draws(pts_cells, [2024.5], phi_sub, doy_val=15)
    seas_amp = ev_sum["season"][0] - ev_win["season"][0]  # (G, S)
    seas_amp_rel = seas_amp - np.tensordot(w_cell, seas_amp, axes=([0], [0]))[None, :]
    gp_seas_amp = ev_sum["gp_seas"][0] - ev_win["gp_seas"][0]
    gp_seas_rel = (
        gp_seas_amp - np.tensordot(w_cell, gp_seas_amp, axes=([0], [0]))[None, :]
    )

    # Regime shift contrasts with exact posterior mean, SD & Pr(Delta > 0)
    # indices: 0=2015.5, 1=2019.5, 2=2020.8, 3=2023.5, 4=2025.5, 5=2026.5
    def _shift_stats(d_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pct = (np.exp(d_arr) - 1.0) * 100.0
        return (
            np.round(pct.mean(axis=1), 2),
            np.round(pct.std(axis=1), 2),
            np.round((d_arr > 0).mean(axis=1), 3),
        )

    s_stat_m, s_stat_sd, _ = _shift_stats(
        tot_c[5]
    )  # 2026.5 relative total location premium vs NYC avg
    d_pre_m, d_pre_sd, d_pre_p = _shift_stats(tot_c[1] - tot_c[0])  # 2015 -> 2019
    d_cov_m, d_cov_sd, d_cov_p = _shift_stats(
        tot_c[2] - tot_c[1]
    )  # 2019 -> 2020.8 COVID shock
    d_wfh_m, d_wfh_sd, d_wfh_p = _shift_stats(
        tot_c[3] - tot_c[1]
    )  # 2019 -> 2023 post-COVID WFH
    d_ren_m, d_ren_sd, d_ren_p = _shift_stats(
        tot_c[5] - tot_c[3]
    )  # 2023 -> 2026 Prime-MN Renaissance
    d_dec_m, d_dec_sd, d_dec_p = _shift_stats(
        tot_c[5] - tot_c[0]
    )  # 2015 -> 2026 Full Decade
    seas_m, seas_sd, seas_p = _shift_stats(seas_amp_rel)

    # Pure continuous GP surface stats (ZERO discrete hood dummies / borough splines!)
    gp_s_m, gp_s_sd, _ = _shift_stats(gp_stat_c[5])
    gp_tot26_m, _, _ = _shift_stats(gp_tot_c[5])
    gp_cov_m, gp_cov_sd, gp_cov_p = _shift_stats(gp_st_c[2] - gp_st_c[1])
    gp_wfh_m, gp_wfh_sd, gp_wfh_p = _shift_stats(gp_st_c[3] - gp_st_c[1])
    gp_ren_m, gp_ren_sd, gp_ren_p = _shift_stats(gp_st_c[5] - gp_st_c[3])
    gp_dec_m, gp_dec_sd, gp_dec_p = _shift_stats(gp_st_c[5] - gp_st_c[0])
    gp_fast_cov_m, _, _ = _shift_stats(gp_fast_c[2] - gp_fast_c[1])
    gp_slow_dec_m, _, _ = _shift_stats(gp_slow_c[5] - gp_slow_c[0])
    gp_seas_m, gp_seas_sd, _ = _shift_stats(gp_seas_rel)

    atlas_records = []
    for i in range(len(cells)):
        atlas_records.append(
            {
                "lat": round(float(cells.loc[i, "lat"]), 5),
                "lon": round(float(cells.loc[i, "lon"]), 5),
                "boro": str(cells.loc[i, "boro"]),
                "hood": str(cells.loc[i, "hood"]),
                "n_bldgs": int(cells.loc[i, "n_bldgs"]),
                "prem_2026_pct": float(s_stat_m[i]),
                "prem_2026_sd": float(s_stat_sd[i]),
                "d_15_19_pct": float(d_pre_m[i]),
                "d_15_19_sd": float(d_pre_sd[i]),
                "d_15_19_p": float(d_pre_p[i]),
                "d_covid_pct": float(d_cov_m[i]),
                "d_covid_sd": float(d_cov_sd[i]),
                "d_covid_p": float(d_cov_p[i]),
                "d_19_23_pct": float(d_wfh_m[i]),
                "d_19_23_sd": float(d_wfh_sd[i]),
                "d_19_23_p": float(d_wfh_p[i]),
                "d_23_26_pct": float(d_ren_m[i]),
                "d_23_26_sd": float(d_ren_sd[i]),
                "d_23_26_p": float(d_ren_p[i]),
                "d_15_26_pct": float(d_dec_m[i]),
                "d_15_26_sd": float(d_dec_sd[i]),
                "d_15_26_p": float(d_dec_p[i]),
                "seas_rel_pct": float(seas_m[i]),
                "seas_rel_sd": float(seas_sd[i]),
                "seas_rel_p": float(seas_p[i]),
                "gp_stat_pct": float(gp_s_m[i]),
                "gp_stat_sd": float(gp_s_sd[i]),
                "gp_tot26_pct": float(gp_tot26_m[i]),
                "gp_d_covid_pct": float(gp_cov_m[i]),
                "gp_d_covid_sd": float(gp_cov_sd[i]),
                "gp_d_covid_p": float(gp_cov_p[i]),
                "gp_d_19_23_pct": float(gp_wfh_m[i]),
                "gp_d_19_23_sd": float(gp_wfh_sd[i]),
                "gp_d_19_23_p": float(gp_wfh_p[i]),
                "gp_d_23_26_pct": float(gp_ren_m[i]),
                "gp_d_23_26_sd": float(gp_ren_sd[i]),
                "gp_d_23_26_p": float(gp_ren_p[i]),
                "gp_d_15_26_pct": float(gp_dec_m[i]),
                "gp_d_15_26_sd": float(gp_dec_sd[i]),
                "gp_d_15_26_p": float(gp_dec_p[i]),
                "gp_fast_covid_pct": float(gp_fast_cov_m[i]),
                "gp_slow_dec_pct": float(gp_slow_dec_m[i]),
                "gp_seas_pct": float(gp_seas_m[i]),
                "gp_seas_sd": float(gp_seas_sd[i]),
            }
        )

    # 3. Extract Top Iconic Neighborhood Quarterly Spatiotemporal Trajectories (2014Q1..2026Q4 = 52 quarters!)
    q_dates = [2014.0 + 0.125 + 0.25 * q for q in range(52)]
    q_labels = [f"{2014 + q // 4}Q{q % 4 + 1}" for q in range(52)]
    hood_meds = df_bldgs.groupby("neighbourhood", as_index=False).agg(
        x_km=("x_km", "median"),
        y_km=("y_km", "median"),
        lat=("latitude", "median"),
        lon=("longitude", "median"),
        boro=("boro", lambda s: s.mode().iloc[0]),
        n_bldgs=("boro", "size"),
    )
    hood_pts = (
        hood_meds[hood_meds["neighbourhood"].isin(ICONIC_HOODS)]
        .copy()
        .reset_index(drop=True)
    )
    hood_pts = hood_pts.rename(columns={"neighbourhood": "hood"})
    hood_pts["hood_idx"] = [hood_to_idx.get(h, 0) for h in hood_pts["hood"]]

    res_hq = _eval_location_surface_draws(hood_pts, q_dates, phi_sub, doy_val=182)
    tot_hq = res_hq["static"] + res_hq["dynamic"]  # (52, H, S)
    gp_st_hq = res_hq["gp_fast"] + res_hq["gp_slow"]  # pure continuous ST-GP!
    gp_fast_hq = res_hq["gp_fast"]
    gp_slow_hq = res_hq["gp_slow"]

    # Approximate NYC building-weighted mean at q_dates using 250 sampled cells for exact zero-mean normalization
    samp_c = cells.sample(min(250, len(cells)), random_state=42).reset_index(drop=True)
    w_sc = samp_c["n_bldgs"].to_numpy(dtype=np.float64)
    w_sc = w_sc / w_sc.sum()
    pts_sc = samp_c.rename(columns={"gx": "x_km", "gy": "y_km"})[
        ["x_km", "y_km", "boro", "hood", "hood_idx"]
    ]
    res_sc = _eval_location_surface_draws(pts_sc, q_dates, phi_sub, doy_val=182)
    nyc_mean_q = np.tensordot(
        w_sc, res_sc["static"] + res_sc["dynamic"], axes=([0], [1])
    )  # (52, S)
    nyc_gp_fast_q = np.tensordot(w_sc, res_sc["gp_fast"], axes=([0], [1]))
    nyc_gp_slow_q = np.tensordot(w_sc, res_sc["gp_slow"], axes=([0], [1]))
    nyc_gp_st_q = nyc_gp_fast_q + nyc_gp_slow_q

    rel_hq = tot_hq - nyc_mean_q[:, None, :]
    rel_gp_st_hq = gp_st_hq - nyc_gp_st_q[:, None, :]
    rel_gp_fast_hq = gp_fast_hq - nyc_gp_fast_q[:, None, :]
    rel_gp_slow_hq = gp_slow_hq - nyc_gp_slow_q[:, None, :]

    # Also compute seasonality excess for each iconic neighborhood
    hq_sum = _eval_location_surface_draws(hood_pts, [2024.5], phi_sub, doy_val=200)[
        "season"
    ][0]
    hq_win = _eval_location_surface_draws(hood_pts, [2024.5], phi_sub, doy_val=15)[
        "season"
    ][0]
    sc_sum = _eval_location_surface_draws(pts_sc, [2024.5], phi_sub, doy_val=200)[
        "season"
    ][0]
    sc_win = _eval_location_surface_draws(pts_sc, [2024.5], phi_sub, doy_val=15)[
        "season"
    ][0]
    hq_seas_rel = (hq_sum - hq_win) - np.tensordot(
        w_sc, sc_sum - sc_win, axes=([0], [0])
    )[None, :]

    hood_trajectories = []
    for hi in range(len(hood_pts)):
        rel_pct = (np.exp(rel_hq[:, hi, :]) - 1.0) * 100.0
        chg19_pct = (np.exp(rel_hq[:, hi, :] - rel_hq[20:21, hi, :]) - 1.0) * 100.0
        gp_chg19 = (
            np.exp(rel_gp_st_hq[:, hi, :] - rel_gp_st_hq[20:21, hi, :]) - 1.0
        ) * 100.0
        gp_f_chg19 = (
            np.exp(rel_gp_fast_hq[:, hi, :] - rel_gp_fast_hq[20:21, hi, :]) - 1.0
        ) * 100.0
        gp_s_chg19 = (
            np.exp(rel_gp_slow_hq[:, hi, :] - rel_gp_slow_hq[20:21, hi, :]) - 1.0
        ) * 100.0
        seas_pct = (np.exp(hq_seas_rel[hi]) - 1.0) * 100.0
        hood_trajectories.append(
            {
                "hood": str(hood_pts.loc[hi, "hood"]),
                "boro": str(hood_pts.loc[hi, "boro"]),
                "lat": round(float(hood_pts.loc[hi, "lat"]), 5),
                "lon": round(float(hood_pts.loc[hi, "lon"]), 5),
                "n_bldgs": int(hood_pts.loc[hi, "n_bldgs"]),
                "seas_rel_mean_pct": round(float(seas_pct.mean()), 2),
                "seas_rel_sd_pct": round(float(seas_pct.std()), 2),
                "rel_prem_mean_pct": [round(float(x), 2) for x in rel_pct.mean(axis=1)],
                "rel_prem_lo95_pct": [
                    round(float(x), 2) for x in np.quantile(rel_pct, 0.025, axis=1)
                ],
                "rel_prem_hi95_pct": [
                    round(float(x), 2) for x in np.quantile(rel_pct, 0.975, axis=1)
                ],
                "chg_vs_2019Q1_mean_pct": [
                    round(float(x), 2) for x in chg19_pct.mean(axis=1)
                ],
                "chg_vs_2019Q1_lo95_pct": [
                    round(float(x), 2) for x in np.quantile(chg19_pct, 0.025, axis=1)
                ],
                "chg_vs_2019Q1_hi95_pct": [
                    round(float(x), 2) for x in np.quantile(chg19_pct, 0.975, axis=1)
                ],
                "gp_st_chg19_mean_pct": [
                    round(float(x), 2) for x in gp_chg19.mean(axis=1)
                ],
                "gp_st_chg19_lo95_pct": [
                    round(float(x), 2) for x in np.quantile(gp_chg19, 0.025, axis=1)
                ],
                "gp_st_chg19_hi95_pct": [
                    round(float(x), 2) for x in np.quantile(gp_chg19, 0.975, axis=1)
                ],
                "gp_fast_chg19_mean_pct": [
                    round(float(x), 2) for x in gp_f_chg19.mean(axis=1)
                ],
                "gp_slow_chg19_mean_pct": [
                    round(float(x), 2) for x in gp_s_chg19.mean(axis=1)
                ],
            }
        )

    # 4. Continuous Space x Time Hovmoller Transects (pure continuous GP along NYC corridors!)
    hm_map = hood_meds.set_index("neighbourhood")

    def _build_transect(
        waypoints: list[str], boro_code: str, n_steps_per_seg: int = 4
    ) -> dict[str, Any]:
        valid_wp = [w for w in waypoints if w in hm_map.index]
        xs, ys, d_km, wp_pos = [], [], [], []
        cum_d = 0.0
        for wi in range(len(valid_wp) - 1):
            x0, y0 = (
                float(hm_map.loc[valid_wp[wi], "x_km"]),
                float(hm_map.loc[valid_wp[wi], "y_km"]),
            )
            x1, y1 = (
                float(hm_map.loc[valid_wp[wi + 1], "x_km"]),
                float(hm_map.loc[valid_wp[wi + 1], "y_km"]),
            )
            seg_len = float(math.hypot(x1 - x0, y1 - y0))
            n_s = n_steps_per_seg if wi < len(valid_wp) - 2 else (n_steps_per_seg + 1)
            for si in range(n_s):
                frac = si / float(n_steps_per_seg)
                if si == 0:
                    wp_pos.append(
                        {"label": valid_wp[wi], "idx": len(xs), "km": round(cum_d, 2)}
                    )
                xs.append(x0 + frac * (x1 - x0))
                ys.append(y0 + frac * (y1 - y0))
                d_km.append(round(cum_d + frac * seg_len, 2))
            cum_d += seg_len
        wp_pos.append(
            {"label": valid_wp[-1], "idx": len(xs) - 1, "km": round(cum_d, 2)}
        )

        pts_t = pd.DataFrame(
            {
                "x_km": np.array(xs, dtype=np.float32),
                "y_km": np.array(ys, dtype=np.float32),
                "boro": [boro_code] * len(xs),
                "hood": [valid_wp[0]] * len(xs),
                "hood_idx": np.zeros(len(xs), dtype=np.int64),
            }
        )
        ev_t = _eval_location_surface_draws(pts_t, q_dates, phi_sub, doy_val=182)
        gp_st_t = (ev_t["gp_fast"] + ev_t["gp_slow"]) - nyc_gp_st_q[:, None, :]
        gp_st_rel19 = (np.exp(gp_st_t - gp_st_t[20:21, :, :]) - 1.0) * 100.0
        gp_stat_t = (
            np.exp(
                ev_t["gp_static"][0]
                - np.tensordot(w_cell, res_cells["gp_static"][0], axes=([0], [0]))[
                    None, :
                ]
            )
            - 1.0
        ) * 100.0
        return {
            "waypoints": wp_pos,
            "dist_km": d_km,
            "gp_static_mean_pct": [round(float(v), 2) for v in gp_stat_t.mean(axis=1)],
            "gp_st_chg19_grid_pct": [
                [round(float(v), 2) for v in row] for row in gp_st_rel19.mean(axis=2)
            ],  # (T=52, G)
            "gp_st_chg19_sd_grid_pct": [
                [round(float(v), 2) for v in row] for row in gp_st_rel19.std(axis=2)
            ],
        }

    transects = {
        "manhattan_spine": _build_transect(
            [
                "Financial District",
                "West Village",
                "Chelsea",
                "Midtown",
                "Upper East Side",
                "Central Harlem",
                "Washington Heights",
            ],
            boro_code="MN",
            n_steps_per_seg=4,
        ),
        "bk_qn_waterfront": _build_transect(
            [
                "Brooklyn Heights",
                "DUMBO",
                "Williamsburg",
                "Greenpoint",
                "Long Island City",
                "Astoria",
            ],
            boro_code="BK",
            n_steps_per_seg=4,
        ),
        "bk_gentrification_inland": _build_transect(
            ["Brooklyn Heights", "Fort Greene", "Bedford-Stuyvesant", "Bushwick"],
            boro_code="BK",
            n_steps_per_seg=6,
        ),
    }

    # Citywide monthly rent index posterior summary (2014-01..2026-12)
    month_series = []
    idx_map = {nm: i for i, nm in enumerate(art.col_names)}
    for m_i in range(156):
        yr = 2014 + m_i // 12
        mo = m_i % 12 + 1
        nm = f"month_{yr}_{mo:02d}"
        if nm in idx_map:
            dr = phi_all[:, idx_map[nm]]
            month_series.append(
                {
                    "month": f"{yr}-{mo:02d}",
                    "mean_pct": round(float((np.exp(dr) - 1.0).mean() * 100.0), 2),
                    "lo95_pct": round(
                        float((np.exp(np.quantile(dr, 0.025)) - 1.0) * 100.0), 2
                    ),
                    "hi95_pct": round(
                        float((np.exp(np.quantile(dr, 0.975)) - 1.0) * 100.0), 2
                    ),
                }
            )
        else:
            month_series.append(
                {
                    "month": f"{yr}-{mo:02d}",
                    "mean_pct": 0.0,
                    "lo95_pct": 0.0,
                    "hi95_pct": 0.0,
                }
            )

    core_idxs = [
        i
        for i, nm in enumerate(art.col_names)
        if art.col_groups[nm] in ("core_macro_breaks", "core_physical_and_mundlak")
    ]
    st_idxs = [
        i
        for i, nm in enumerate(art.col_names)
        if art.col_groups[nm].startswith(("st_", "loc_", "gp_"))
    ]

    out = {
        "variant": variant,
        "n_obs": int(len(df)),
        "n_bldgs": int(len(orig_b)),
        "n_active_arch_lines": n_act_lines,
        "n_units": int(len(orig_u)),
        "n_params_fixed_st": int(P),
        "total_hierarchical_params": int(P + len(orig_b) + n_act_lines + len(orig_u)),
        "convergence": {
            "n_chains": n_chains,
            "total_post_draws": int(len(phi_all)),
            "max_rhat_all_phi": round(float(np.max(rhat_phi)), 4),
            "p99_rhat_all_phi": round(float(np.quantile(rhat_phi, 0.99)), 4),
            "max_rhat_core": round(float(np.max(rhat_phi[core_idxs])), 4),
            "max_rhat_st_loc": round(float(np.max(rhat_phi[st_idxs])), 4),
            "median_ess_all_phi": round(float(np.median(ess_phi)), 1),
            "min_ess_core": round(float(np.min(ess_phi[core_idxs])), 1),
            "max_rhat_hyp8": round(float(np.max(rhat_hyp)), 4),
            "max_rhat_gamma": round(float(np.max(rhat_gam)), 4),
            "min_ess_gamma": round(float(np.min(ess_gam)), 1),
        },
        "hyperparameters": _extract_hyper_summary(
            hyp_all, rhat_hyp, ess_hyp, art.prior_groups
        ),
        "kriging_full": krig_full.summary_dict(),
        "variance_decomposition": {
            "total_log_rent_sd": round(float(np.std(y)), 5),
            "r2_in_sample_fixed_plus_3level_re": round(
                float(1.0 - np.var(eps_row) / var_y), 5
            ),
            "r2_in_sample_fixed_only": round(
                float(1.0 - np.var(y - mu_fixed) / var_y), 5
            ),
            "layers": vd_layers,
        },
        "monthly_index": month_series,
        "atlas_cells": atlas_records,
        "quarter_labels": q_labels,
        "iconic_hood_trajectories": hood_trajectories,
        "transects": transects,
        "wall_sec": round(time.time() - t0, 1),
    }
    out_p = Path(f"{OUT_ROOT}/full_{variant}_summary_and_atlas.json")
    out_p.write_text(json.dumps(out, indent=2))
    vol.commit()
    print(
        f"[Full {variant} Agg] Done in {out['wall_sec']}s | P={P} | Fixed R²={100 * out['variance_decomposition']['r2_in_sample_fixed_only']:.2f}% | "
        f"max_rhat={out['convergence']['max_rhat_all_phi']:.4f} (p99={out['convergence']['p99_rhat_all_phi']:.4f}) | "
        f"median_ess={out['convergence']['median_ess_all_phi']:.0f} | atlas_cells={len(atlas_records)}"
    )
    return {
        "status": "ok",
        "variant": variant,
        "P": int(P),
        "convergence": out["convergence"],
        "variance_decomposition": out["variance_decomposition"],
        "kriging_full": out["kriging_full"],
        "wall_sec": out["wall_sec"],
    }


@app.local_entrypoint()
def main(
    stage: str = "ablation",
    variant: str = "ST3_nonsep_multiscale_seas",
    variants: str = "ST0_legacy_3era,ST1_barrier_aniso_static,ST2_separable_kronecker_rw1,ST3_nonsep_multiscale_seas,ST4_nonsep_hood_stkrig",
    exps: str = "expA,expB_oot2026,expC_spatial",
    n_chains: int = 4,
    n_warmup: int = 200,
    n_samples: int = 250,
) -> None:
    if stage == "ablation":
        v_list = [v.strip() for v in variants.split(",") if v.strip()]
        e_list = [e.strip() for e in exps.split(",") if e.strip()]
        print(
            f"Launching {len(v_list) * len(e_list)} PARALLEL H100 containers ({len(v_list)} variants x {len(e_list)} experiments)..."
        )
        futs = []
        for v in v_list:
            for e in e_list:
                futs.append((v, e, run_st_oos_gpu.spawn(v, e)))
        summary = []
        for v, e, f in futs:
            r = f.get()
            print(
                f"=== DONE {v} | {e} ({r['wall_sec']}s, P={r['n_params']}, p99_rhat={r['convergence']['p99_rhat_all_phi']}) ==="
            )
            summary.append(
                {
                    "variant": v,
                    "exp_name": e,
                    "n_params": r["n_params"],
                    "wall_sec": r["wall_sec"],
                    "convergence": r["convergence"],
                    "metrics_with_kriging": r["metrics_with_kriging"],
                    "metrics_no_kriging": r["metrics_no_kriging"],
                }
            )
        print(json.dumps(summary, indent=2))

    elif stage == "full_fit":
        print(
            f"Launching {n_chains} PARALLEL H100 chains ({n_warmup}w+{n_samples}s) for full 2.72M-row posterior fit of {variant}..."
        )
        f_chains = [
            run_st_full_chain_gpu.spawn(
                variant, c, n_warmup=n_warmup, n_samples=n_samples
            )
            for c in range(n_chains)
        ]
        meta = [f.get() for f in f_chains]
        print("=== All chains DONE ===", json.dumps(meta, indent=2))
        agg = aggregate_st_full_cpu.remote(variant, n_chains=n_chains)
        print("=== Full Aggregation & Atlas DONE ===", json.dumps(agg, indent=2))

    else:
        raise ValueError(f"Unknown stage: {stage}")
