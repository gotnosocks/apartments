"""Modal GPU/CPU orchestration for Iteration-3 Frontier 3-Level Structural Causal Model (M3).

Runs 5 modular, fault-isolated Modal jobs against `nyc-scm-v1-vol`:
  1. `run_sbc_3level`          (A100, ~35s): Exact dense-matrix algebraic proof (<1e-10) + 3-level SBC
  2. `run_frontier_m3_full`    (H100, ~25m): Full 2.72M MBQ 3-Level Collapsed SCM (Bldg->Line->Unit)
                                             + 3-Scale GP + CATEs + Study 9 Welfare/Seasonal Pricing
  3. `run_frontier_m3_oos`     (H100, ~25m): Strict 5-Split Zero-Leakage OOS Evaluation of M3
                                             (with NNGP Kriging & Line-Level ablations + M5 Hybrid)
  4. `run_frontier_studies`    (CPU,   ~4m): Studies 6–8 (Within-Line Floor, Front/Rear, Sunlight, Placebos, Oster)
  5. `run_dml_and_lgbm`        (CPU,  ~15m): 5-Fold Cross-Fitted LightGBM DML + 5-Split LightGBM Benchmark (M4)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "nyc-rent-scm-v3-frontier"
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
    )
    .add_local_python_source("scm_nyc")
)


def _load_clean_mbq_panel_v3(path: str = "/vol/data/mbq_scm_panel_v3.parquet"):
    import numpy as np
    import pandas as pd

    df = pd.read_parquet(path)
    df["period"] = pd.to_datetime(df["period"])
    df["on_day"] = pd.to_datetime(df["on_day"])
    bin_cols = [
        "in_unit_laundry", "in_bldg_laundry", "dishwasher", "central_ac",
        "hardwood", "fireplace", "private_outdoor", "balcony", "terrace",
        "private_garden", "private_roof", "patio", "has_view", "view_park",
        "view_water", "view_skyline", "view_city", "view_garden",
        "gut_renovated", "newly_renovated", "renovated", "duplex_triplex",
        "penthouse", "is_loft", "railroad", "basement_garden", "flex_convertible",
        "alcove", "high_ceilings", "exposed_brick", "no_fee_text", "broker_fee_text",
        "rent_stabilized_text", "income_restricted_text",
        "bldg_elevator", "bldg_doorman_full", "bldg_doorman_virtual", "bldg_concierge",
        "bldg_gym", "bldg_pool", "bldg_roof_deck", "bldg_shared_outdoor",
        "bldg_laundry", "bldg_live_in_super", "bldg_parking", "bldg_package_room",
        "bldg_bike_room", "statutory_rs_eligible", "in_historic_district",
        "is_individual_landmark", "pluto_flood_zone", "has_ground_retail",
        "major_park_front_50m", "any_park_front_50m", "on_through_truck_35m", "on_local_truck_35m",
        "exp_north", "exp_south", "exp_east", "exp_west", "exp_multi_corner", "has_exposure",
        "is_front_unit", "is_rear_unit", "pet_not_allowed", "pet_approval_req", "pet_allowed",
        "hvac_mini_split", "hvac_ptac", "hvac_room_ac", "doorman_part_time",
        "desc_furnished", "desc_short_term", "desc_utilities_incl",
        "desc_keyed_elevator", "desc_floor_through", "desc_corner_unit",
        "desc_walkin_closet", "desc_stainless_stone", "has_shared_arch_line",
        "is_oob_lot", "is_oou_within_bldg", "is_within_unit_future", "is_oot_2026", "is_oob_spatial_block",
    ]
    for c in bin_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0).astype(np.int8)
    return df


def _rw2_forecast_2026_offsets(
    phi_draws: "np.ndarray",
    col_names: list[str],
    m_idx_test: "np.ndarray",
    draw_idxs: "np.ndarray",
    seed: int = 20261212,
) -> "np.ndarray":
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
        if nm0 in name_to_i and nm1 in name_to_i and nm2 in name_to_i and k not in (135, 136, 137):
            d2 = phi_sub[:, name_to_i[nm2]] - 2.0 * phi_sub[:, name_to_i[nm1]] + phi_sub[:, name_to_i[nm0]]
            innov_vars.append(float(np.mean(d2 ** 2)))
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
            mask_mo = (m_idx_test == (143 + mo))
            if mask_mo.any():
                offsets[mask_mo] -= phi_sub[:, name_to_i[nm]][None, :]
    return offsets


@app.function(image=image, gpu="A100", timeout=600, volumes={"/vol": vol})
def run_sbc_3level() -> dict[str, Any]:
    from scm_nyc.models.sbc_3level import run_sbc_3level_verification

    t0 = time.time()
    res = run_sbc_3level_verification(device="cuda")
    res["wall_sec"] = round(time.time() - t0, 2)
    out_p = Path("/vol/outputs/sbc_3level_verification.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(f"SBC 3-Level PASSED={res['passed']} | max_rhat={res['max_rhat_causal']:.4f} | wall={res['wall_sec']}s")
    return res


@app.function(image=image, gpu="H100", cpu=12, memory=98304, timeout=7200, volumes={"/vol": vol})
def run_frontier_m3_full(n_chains: int = 4, n_warmup: int = 250, n_samples: int = 400) -> dict[str, Any]:
    """Fit full-dataset Iteration-3 Frontier 3-Level Collapsed SCM (M3) + CATEs + Study 9 Welfare."""
    import numpy as np
    import pandas as pd

    from scm_nyc.causal.frontier_studies import study_9_fare_welfare_and_seasonal_pricing
    from scm_nyc.models.collapsed_bayes import compute_split_rhat_ess
    from scm_nyc.models.collapsed_bayes_3level import (
        Collapsed3LevelHierarchicalSCM,
        Sampler3LevelConfig,
        fit_spatial_nngp_kriging,
    )
    from scm_nyc.models.design_v3 import fit_design_artifact_v3, transform_design_matrix_v3

    t0 = time.time()
    print("[M3 Full] Loading mbq_scm_panel_v3.parquet...")
    df = _load_clean_mbq_panel_v3()
    N = len(df)
    all_mask = np.ones(N, dtype=bool)

    print("[M3 Full] Building Iteration-3 Frontier Design Matrix Z & Strictly Pre-Treatment H...")
    art = fit_design_artifact_v3(df, all_mask, include_micro_spatial=True, include_cates=True)
    Z, H = transform_design_matrix_v3(df, art, is_training=True)
    y = df["log_latest_net"].to_numpy(dtype=np.float64)
    b_idx = df["bldg_idx"].to_numpy(dtype=np.int64)
    l_idx = df["line_idx"].to_numpy(dtype=np.int64)
    u_idx = df["unit_idx"].to_numpy(dtype=np.int64)
    print(f"[M3 Full] Design built: N={N:,}, P={Z.shape[1]}, Q={H.shape[1]} in {time.time()-t0:.1f}s")

    scm = Collapsed3LevelHierarchicalSCM(
        Z, y, H, b_idx, l_idx, u_idx, art.prior_groups, art.col_names, art.h_col_names, device="cuda"
    )
    print(
        f"[M3 Full] Hierarchy: B={scm.B:,} bldgs, L_active={scm.n_active_lines:,} shared lines "
        f"(total L={scm.L:,}), U={scm.U:,} units -> Total hierarchical params = {Z.shape[1] + scm.B + scm.n_active_lines + scm.U:,}"
    )

    cfg = Sampler3LevelConfig(n_warmup=n_warmup, n_samples=n_samples, n_chunks=32, print_every=50)
    chain_res = [scm.fit_chain(cfg, chain_id=c) for c in range(n_chains)]

    phi_chains = np.stack([r["phi_draws"] for r in chain_res], axis=0)
    gam_chains = np.stack([r["gamma_draws"] for r in chain_res], axis=0)
    hyp_chains = np.stack([r["hyper_draws"] for r in chain_res], axis=0)

    rhat_phi, ess_phi = compute_split_rhat_ess(phi_chains)
    rhat_hyp, ess_hyp = compute_split_rhat_ess(hyp_chains[:, :, :8])
    rhat_gam, ess_gam = compute_split_rhat_ess(gam_chains)

    phi_all = phi_chains.reshape(-1, Z.shape[1])
    gam_all = gam_chains.reshape(-1, H.shape[1] + 1)
    hyp_all = hyp_chains.reshape(-1, hyp_chains.shape[2])

    # Pool posterior means of building, line, and unit REs across chains
    ab_mean = np.mean([r["alpha_b_mean"] for r in chain_res], axis=0)
    ab_sd = np.sqrt(np.mean([r["alpha_b_sd"] ** 2 for r in chain_res], axis=0) + np.var([r["alpha_b_mean"] for r in chain_res], axis=0))
    al_mean = np.mean([r["alpha_l_mean"] for r in chain_res], axis=0)
    al_sd = np.sqrt(np.mean([r["alpha_l_sd"] ** 2 for r in chain_res], axis=0) + np.var([r["alpha_l_mean"] for r in chain_res], axis=0))
    au_mean = np.mean([r["alpha_u_mean"] for r in chain_res], axis=0)

    # Fit exact Spatial NNGP Kriging diagnostics on full posterior alpha_b
    b_xy_map = df[["bldg_idx", "x_km", "y_km"]].drop_duplicates("bldg_idx").set_index("bldg_idx")
    b_xy_ordered = b_xy_map.loc[scm.orig_bldg_ids][["x_km", "y_km"]].to_numpy(dtype=np.float64)
    krig_full = fit_spatial_nngp_kriging(b_xy_ordered, ab_mean, ab_sd, n_neighbors=20, n_tune_sample=15000)

    # Exact DAG-layer covariance variance decomposition (now explicitly showing Architectural Line & CATE layers!)
    phi_mean = phi_all.mean(axis=0).astype(np.float32)
    b_map = {int(bid): i for i, bid in enumerate(scm.orig_bldg_ids)}
    l_map = {int(lid): i for i, lid in enumerate(scm.orig_line_ids)}
    u_map = {int(uid): i for i, uid in enumerate(scm.orig_unit_ids)}
    ab_row = ab_mean[[b_map[int(b)] for b in b_idx]]
    al_row = al_mean[[l_map[int(l)] for l in l_idx]]
    au_row = au_mean[[u_map[int(u)] for u in u_idx]]
    mu_fixed = (Z @ phi_mean).astype(np.float64)
    r_star = mu_fixed + ab_row + al_row + au_row
    eps_row = y - r_star

    # Group columns into clean semantic DAG layers
    layer_defs = [
        ("Macro & Temporal (Trend, Season, Policy Breaks)", lambda nm, g: g in ("intercept_macro_breaks", "monthly_trend", "boro_bed_time", "seasonality")),
        ("Location & 3-Scale 2D Spatial Field (GP 2.5km/0.7km/0.25km + Hoods)", lambda nm, g: g in ("neighborhood_re", "spatial_gp_coarse", "spatial_gp_medium", "spatial_gp_micro") or nm.startswith("urban_")),
        ("Spatiotemporal WFH & Gentrification Drift GP", lambda nm, g: g == "spatiotemporal_drift_gp"),
        ("Building Capital, Amenities, Pet Policy & Regulation", lambda nm, g: nm.startswith("bldg_") or nm.startswith("reg_")),
        ("Unit Physical Capital (Beds, Baths, Sqft, Floor, Exposure, Front/Rear)", lambda nm, g: nm.startswith("unit_") or nm.startswith("floor_")),
        ("Time-Varying Upgrades, Finishes & Lease Regimes (Furnished/ST)", lambda nm, g: nm.startswith("tv_")),
        ("Hierarchical CATE Heterogeneity (Borough x Tier x Size x WFH)", lambda nm, g: g == "cate_heterogeneity"),
        ("Mundlak CRE Confounding Projections", lambda nm, g: nm.startswith("mundlak_")),
    ]
    y_c = y - y.mean()
    var_y = float(np.var(y))
    vd_layers = []
    assigned = np.zeros(Z.shape[1], dtype=bool)
    for lbl, fn in layer_defs:
        idxs = [i for i, nm in enumerate(art.col_names) if (not assigned[i]) and fn(nm, art.col_groups[nm])]
        assigned[idxs] = True
        comp = (Z[:, idxs] @ phi_mean[idxs]).astype(np.float64) if idxs else np.zeros(N)
        cov_cy = float(np.mean((comp - comp.mean()) * y_c))
        sd_c = float(np.std(comp))
        vd_layers.append({
            "layer": lbl,
            "n_cols": len(idxs),
            "sd_log": round(sd_c, 4),
            "sd_pct_spread": round(100.0 * (math.exp(sd_c) - 1.0), 2),
            "variance_share_pct": round(100.0 * cov_cy / var_y, 2),
        })
    for lbl, arr in [
        ("Unobserved Building Quality (α_b)", ab_row),
        ("Architectural Stack / Line Quality (α_ℓ)", al_row),
        ("Unobserved Unit Quality (α_u)", au_row),
        ("Asking-Price & Search Friction (ε_i)", eps_row),
    ]:
        cov_cy = float(np.mean((arr - arr.mean()) * y_c))
        sd_c = float(np.std(arr))
        vd_layers.append({
            "layer": lbl,
            "n_cols": 1,
            "sd_log": round(sd_c, 4),
            "sd_pct_spread": round(100.0 * (math.exp(sd_c) - 1.0), 2),
            "variance_share_pct": round(100.0 * cov_cy / var_y, 2),
        })

    # Parameter posterior summaries
    param_summary = {}
    for i, nm in enumerate(art.col_names):
        v = phi_all[:, i]
        param_summary[nm] = {
            "group": art.col_groups[nm],
            "mean": float(v.mean()),
            "sd": float(v.std()),
            "ci95_lo": float(np.quantile(v, 0.025)),
            "ci95_hi": float(np.quantile(v, 0.975)),
            "pct_mean": float((math.exp(float(v.mean())) - 1.0) * 100.0),
            "rhat": float(rhat_phi[i]),
            "ess": float(ess_phi[i]),
        }

    # Explicit CATE summary table combining main effect + CATE interaction draws!
    name_to_i = {nm: i for i, nm in enumerate(art.col_names)}

    def _lincomb(terms: list[tuple[str, float]]) -> dict[str, float]:
        s = np.zeros(len(phi_all), dtype=np.float64)
        for nm, w in terms:
            if nm in name_to_i:
                s += w * phi_all[:, name_to_i[nm]]
        return {
            "log_mean": float(s.mean()),
            "pct_mean": float((math.exp(float(s.mean())) - 1.0) * 100.0),
            "pct_ci95_lo": float((math.exp(float(np.quantile(s, 0.025))) - 1.0) * 100.0),
            "pct_ci95_hi": float((math.exp(float(np.quantile(s, 0.975))) - 1.0) * 100.0),
        }

    cate_profiles = {
        "in_unit_laundry_wb": {
            "MN_WalkUp_1BR_PreWFH": _lincomb([("tv_in_unit_laundry__within_bldg", 1.0)]),
            "MN_Elev_2BR_PostWFH": _lincomb([("tv_in_unit_laundry__within_bldg", 1.0), ("cate_wd__x_elev", 1.0), ("cate_wd__x_bed2p", 1.0), ("cate_wd__x_postwfh", 1.0)]),
            "BK_WalkUp_2BR_PostWFH": _lincomb([("tv_in_unit_laundry__within_bldg", 1.0), ("cate_wd__x_bk", 1.0), ("cate_wd__x_bed2p", 1.0), ("cate_wd__x_postwfh", 1.0)]),
            "QN_Elev_1BR_PostWFH": _lincomb([("tv_in_unit_laundry__within_bldg", 1.0), ("cate_wd__x_qn", 1.0), ("cate_wd__x_elev", 1.0), ("cate_wd__x_postwfh", 1.0)]),
        },
        "full_time_doorman": {
            "Manhattan_PreWFH": _lincomb([("bldg_doorman_full", 1.0)]),
            "Manhattan_PostWFH": _lincomb([("bldg_doorman_full", 1.0), ("cate_doorman__x_postwfh", 1.0)]),
            "Brooklyn_PostWFH": _lincomb([("bldg_doorman_full", 1.0), ("cate_doorman__x_bk", 1.0), ("cate_doorman__x_postwfh", 1.0)]),
            "Queens_PostWFH": _lincomb([("bldg_doorman_full", 1.0), ("cate_doorman__x_qn", 1.0), ("cate_doorman__x_postwfh", 1.0)]),
        },
        "private_terrace": {
            "Manhattan_PreWFH": _lincomb([("unit_terrace", 1.0)]),
            "Manhattan_PostWFH": _lincomb([("unit_terrace", 1.0), ("cate_terrace__x_postwfh", 1.0)]),
            "Brooklyn_PostWFH": _lincomb([("unit_terrace", 1.0), ("cate_terrace__x_bk", 1.0), ("cate_terrace__x_postwfh", 1.0)]),
            "Queens_PostWFH": _lincomb([("unit_terrace", 1.0), ("cate_terrace__x_qn", 1.0), ("cate_terrace__x_postwfh", 1.0)]),
        },
        "second_full_bath": {
            "Manhattan_WalkUp": _lincomb([("unit_full_bath_2", 1.0), ("unit_full_bath_2_x_bed2p", 1.0)]),
            "Manhattan_Elevator_PostWFH": _lincomb([("unit_full_bath_2", 1.0), ("unit_full_bath_2_x_bed2p", 1.0), ("cate_bath2__x_elev", 1.0), ("cate_bath2__x_postwfh", 1.0)]),
            "Brooklyn_WalkUp_PostWFH": _lincomb([("unit_full_bath_2", 1.0), ("unit_full_bath_2_x_bed2p", 1.0), ("cate_bath2__x_bk", 1.0), ("cate_bath2__x_postwfh", 1.0)]),
            "Queens_WalkUp_PostWFH": _lincomb([("unit_full_bath_2", 1.0), ("unit_full_bath_2_x_bed2p", 1.0), ("cate_bath2__x_qn", 1.0), ("cate_bath2__x_postwfh", 1.0)]),
        },
        "major_park_frontage_50m": {
            "Manhattan_PreWFH": _lincomb([("urban_major_park_front_50m", 1.0)]),
            "Manhattan_PostWFH": _lincomb([("urban_major_park_front_50m", 1.0), ("cate_park50m__x_postwfh", 1.0)]),
            "Brooklyn_PostWFH": _lincomb([("urban_major_park_front_50m", 1.0), ("cate_park50m__x_bk", 1.0), ("cate_park50m__x_postwfh", 1.0)]),
            "Queens_PostWFH": _lincomb([("urban_major_park_front_50m", 1.0), ("cate_park50m__x_qn", 1.0), ("cate_park50m__x_postwfh", 1.0)]),
        },
        "fare_act_fee_passthrough": {
            "Manhattan_WalkUp_1BR": _lincomb([("fare_act_x_fee_exposure", 1.0)]),
            "Manhattan_Elev_2BR": _lincomb([("fare_act_x_fee_exposure", 1.0), ("cate_fare__x_elev", 1.0), ("cate_fare__x_bed2p", 1.0)]),
            "Brooklyn_WalkUp_1BR": _lincomb([("fare_act_x_fee_exposure", 1.0), ("cate_fare__x_bk", 1.0)]),
            "Queens_WalkUp_1BR": _lincomb([("fare_act_x_fee_exposure", 1.0), ("cate_fare__x_qn", 1.0)]),
        },
        "gtfs_midtown_plus10m": {
            "Manhattan_PreWFH": _lincomb([("urban_gtfs_mid_20_40m", 1.0)]),
            "Manhattan_PostWFH": _lincomb([("urban_gtfs_mid_20_40m", 1.0), ("cate_gtfs_mid__x_postwfh", 1.0)]),
            "Brooklyn_PostWFH": _lincomb([("urban_gtfs_mid_20_40m", 1.0), ("cate_gtfs_mid__x_bk", 1.0), ("cate_gtfs_mid__x_postwfh", 1.0)]),
            "Queens_PostWFH": _lincomb([("urban_gtfs_mid_20_40m", 1.0), ("cate_gtfs_mid__x_qn", 1.0), ("cate_gtfs_mid__x_postwfh", 1.0)]),
        },
    }

    # Study 9: FARE Act Welfare + Seasonal Optimal Landlord Markup + Outlier Forensics using M3 R*!
    study9 = study_9_fare_welfare_and_seasonal_pricing(df, r_star)

    # Convergence diagnostics
    causal_idxs = [i for i, nm in enumerate(art.col_names) if art.col_groups[nm] in ("causal_structural_effects", "cate_heterogeneity")]
    hyp_names = ["sigma_0", "tau_u", "tau_l", "tau_b", "nu_eps", "nu_u", "nu_l", "nu_b"]
    hyp_summary = {
        nm: {
            "mean": float(hyp_all[:, i].mean()),
            "sd": float(hyp_all[:, i].std()),
            "ci95_lo": float(np.quantile(hyp_all[:, i], 0.025)),
            "ci95_hi": float(np.quantile(hyp_all[:, i], 0.975)),
            "rhat": float(rhat_hyp[i]),
            "ess": float(ess_hyp[i]),
        }
        for i, nm in enumerate(hyp_names)
    }
    het_names = ["gamma_0"] + art.h_col_names
    het_summary = {
        nm: {
            "mean": float(gam_all[:, i].mean()),
            "sd": float(gam_all[:, i].std()),
            "ci95_lo": float(np.quantile(gam_all[:, i], 0.025)),
            "ci95_hi": float(np.quantile(gam_all[:, i], 0.975)),
            "rhat": float(rhat_gam[i]),
            "ess": float(ess_gam[i]),
        }
        for i, nm in enumerate(het_names)
    }

    res = {
        "model": "M3_frontier_3level_scm",
        "n_obs": int(N),
        "n_bldgs": int(scm.B),
        "n_active_arch_lines": int(scm.n_active_lines),
        "n_units": int(scm.U),
        "n_params_fixed_spatial_cate": int(Z.shape[1]),
        "total_hierarchical_params": int(Z.shape[1] + scm.B + scm.n_active_lines + scm.U),
        "convergence": {
            "n_chains": n_chains,
            "n_warmup": n_warmup,
            "n_samples_per_chain": n_samples,
            "total_post_draws": int(n_chains * n_samples),
            "max_rhat_causal_and_cate": float(np.max(rhat_phi[causal_idxs])),
            "max_rhat_all_phi": float(np.max(rhat_phi)),
            "p99_rhat_all_phi": float(np.quantile(rhat_phi, 0.99)),
            "min_ess_causal": float(np.min(ess_phi[causal_idxs])),
            "median_ess_causal": float(np.median(ess_phi[causal_idxs])),
        },
        "hyperparameters": hyp_summary,
        "heteroskedasticity_pre_treatment": het_summary,
        "spatial_nngp_kriging_full": {
            "lengthscale_m": round(krig_full.lengthscale_km * 1000.0, 1),
            "sigma_sp": round(krig_full.sigma_sp, 4),
            "sigma_nug": round(krig_full.sigma_nug, 4),
            "lobo_rmse_before": round(krig_full.lobo_rmse_before, 4),
            "lobo_rmse_after": round(krig_full.lobo_rmse_after, 4),
            "lobo_spatial_r2_pct": round(100.0 * krig_full.lobo_r2, 2),
        },
        "variance_decomposition": {
            "total_log_rent_sd": float(np.std(y)),
            "r2_in_sample_fixed_plus_3level_re": float(1.0 - np.var(eps_row) / var_y),
            "r2_in_sample_fixed_only": float(1.0 - np.var(y - mu_fixed) / var_y),
            "layers": vd_layers,
        },
        "cate_profiles": cate_profiles,
        "study_9_welfare_and_pricing": study9,
        "parameters": param_summary,
        "wall_sec": round(time.time() - t0, 1),
    }

    out_json = Path("/vol/outputs/scm_M3_frontier_3level.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2))

    # Save posterior draws of causal + CATE parameters for local Pearlian counterfactual engine!
    keep_draw_cols = [i for i, nm in enumerate(art.col_names) if art.col_groups[nm] in ("intercept_macro_breaks", "causal_structural_effects", "cate_heterogeneity")]
    np.savez_compressed(
        "/vol/outputs/causal_draws_M3_frontier_3level.npz",
        col_names=np.array([art.col_names[i] for i in keep_draw_cols]),
        draws=phi_all[:, keep_draw_cols].astype(np.float32),
        hyper_draws=hyp_all[:, :8].astype(np.float32),
        gamma_draws=gam_all.astype(np.float32),
        h_col_names=np.array(het_names),
    )
    vol.commit()
    print(f"[M3 Full] Completed in {res['wall_sec']}s | max_rhat_causal={res['convergence']['max_rhat_causal_and_cate']:.4f} | tau_l={hyp_summary['tau_l']['mean']:.4f}")
    return {"status": "ok", "wall_sec": res["wall_sec"], "convergence": res["convergence"], "hyper": {k: round(v["mean"], 4) for k, v in hyp_summary.items()}}


@app.function(image=image, gpu="H100", cpu=12, memory=98304, timeout=7200, volumes={"/vol": vol})
def run_frontier_m3_oos(n_chains: int = 2, n_warmup: int = 200, n_samples: int = 250) -> dict[str, Any]:
    """Strict 5-Split Zero-Leakage Evaluation of M3 Frontier 3-Level SCM + Ablations + M5 Hybrid."""
    import lightgbm as lgb
    import numpy as np
    import pandas as pd

    from scm_nyc.causal.dml_and_ml_benchmark import _eval_point_metrics, _prepare_ml_frame
    from scm_nyc.models.collapsed_bayes_3level import (
        Collapsed3LevelHierarchicalSCM,
        Sampler3LevelConfig,
        evaluate_posterior_predictive_3level,
        fit_spatial_nngp_kriging,
        predict_spatial_nngp_kriging,
    )
    from scm_nyc.models.design_v3 import fit_design_artifact_v3, transform_design_matrix_v3

    t0 = time.time()
    df = _load_clean_mbq_panel_v3()
    y_all = df["log_latest_net"].to_numpy(dtype=np.float64)
    b_all = df["bldg_idx"].to_numpy(dtype=np.int64)
    l_all = df["line_idx"].to_numpy(dtype=np.int64)
    u_all = df["unit_idx"].to_numpy(dtype=np.int64)
    xy_all = np.column_stack([df["x_km"].to_numpy(dtype=np.float64), df["y_km"].to_numpy(dtype=np.float64)])
    sh_line_all = df["has_shared_arch_line"].to_numpy(dtype=np.float32)

    def _fit_m3_on_mask(tr_mask: np.ndarray, tag: str):
        print(f"  [{tag}] Fitting design_v3 & 3-level collapsed GPU SCM on N_train={int(tr_mask.sum()):,}...")
        art = fit_design_artifact_v3(df, tr_mask, include_micro_spatial=True, include_cates=True)
        df_tr = df.loc[tr_mask]
        Z_tr, H_tr = transform_design_matrix_v3(df_tr, art, is_training=True)
        scm = Collapsed3LevelHierarchicalSCM(
            Z_tr, y_all[tr_mask], H_tr, b_all[tr_mask], l_all[tr_mask], u_all[tr_mask],
            art.prior_groups, art.col_names, art.h_col_names, device="cuda"
        )
        cfg = Sampler3LevelConfig(n_warmup=n_warmup, n_samples=n_samples, n_chunks=32, print_every=100)
        chains = [scm.fit_chain(cfg, chain_id=c) for c in range(n_chains)]
        phi_d = np.concatenate([r["phi_draws"] for r in chains], axis=0)
        gam_d = np.concatenate([r["gamma_draws"] for r in chains], axis=0)
        hyp_d = np.concatenate([r["hyper_draws"] for r in chains], axis=0)
        ab_m = np.mean([r["alpha_b_mean"] for r in chains], axis=0)
        ab_s = np.sqrt(np.mean([r["alpha_b_sd"] ** 2 for r in chains], axis=0) + np.var([r["alpha_b_mean"] for r in chains], axis=0))
        al_m = np.mean([r["alpha_l_mean"] for r in chains], axis=0)
        al_s = np.sqrt(np.mean([r["alpha_l_sd"] ** 2 for r in chains], axis=0) + np.var([r["alpha_l_mean"] for r in chains], axis=0))
        al_act = chains[0]["alpha_l_active"]
        au_m = np.mean([r["alpha_u_mean"] for r in chains], axis=0)
        au_s = np.sqrt(np.mean([r["alpha_u_sd"] ** 2 for r in chains], axis=0) + np.var([r["alpha_u_mean"] for r in chains], axis=0))

        # Fit Exact Spatial NNGP Kriging STRICTLY on training buildings!
        b_xy_tr = df_tr[["bldg_idx", "x_km", "y_km"]].drop_duplicates("bldg_idx").set_index("bldg_idx")
        krig = fit_spatial_nngp_kriging(
            b_xy_tr.loc[scm.orig_bldg_ids][["x_km", "y_km"]].to_numpy(dtype=np.float64),
            ab_m, ab_s, n_neighbors=20, n_tune_sample=12000,
        )
        return {
            "art": art, "scm": scm, "phi": phi_d, "gam": gam_d, "hyp": hyp_d,
            "ab_m": ab_m, "ab_s": ab_s, "al_m": al_m, "al_s": al_s, "al_act": al_act,
            "au_m": au_m, "au_s": au_s, "krig": krig,
            "Z_tr": Z_tr,
        }

    def _eval_split(fit: dict, te_mask: np.ndarray, *, use_krig: bool = True, oot_2026: bool = False) -> tuple[dict[str, Any], np.ndarray]:
        df_te = df.loc[te_mask]
        Z_te, H_te = transform_design_matrix_v3(df_te, fit["art"], is_training=False)
        draw_idxs = np.linspace(0, len(fit["phi"]) - 1, min(180, len(fit["phi"])), dtype=int)
        extra_off = _rw2_forecast_2026_offsets(fit["phi"], fit["art"].col_names, df_te["month_idx"].to_numpy(dtype=np.int32), draw_idxs) if oot_2026 else None
        ev = evaluate_posterior_predictive_3level(
            Z_te, H_te, y_all[te_mask], b_all[te_mask], l_all[te_mask], u_all[te_mask],
            phi_draws=fit["phi"], gamma_draws=fit["gam"], hyper_draws=fit["hyp"],
            alpha_b_mean=fit["ab_m"], alpha_b_sd=fit["ab_s"],
            alpha_l_mean=fit["al_m"], alpha_l_sd=fit["al_s"], alpha_l_active=fit["al_act"],
            alpha_u_mean=fit["au_m"], alpha_u_sd=fit["au_s"],
            orig_bldg_ids=fit["scm"].orig_bldg_ids, orig_line_ids=fit["scm"].orig_line_ids, orig_unit_ids=fit["scm"].orig_unit_ids,
            xy_test=xy_all[te_mask], kriging_model=(fit["krig"] if use_krig else None),
            has_shared_line_test=sh_line_all[te_mask],
            n_mc_draws=len(draw_idxs), extra_pred_offset_draws=extra_off,
        )
        # Also compute exact point prediction vector for M5 Hybrid residual check!
        phi_m = fit["phi"].mean(axis=0).astype(np.float32)
        b_map = {int(bid): i for i, bid in enumerate(fit["scm"].orig_bldg_ids)}
        l_map = {int(lid): i for i, lid in enumerate(fit["scm"].orig_line_ids)}
        u_map = {int(uid): i for i, uid in enumerate(fit["scm"].orig_unit_ids)}
        bp = np.array([b_map.get(int(b), -1) for b in b_all[te_mask]])
        lp = np.array([l_map.get(int(l), -1) for l in l_all[te_mask]])
        up = np.array([u_map.get(int(u), -1) for u in u_all[te_mask]])
        ab_p = np.where(bp >= 0, fit["ab_m"][np.maximum(bp, 0)], 0.0)
        if use_krig and (bp < 0).any():
            um = bp < 0
            u_rows = np.where(um)[0]
            _, f_rel, ub_inv = np.unique(b_all[te_mask][um], return_index=True, return_inverse=True)
            km, _ = predict_spatial_nngp_kriging(fit["krig"], xy_all[te_mask][u_rows[f_rel]])
            ab_p[um] = km[ub_inv]
        al_p = np.where((lp >= 0) & fit["al_act"][np.maximum(lp, 0)], fit["al_m"][np.maximum(lp, 0)], 0.0)
        au_p = np.where(up >= 0, fit["au_m"][np.maximum(up, 0)], 0.0)
        off_m = extra_off.mean(axis=1) if extra_off is not None else 0.0
        yhat = (Z_te @ phi_m).astype(np.float64) + ab_p + al_p + au_p + off_m
        return ev, yhat

    results: dict[str, Any] = {"experiment_A_structural_splits": {}, "experiment_B_oot_2026": {}, "experiment_C_spatial_block": {}, "M5_hybrid_scm_plus_lgbm": {}}
    X_ml_full = _prepare_ml_frame(df).to_numpy(dtype=np.float32)

    # =========================================================================
    # EXPERIMENT A: Structural Splits (OOB, OOU [split by Seen Line vs Unseen Line!], Within-Unit Future)
    # =========================================================================
    m_oob = df["is_oob_lot"].to_numpy() == 1
    m_oou = df["is_oou_within_bldg"].to_numpy() == 1
    m_wuf = df["is_within_unit_future"].to_numpy() == 1
    tr_A = ~(m_oob | m_oou | m_wuf)
    fit_A = _fit_m3_on_mask(tr_A, "ExpA")

    ev_oob_krig, yhat_oob = _eval_split(fit_A, m_oob, use_krig=True)
    ev_oob_nokrig, _ = _eval_split(fit_A, m_oob, use_krig=False)
    ev_oou, yhat_oou = _eval_split(fit_A, m_oou, use_krig=True)
    ev_wuf, yhat_wuf = _eval_split(fit_A, m_wuf, use_krig=True)

    # Breakdown OOU by whether the unseen unit's architectural line was seen in training!
    l_seen_set = set(int(lid) for lid, act in zip(fit_A["scm"].orig_line_ids, fit_A["al_act"]) if act)
    oou_seen_line = m_oou & df["line_idx"].isin(l_seen_set).to_numpy()
    oou_unseen_line = m_oou & (~df["line_idx"].isin(l_seen_set).to_numpy())
    ev_oou_sl, _ = _eval_split(fit_A, oou_seen_line, use_krig=True)
    ev_oou_ul, _ = _eval_split(fit_A, oou_unseen_line, use_krig=True)

    results["experiment_A_structural_splits"] = {
        "M3_frontier_3level_with_kriging": {
            "oob_unseen_buildings": ev_oob_krig,
            "oou_within_building": ev_oou,
            "oou_seen_arch_line": ev_oou_sl,
            "oou_unseen_arch_line": ev_oou_ul,
            "within_unit_future": ev_wuf,
        },
        "M3_ablation_no_kriging": {
            "oob_unseen_buildings": ev_oob_nokrig,
        },
        "kriging_lobo_stats": {
            "lengthscale_m": round(fit_A["krig"].lengthscale_km * 1000.0, 1),
            "lobo_spatial_r2_pct": round(100.0 * fit_A["krig"].lobo_r2, 2),
        },
    }
    print(f"  [ExpA] M3+Krig OOB RMSE={ev_oob_krig['rmse_log']:.4f} (NoKrig={ev_oob_nokrig['rmse_log']:.4f}) MdAPE={ev_oob_krig['mdape_pct']:.2f}% ELPD={ev_oob_krig['elpd_mean']:+.4f} Cov95={100*ev_oob_krig['cov95']:.1f}%")
    print(f"  [ExpA] M3 OOU All RMSE={ev_oou['rmse_log']:.4f} MdAPE={ev_oou['mdape_pct']:.2f}% | SeenLine RMSE={ev_oou_sl['rmse_log']:.4f} MdAPE={ev_oou_sl['mdape_pct']:.2f}% vs UnseenLine RMSE={ev_oou_ul['rmse_log']:.4f} MdAPE={ev_oou_ul['mdape_pct']:.2f}%")
    print(f"  [ExpA] M3 WUF RMSE={ev_wuf['rmse_log']:.4f} MdAPE={ev_wuf['mdape_pct']:.2f}% ELPD={ev_wuf['elpd_mean']:+.4f}")

    # M5 Hybrid: Fit LightGBM strictly on FIXED-EFFECT training residuals (y - Z_tr @ phi_mean) -> tests nonlinear residual signal!
    print("  [M5 Hybrid] Fitting LightGBM on M3 structural fixed-effect training residuals...")
    phi_A_mean = fit_A["phi"].mean(axis=0).astype(np.float32)
    res_tr_A = y_all[tr_A] - (fit_A["Z_tr"] @ phi_A_mean).astype(np.float64)
    # Remove bldg+line+unit REs for within-bldg residual learner vs keep bldg REs for OOB residual learner!
    # Cleanest non-leaking M5: predict residual (y - Z @ phi_mean - krig_b) on OOB, and (y - Z @ phi_mean - alpha_b - alpha_l) on OOU!
    lgb_res_oob = lgb.LGBMRegressor(
        n_estimators=450, learning_rate=0.04, num_leaves=63, min_child_samples=100,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, n_jobs=-1, random_state=2026, verbose=-1,
    )
    lgb_res_oob.fit(X_ml_full[tr_A], res_tr_A)
    b_map_A = {int(bid): i for i, bid in enumerate(fit_A["scm"].orig_bldg_ids)}
    l_map_A = {int(lid): i for i, lid in enumerate(fit_A["scm"].orig_line_ids)}
    ab_tr_row = fit_A["ab_m"][[b_map_A[int(b)] for b in b_all[tr_A]]]
    al_tr_row = fit_A["al_m"][[l_map_A[int(l)] for l in l_all[tr_A]]]
    res_unit_tr = res_tr_A - ab_tr_row - al_tr_row
    lgb_unit_res = lgb.LGBMRegressor(
        n_estimators=350, learning_rate=0.04, num_leaves=63, min_child_samples=100,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, n_jobs=-1, random_state=2027, verbose=-1,
    )
    lgb_unit_res.fit(X_ml_full[tr_A], res_unit_tr)
    Z_oob_m5, _ = transform_design_matrix_v3(df.loc[m_oob], fit_A["art"], is_training=False)
    results["M5_hybrid_scm_plus_lgbm"]["oob_unseen_buildings"] = _eval_point_metrics(y_all[m_oob], yhat_oob + lgb_unit_res.predict(X_ml_full[m_oob]))
    results["M5_hybrid_scm_plus_lgbm"]["oob_pure_fixed_plus_lgbm_res"] = _eval_point_metrics(
        y_all[m_oob],
        (Z_oob_m5 @ phi_A_mean).astype(np.float64) + lgb_res_oob.predict(X_ml_full[m_oob]),
    )
    results["M5_hybrid_scm_plus_lgbm"]["oou_within_building"] = _eval_point_metrics(y_all[m_oou], yhat_oou + lgb_unit_res.predict(X_ml_full[m_oou]))
    results["M5_hybrid_scm_plus_lgbm"]["within_unit_future"] = _eval_point_metrics(y_all[m_wuf], yhat_wuf + lgb_unit_res.predict(X_ml_full[m_wuf]))
    print(f"  [M5 Hybrid] OOB={results['M5_hybrid_scm_plus_lgbm']['oob_unseen_buildings']['rmse_log']:.4f} (MdAPE={results['M5_hybrid_scm_plus_lgbm']['oob_unseen_buildings']['mdape_pct']:.2f}%) | OOU={results['M5_hybrid_scm_plus_lgbm']['oou_within_building']['rmse_log']:.4f} | WUF={results['M5_hybrid_scm_plus_lgbm']['within_unit_future']['rmse_log']:.4f}")
    del fit_A

    # =========================================================================
    # EXPERIMENT B: Out-of-Time 2026 Forecast (trained strictly <= 2025!)
    # =========================================================================
    tr_B = df["is_oot_2026"].to_numpy() == 0
    te_B = ~tr_B
    fit_B = _fit_m3_on_mask(tr_B, "ExpB_OOT2026")
    seen_u_B = set(int(u) for u in fit_B["scm"].orig_unit_ids)
    seen_b_B = set(int(b) for b in fit_B["scm"].orig_bldg_ids)
    m_26_su = te_B & df["unit_idx"].isin(seen_u_B).to_numpy()
    m_26_sb = te_B & df["bldg_idx"].isin(seen_b_B).to_numpy() & (~m_26_su)
    m_26_ub = te_B & (~df["bldg_idx"].isin(seen_b_B).to_numpy())
    results["experiment_B_oot_2026"]["M3_frontier_3level_with_kriging"] = {
        "all_2026": _eval_split(fit_B, te_B, use_krig=True, oot_2026=True)[0],
        "2026_seen_unit": _eval_split(fit_B, m_26_su, use_krig=True, oot_2026=True)[0],
        "2026_seen_bldg_new_unit": _eval_split(fit_B, m_26_sb, use_krig=True, oot_2026=True)[0],
        "2026_unseen_bldg": _eval_split(fit_B, m_26_ub, use_krig=True, oot_2026=True)[0],
    }
    e26 = results["experiment_B_oot_2026"]["M3_frontier_3level_with_kriging"]["all_2026"]
    print(f"  [ExpB OOT-2026] M3 All2026 RMSE={e26['rmse_log']:.4f} MdAPE={e26['mdape_pct']:.2f}% R²={e26['r2']:.4f} ELPD={e26['elpd_mean']:+.4f} Cov95={100*e26['cov95']:.1f}%")
    del fit_B

    # =========================================================================
    # EXPERIMENT C: Contiguous Spatial-Block Extrapolation (28 held-out 1.5km x 1.5km NYC tiles!)
    # =========================================================================
    te_C = df["is_oob_spatial_block"].to_numpy() == 1
    tr_C = ~te_C
    fit_C = _fit_m3_on_mask(tr_C, "ExpC_SpatialBlock")
    ev_sp_krig, _ = _eval_split(fit_C, te_C, use_krig=True)
    ev_sp_nokrig, _ = _eval_split(fit_C, te_C, use_krig=False)
    results["experiment_C_spatial_block"] = {
        "n_held_out_tiles": int(df.loc[te_C, "spatial_tile_id"].nunique()),
        "M3_frontier_3level_with_kriging": ev_sp_krig,
        "M3_ablation_no_kriging": ev_sp_nokrig,
    }
    print(f"  [ExpC SpatialBlock] M3+Krig RMSE={ev_sp_krig['rmse_log']:.4f} MdAPE={ev_sp_krig['mdape_pct']:.2f}% R²={ev_sp_krig['r2']:.4f} ELPD={ev_sp_krig['elpd_mean']:+.4f} Cov95={100*ev_sp_krig['cov95']:.1f}%")

    results["wall_sec"] = round(time.time() - t0, 1)
    out_p = Path("/vol/outputs/oos_frontier_v3.json")
    out_p.write_text(json.dumps(results, indent=2))
    vol.commit()
    return {"status": "ok", "wall_sec": results["wall_sec"], "summary": {
        "oob_rmse": ev_oob_krig["rmse_log"], "oob_mdape": ev_oob_krig["mdape_pct"],
        "oou_rmse": ev_oou["rmse_log"], "oou_mdape": ev_oou["mdape_pct"],
        "wuf_rmse": ev_wuf["rmse_log"], "wuf_mdape": ev_wuf["mdape_pct"],
        "oot26_rmse": e26["rmse_log"], "oot26_mdape": e26["mdape_pct"],
        "sp_block_rmse": ev_sp_krig["rmse_log"], "sp_block_mdape": ev_sp_krig["mdape_pct"],
    }}


@app.function(image=image, cpu=16, memory=65536, timeout=1800, volumes={"/vol": vol})
def run_frontier_studies() -> dict[str, Any]:
    """Run Studies 6, 7, 8 (Within-Line Floor, Front/Rear Noise, Sunlight, Placebos, Oster Bounds)."""
    from scm_nyc.causal.frontier_studies import run_all_frontier_studies

    t0 = time.time()
    df = _load_clean_mbq_panel_v3()
    res = run_all_frontier_studies(df, r_star=None)
    res["wall_sec"] = round(time.time() - t0, 1)
    out_p = Path("/vol/outputs/frontier_studies_v3.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(f"[Frontier Studies 6-8] Completed in {res['wall_sec']}s")
    return {"status": "ok", "wall_sec": res["wall_sec"]}


@app.function(image=image, cpu=32, memory=98304, timeout=3600, volumes={"/vol": vol})
def run_dml_and_lgbm() -> dict[str, Any]:
    """Run 5-Fold Cross-Fitted LightGBM DML Triangulation + 5-Split Competitive LightGBM Benchmark (M4)."""
    from scm_nyc.causal.dml_and_ml_benchmark import run_dml_triangulation, run_lightgbm_5split_benchmark

    t0 = time.time()
    df = _load_clean_mbq_panel_v3()
    print("[DML & LGBM] Part 1: Running 5-fold building-grouped cross-fitted LightGBM DML...")
    dml = run_dml_triangulation(df, n_subsample=450000)
    print("[DML & LGBM] Part 2: Running 5-split competitive LightGBM (Pure & TE) benchmark...")
    ml = run_lightgbm_5split_benchmark(df)
    res = {"dml_triangulation": dml, "lightgbm_5split_benchmark": ml, "wall_sec": round(time.time() - t0, 1)}
    out_p = Path("/vol/outputs/dml_and_lgbm_v3.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(f"[DML & LGBM] Completed in {res['wall_sec']}s")
    return {"status": "ok", "wall_sec": res["wall_sec"]}


@app.local_entrypoint()
def main(mode: str = "sbc") -> None:
    if mode == "sbc":
        out = run_sbc_3level.remote()
        print(json.dumps(out, indent=2))
    elif mode == "all":
        print("Launching 4 parallel Iteration-3 Frontier jobs on Modal (2x H100 + 2x CPU)...")
        f_full = run_frontier_m3_full.spawn()
        f_oos = run_frontier_m3_oos.spawn()
        f_stud = run_frontier_studies.spawn()
        f_dml = run_dml_and_lgbm.spawn()
        for name, fut in [("Studies 6-8 (CPU)", f_stud), ("DML + LGBM (CPU)", f_dml), ("M3 Full (H100)", f_full), ("M3 5-Split OOS (H100)", f_oos)]:
            res = fut.get()
            print(f"=== {name} DONE ===\n{json.dumps(res, indent=2)}")
    elif mode == "core3":
        print("Launching 3 parallel Iteration-3 Frontier jobs on Modal (2x H100 + 32-core CPU)...")
        f_full = run_frontier_m3_full.spawn()
        f_oos = run_frontier_m3_oos.spawn()
        f_dml = run_dml_and_lgbm.spawn()
        for name, fut in [("DML + LGBM (CPU)", f_dml), ("M3 Full (H100)", f_full), ("M3 5-Split OOS (H100)", f_oos)]:
            res = fut.get()
            print(f"=== {name} DONE ===\n{json.dumps(res, indent=2)}")
    elif mode == "studies":
        print(json.dumps(run_frontier_studies.remote(), indent=2))
    elif mode == "dml":
        print(json.dumps(run_dml_and_lgbm.remote(), indent=2))
    elif mode == "full":
        print(json.dumps(run_frontier_m3_full.remote(), indent=2))
    elif mode == "oos":
        print(json.dumps(run_frontier_m3_oos.remote(), indent=2))
    else:
        raise ValueError(f"Unknown mode: {mode}")
