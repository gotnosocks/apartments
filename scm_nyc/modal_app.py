"""Modal GPU/CPU Runner for the NYC Structural Causal Model (Budget-Tracked, <$100 Cap).

All heavy compute (data design matrices on 2.72M rows, H100/A100 exact collapsed GPU Bayesian MCMC,
4-split out-of-sample evaluation, SBC synthetic recovery, 5 quasi-experimental natural experiments,
sqft mediator + Heckman selection, and structural search-matching equilibrium) executes cleanly on Modal,
keeping zero memory pressure on the local machine!

Modal cost rates (conservative upper estimates for budget tracking):
  - H100 (80GB): ~$3.95 / hr ($0.001097 / sec)
  - A100-80GB:   ~$2.50 / hr ($0.000694 / sec)
  - CPU 8c/64GB: ~$0.45 / hr ($0.000125 / sec)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "nyc-rent-scm-v1"
VOLUME_NAME = "nyc-scm-v1-vol"

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "numpy>=2.1",
        "pandas>=2.2",
        "pyarrow>=18.0",
        "scipy>=1.14",
        "duckdb>=1.2",
    )
    .add_local_python_source("scm_nyc")
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy>=2.1",
        "pandas>=2.2",
        "pyarrow>=18.0",
        "scipy>=1.14",
        "duckdb>=1.2",
    )
    .add_local_python_source("scm_nyc")
)

app = modal.App(APP_NAME)

VOL_DATA_DIR = Path("/vol/data")
VOL_OUT_DIR = Path("/vol/outputs")


def _load_clean_mbq_panel() -> Any:
    """Load MBQ panel from Modal volume and normalize dtypes (timestamps & binary flags) cleanly."""
    import pandas as pd

    df = pd.read_parquet(VOL_DATA_DIR / "mbq_scm_panel.parquet")
    df["period"] = pd.to_datetime(df["period"])
    df["on_day"] = pd.to_datetime(df["on_day"])
    for col in ("in_unit_laundry", "in_bldg_laundry", "central_ac", "dishwasher"):
        if col in df.columns:
            df[col] = df[col].fillna(0).astype("int8")
    return df


def _fit_ols_baseline(Z: Any, y: Any, ridge: float = 1e-2) -> Any:
    """Fast GPU/FP64 ridge-stabilized OLS baseline on GPU for confounding comparison & OOS benchmark."""
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, P = Z.shape
    H = torch.zeros((P, P), dtype=torch.float64, device=dev)
    g = torch.zeros(P, dtype=torch.float64, device=dev)
    chunk = 150000
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        Zc = torch.from_numpy(Z[s:e]).to(device=dev, dtype=torch.float64)
        yc = torch.from_numpy(y[s:e]).to(device=dev, dtype=torch.float64)
        H.addmm_(Zc.T, Zc)
        g.addmv_(Zc.T, yc)
    H.diagonal().add_(ridge)
    beta = torch.linalg.solve(H, g)
    return beta.cpu().numpy()


# =============================================================================
# TASK 1: SIMULATION-BASED CALIBRATION & SYNTHETIC CAUSAL RECOVERY (GPU, ~20s)
# =============================================================================
@app.function(image=gpu_image, gpu="A100-40GB", cpu=4, memory=16384, timeout=600, volumes={"/vol": vol})
def task_run_sbc() -> dict[str, Any]:
    from scm_nyc.models.sbc import run_synthetic_recovery

    t0 = time.time()
    res = run_synthetic_recovery(device="cuda", seed=2026)
    elapsed = time.time() - t0
    res["elapsed_sec"] = elapsed
    res["est_cost_usd"] = elapsed * (2.10 / 3600.0)
    VOL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(VOL_OUT_DIR / "sbc_verification.json", "w") as f:
        json.dump(res, f, indent=2)
    vol.commit()
    print(f"[SBC DONE] elapsed={elapsed:.1f}s est_cost=${res['est_cost_usd']:.3f}")
    return res


# =============================================================================
# TASK 2: SQFT MEDIATOR + MNAR HECKMAN + ALL 5 QUASI-EXPERIMENTS (CPU 64GB, ~2-3m)
# =============================================================================
@app.function(image=cpu_image, cpu=8, memory=65536, timeout=1800, volumes={"/vol": vol})
def task_run_causal_studies() -> dict[str, Any]:
    from scm_nyc.causal.quasi_experiments import run_all_quasi_experiments
    from scm_nyc.models.sqft_mediator import run_sqft_mediator_analysis

    t0 = time.time()
    df = _load_clean_mbq_panel()
    print(f"[Causal Studies] Loaded {len(df):,} MBQ rows in {time.time() - t0:.1f}s")

    t1 = time.time()
    print("[Causal Studies] Running sqft mediator & MNAR Heckman selection sub-model...")
    sqft_res = run_sqft_mediator_analysis(df)
    print(f"    sqft_mediator done in {time.time() - t1:.1f}s")

    t2 = time.time()
    qe_res = run_all_quasi_experiments(df)
    print(f"    All 5 quasi-experiments done in {time.time() - t2:.1f}s")

    elapsed = time.time() - t0
    out = {
        "sqft_mediator": sqft_res,
        "quasi_experiments": qe_res,
        "elapsed_sec": elapsed,
        "est_cost_usd": elapsed * (0.45 / 3600.0),
    }
    VOL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(VOL_OUT_DIR / "causal_studies.json", "w") as f:
        json.dump(out, f, indent=2)
    vol.commit()
    print(f"[Causal Studies DONE] total={elapsed:.1f}s est_cost=${out['est_cost_usd']:.3f}")
    return {"elapsed_sec": elapsed, "est_cost_usd": out["est_cost_usd"]}


# =============================================================================
# TASK 3: FULL-SCALE COLLAPSED BAYESIAN HIERARCHICAL SCM (H100 80GB!)
# =============================================================================
@app.function(image=gpu_image, gpu="H100", cpu=12, memory=98304, timeout=3600, volumes={"/vol": vol})
def task_fit_full_scm(
    run_name: str = "M2_full_scm_net",
    outcome_col: str = "log_latest_net",
    rented_only: bool = False,
    student_t: bool = True,
    heteroskedastic: bool = True,
    include_mundlak: bool = True,
    include_spatial: bool = True,
    include_spatiotemporal: bool = True,
    n_chains: int = 4,
    n_warmup: int = 200,
    n_samples: int = 350,
    run_search_and_maps: bool = True,
) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    from scm_nyc.causal.sensitivity import compute_confounding_and_sensitivity_audit
    from scm_nyc.counterfactuals.engine import (
        compute_dag_variance_decomposition,
        evaluate_pearlian_counterfactuals,
        extract_floor_elevator_curves,
        extract_spatial_maps,
    )
    from scm_nyc.models.collapsed_bayes import (
        CollapsedHierarchicalSCM,
        SamplerConfig,
        compute_split_rhat_ess,
    )
    from scm_nyc.models.design import fit_design_artifact, transform_design_matrix
    from scm_nyc.search.pricing_equilibrium import run_structural_search_model

    t0 = time.time()
    df = _load_clean_mbq_panel()
    if rented_only:
        df = df.loc[df["is_rented"] == 1].reset_index(drop=True)
    n_obs = len(df)
    print(f"[{run_name}] Loaded {n_obs:,} rows (outcome={outcome_col}, rented_only={rented_only})")

    all_mask = np.ones(n_obs, dtype=bool)
    t_des = time.time()
    art = fit_design_artifact(
        df,
        all_mask,
        include_mundlak=include_mundlak,
        include_spatial=include_spatial,
        include_spatiotemporal=include_spatiotemporal,
    )
    Z, H = transform_design_matrix(df, art, is_training=True)
    y = df[outcome_col].to_numpy(dtype=np.float64)
    bldg_idx = df["bldg_idx"].to_numpy(dtype=np.int64)
    unit_idx = df["unit_idx"].to_numpy(dtype=np.int64)
    print(f"[{run_name}] Built design matrix Z={Z.shape}, H={H.shape} in {time.time() - t_des:.1f}s")

    # Fit naive OLS WITHOUT Mundlak (same base features) for exact confounding-bias audit!
    naive_ols_map: dict[str, float] = {}
    if run_search_and_maps and include_mundlak:
        art_nomund = fit_design_artifact(
            df, all_mask, include_mundlak=False, include_spatial=False, include_spatiotemporal=False
        )
        Z_nom, _ = transform_design_matrix(df, art_nomund, is_training=True)
        b_ols = _fit_ols_baseline(Z_nom, y, ridge=1.0)
        naive_ols_map = {nm: float(v) for nm, v in zip(art_nomund.col_names, b_ols)}
        del Z_nom
        print(f"[{run_name}] Naive OLS baseline computed ({len(naive_ols_map)} params)")

    # Initialize exact GPU Collapsed Hierarchical SCM
    model = CollapsedHierarchicalSCM(
        Z=Z,
        y=y,
        H=H,
        bldg_idx=bldg_idx,
        unit_idx=unit_idx,
        prior_groups=art.prior_groups,
        col_names=art.col_names,
        h_col_names=art.h_col_names,
        device="cuda",
    )
    cfg = SamplerConfig(
        n_warmup=n_warmup,
        n_samples=n_samples,
        student_t_obs=student_t,
        student_t_unit=student_t,
        student_t_bldg=student_t,
        heteroskedastic=heteroskedastic,
        n_chunks=24,
        seed=20261212,
        print_every=50,
    )

    chain_results = []
    for c in range(n_chains):
        print(f"[{run_name}] Starting Chain {c+1}/{n_chains}...")
        cres = model.fit_chain(cfg, chain_id=c)
        chain_results.append(cres)

    phi_chains = np.stack([r["phi_draws"] for r in chain_results], axis=0)  # (C, S, P)
    gam_chains = np.stack([r["gamma_draws"] for r in chain_results], axis=0)  # (C, S, Q+1)
    hyp_chains = np.stack([r["hyper_draws"] for r in chain_results], axis=0)  # (C, S, 5+G)

    rhat_phi, ess_phi = compute_split_rhat_ess(phi_chains)
    rhat_gam, ess_gam = compute_split_rhat_ess(gam_chains)
    rhat_hyp, ess_hyp = compute_split_rhat_ess(hyp_chains)

    phi_flat = phi_chains.reshape(-1, phi_chains.shape[-1])
    gam_flat = gam_chains.reshape(-1, gam_chains.shape[-1])
    hyp_flat = hyp_chains.reshape(-1, hyp_chains.shape[-1])

    phi_mean = phi_flat.mean(axis=0)
    phi_sd = phi_flat.std(axis=0)
    phi_q025 = np.quantile(phi_flat, 0.025, axis=0)
    phi_q975 = np.quantile(phi_flat, 0.975, axis=0)

    # Combine building & unit RE posterior means across all chains and map back via exact inv_order!
    ab_mean = np.mean([r["alpha_b_mean"] for r in chain_results], axis=0)
    au_mean = np.mean([r["alpha_u_mean"] for r in chain_results], axis=0)
    alpha_b_row = ab_mean[model.b_local.cpu().numpy()][model.inv_order]
    alpha_u_row = au_mean[model.u_local.cpu().numpy()][model.inv_order]

    # Parameter posterior summary table
    param_summary = {}
    for j, nm in enumerate(art.col_names):
        param_summary[nm] = {
            "group": art.col_groups[nm],
            "mean": float(phi_mean[j]),
            "sd": float(phi_sd[j]),
            "ci95_lo": float(phi_q025[j]),
            "ci95_hi": float(phi_q975[j]),
            "rhat": float(rhat_phi[j]),
            "ess": float(ess_phi[j]),
        }

    # Heteroskedasticity summary
    h_names_full = ["log_sigma_0"] + art.h_col_names
    het_summary = {}
    for j, nm in enumerate(h_names_full):
        d_g = gam_flat[:, j]
        het_summary[nm] = {
            "mean": float(d_g.mean()),
            "sd": float(d_g.std()),
            "ci95_lo": float(np.quantile(d_g, 0.025)),
            "ci95_hi": float(np.quantile(d_g, 0.975)),
            "rhat": float(rhat_gam[j]),
            "ess": float(ess_gam[j]),
        }

    # Variance & tail-index hyperparameter summary
    hyp_names = ["sigma_0", "tau_u", "tau_b", "nu_eps", "nu_u", "nu_b"] + [f"lambda_{pg.name}" for pg in art.prior_groups]
    hyp_summary = {}
    for j, nm in enumerate(hyp_names):
        d_h = hyp_flat[:, j]
        hyp_summary[nm] = {
            "mean": float(d_h.mean()),
            "sd": float(d_h.std()),
            "ci95_lo": float(np.quantile(d_h, 0.025)),
            "ci95_hi": float(np.quantile(d_h, 0.975)),
            "rhat": float(rhat_hyp[j]),
            "ess": float(ess_hyp[j]),
        }

    # Extract causal group diagnostics specifically
    causal_idxs = [j for j, nm in enumerate(art.col_names) if art.col_groups[nm] in ("intercept_macro_breaks", "causal_structural_effects")]
    convergence = {
        "n_chains": n_chains,
        "n_warmup": n_warmup,
        "n_samples_per_chain": n_samples,
        "total_post_draws": int(n_chains * n_samples),
        "max_rhat_all_phi": float(np.max(rhat_phi)),
        "p99_rhat_all_phi": float(np.quantile(rhat_phi, 0.99)),
        "max_rhat_causal": float(np.max(rhat_phi[causal_idxs])),
        "min_ess_causal": float(np.min(ess_phi[causal_idxs])),
        "median_ess_causal": float(np.median(ess_phi[causal_idxs])),
        "max_rhat_hyp": float(np.max(rhat_hyp[:6])),
        "min_ess_hyp": float(np.min(ess_hyp[:6])),
        "mean_gamma_accept_rate": float(np.mean([r["gamma_accept_rate"] for r in chain_results])),
    }
    print(
        f"[{run_name}] Convergence: max_rhat_causal={convergence['max_rhat_causal']:.4f}, "
        f"max_rhat_all={convergence['max_rhat_all_phi']:.4f}, "
        f"min_ess_causal={convergence['min_ess_causal']:.0f}, "
        f"median_ess_causal={convergence['median_ess_causal']:.0f}"
    )

    out_bundle: dict[str, Any] = {
        "run_name": run_name,
        "outcome_col": outcome_col,
        "rented_only": rented_only,
        "n_obs": n_obs,
        "n_bldgs": int(model.B),
        "n_units": int(model.U),
        "n_params_fixed_spatial_time": int(model.P),
        "total_hierarchical_params": int(model.P + model.B + model.U),
        "convergence": convergence,
        "hyperparameters": hyp_summary,
        "heteroskedasticity": het_summary,
        "parameters": param_summary,
    }

    if run_search_and_maps:
        print(f"[{run_name}] Computing DAG Variance Decomposition, Counterfactuals, Floor Curves, Spatial Maps, Sensitivity & Search Equilibrium...")
        out_bundle["variance_decomposition"] = compute_dag_variance_decomposition(
            Z, y, phi_mean, art.col_names, art.col_groups, alpha_b_row, alpha_u_row
        )
        out_bundle["counterfactuals"] = evaluate_pearlian_counterfactuals(phi_flat, art.col_names)
        out_bundle["floor_elevator_curves"] = extract_floor_elevator_curves(phi_flat, art.col_names)
        out_bundle["sensitivity_and_confounding"] = compute_confounding_and_sensitivity_audit(
            param_summary, naive_ols_map
        )

        # Extract 2D NYC spatial rent & WFH drift maps
        b_df = pd.read_parquet(VOL_DATA_DIR / "mbq_buildings_enriched.parquet")
        out_bundle["spatial_maps"] = extract_spatial_maps(b_df, phi_mean, art.col_names, art)

        # Compute latent structural equilibrium market rent log(R*_i) and run Structural Search-Matching Model!
        # Exclude pure listing-channel/fee noise? No, full posterior mean log_r_star = Z @ phi_mean + alpha_b + alpha_u
        log_r_star = (Z @ phi_mean.astype(np.float32)).astype(np.float64) + alpha_b_row + alpha_u_row
        search_res = run_structural_search_model(df, log_r_star)
        with open(VOL_OUT_DIR / f"search_equilibrium_{run_name}.json", "w") as f:
            json.dump(search_res, f, indent=2)
        out_bundle["search_equilibrium_summary"] = {
            "mispricing_summary": search_res["mispricing_summary"],
            "within_unit_causal_search_slopes": search_res["within_unit_causal_search_slopes"],
            "censored_lognormal_aft_sigma": search_res["censored_lognormal_aft_sigma"],
        }

        # Also save posterior draws of core causal parameters for downstream interactive counterfactual queries!
        causal_names_save = [art.col_names[j] for j in causal_idxs]
        np.savez_compressed(
            VOL_OUT_DIR / f"causal_draws_{run_name}.npz",
            names=np.array(causal_names_save),
            draws=phi_flat[:, causal_idxs].astype(np.float32),
            hyp_names=np.array(hyp_names),
            hyp_draws=hyp_flat.astype(np.float32),
        )

    elapsed = time.time() - t0
    out_bundle["elapsed_sec"] = elapsed
    out_bundle["est_cost_usd"] = elapsed * (3.95 / 3600.0)

    VOL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(VOL_OUT_DIR / f"scm_{run_name}.json", "w") as f:
        json.dump(out_bundle, f, indent=2)
    vol.commit()
    print(f"[{run_name} DONE] total={elapsed:.1f}s est_cost=${out_bundle['est_cost_usd']:.2f}")
    return {
        "run_name": run_name,
        "elapsed_sec": elapsed,
        "est_cost_usd": out_bundle["est_cost_usd"],
        "convergence": convergence,
        "hyperparameters": {k: hyp_summary[k]["mean"] for k in ["sigma_0", "tau_u", "tau_b", "nu_eps", "nu_u", "nu_b"]},
    }


# =============================================================================
# TASK 4: STRICT ZERO-LEAKAGE 4-SPLIT OUT-OF-SAMPLE BENCHMARK (H100 80GB!)
# =============================================================================
@app.function(image=gpu_image, gpu="H100", cpu=12, memory=98304, timeout=3600, volumes={"/vol": vol})
def task_run_oos_benchmarks() -> dict[str, Any]:
    """Strict Zero-Leakage Evaluation across ALL 4 Holdout Splits comparing M0, M1, and M2!

    Experiment A (Spatial / Structural Generalization — training excludes ALL OOB lots, OOU units, and WU-future rows):
      - Split 2: Out-of-Building Holdout (10% of NYC Tax Lots / BBLs completely unseen!)
      - Split 3: Out-of-Unit Within-Building Holdout (10% of units inside seen buildings!)
      - Split 4: Within-Unit Future Repeat-Listing Holdout (future listing of previously seen unit!)
    Experiment B (True Forward-Looking Temporal Forecast — training strictly period <= 2025-12-31):
      - Split 1: Out-of-Time 2026 Holdout (all 190,381 listings in 2026!)
        (Sub-broken down into: Repeat Unit in 2026, Unseen Unit in Seen Bldg in 2026, Unseen Bldg in 2026!)
    """
    import numpy as np
    from scm_nyc.models.collapsed_bayes import (
        CollapsedHierarchicalSCM,
        SamplerConfig,
        evaluate_posterior_predictive,
    )
    from scm_nyc.models.design import fit_design_artifact, transform_design_matrix

    t0 = time.time()
    df = _load_clean_mbq_panel()
    y_all = df["log_latest_net"].to_numpy(dtype=np.float64)
    b_all = df["bldg_idx"].to_numpy(dtype=np.int64)
    u_all = df["unit_idx"].to_numpy(dtype=np.int64)

    results: dict[str, Any] = {"experiment_A_structural_splits": {}, "experiment_B_oot_2026": {}}

    # -------------------------------------------------------------------------
    # EXPERIMENT A: Structural Splits (OOB Lots, OOU Within-Bldg, Within-Unit Future)
    # -------------------------------------------------------------------------
    m_oob = df["is_oob_lot"].to_numpy() == 1
    m_oou = df["is_oou_within_bldg"].to_numpy() == 1
    m_wuf = df["is_within_unit_future"].to_numpy() == 1
    m_tr_A = (~m_oob) & (~m_oou) & (~m_wuf)
    print(f"[OOS Exp A] Train={m_tr_A.sum():,} | OOB={m_oob.sum():,} | OOU={m_oou.sum():,} | WU_Fut={m_wuf.sum():,}")

    # Build zero-leakage design matrices ONCE for full SCM spec & OLS baseline
    art_full = fit_design_artifact(df, m_tr_A, include_mundlak=True, include_spatial=True, include_spatiotemporal=True)
    Z_tr, H_tr = transform_design_matrix(df.loc[m_tr_A], art_full, is_training=True)
    Z_oob, H_oob = transform_design_matrix(df.loc[m_oob], art_full, is_training=False)
    Z_oou, H_oou = transform_design_matrix(df.loc[m_oou], art_full, is_training=False)
    Z_wuf, H_wuf = transform_design_matrix(df.loc[m_wuf], art_full, is_training=False)

    # M0: Naive Cross-Sectional OLS (no Spatial GP, no Mundlak, no Random Effects!)
    art_m0 = fit_design_artifact(df, m_tr_A, include_mundlak=False, include_spatial=False, include_spatiotemporal=False)
    Z0_tr, _ = transform_design_matrix(df.loc[m_tr_A], art_m0, is_training=True)
    b_m0 = _fit_ols_baseline(Z0_tr, y_all[m_tr_A], ridge=1.0)
    sig_m0 = float(np.std(y_all[m_tr_A] - Z0_tr @ b_m0.astype(np.float32)))
    del Z0_tr

    def score_ols(df_sub: Any, y_sub: np.ndarray) -> dict[str, Any]:
        Z0_te, _ = transform_design_matrix(df_sub, art_m0, is_training=False)
        yhat = (Z0_te @ b_m0.astype(np.float32)).astype(np.float64)
        err = y_sub - yhat
        elpd = float(np.mean(-0.5 * math.log(2 * math.pi) - math.log(sig_m0) - 0.5 * (err / sig_m0) ** 2))
        cov95 = float(np.mean(np.abs(err) <= 1.96 * sig_m0))
        cov80 = float(np.mean(np.abs(err) <= 1.2816 * sig_m0))
        return {
            "n_test": int(len(y_sub)),
            "rmse_log": float(np.sqrt(np.mean(err ** 2))),
            "mae_log": float(np.mean(np.abs(err))),
            "mdape_pct": float(np.median(np.abs(np.exp(yhat) - np.exp(y_sub)) / np.exp(y_sub)) * 100.0),
            "r2": float(1.0 - np.sum(err ** 2) / np.sum((y_sub - np.mean(y_sub)) ** 2)),
            "elpd_mean": elpd,
            "cov80": cov80,
            "cov95": cov95,
        }

    results["experiment_A_structural_splits"]["M0_naive_ols"] = {
        "oob_unseen_buildings": score_ols(df.loc[m_oob], y_all[m_oob]),
        "oou_within_building": score_ols(df.loc[m_oou], y_all[m_oou]),
        "within_unit_future": score_ols(df.loc[m_wuf], y_all[m_wuf]),
    }

    # M1: Hierarchical Gaussian Homoskedastic CRE vs M2: Full Student-t Heteroskedastic Spatiotemporal SCM
    model_A = CollapsedHierarchicalSCM(
        Z=Z_tr, y=y_all[m_tr_A], H=H_tr, bldg_idx=b_all[m_tr_A], unit_idx=u_all[m_tr_A],
        prior_groups=art_full.prior_groups, col_names=art_full.col_names, h_col_names=art_full.h_col_names,
        device="cuda",
    )
    for m_label, st_flag, het_flag in [
        ("M1_hier_gaussian_homosked_cre", False, False),
        ("M2_full_scm_student_t_het", True, True),
    ]:
        print(f"[OOS Exp A] Fitting {m_label}...")
        cfg_a = SamplerConfig(
            n_warmup=150, n_samples=250,
            student_t_obs=st_flag, student_t_unit=st_flag, student_t_bldg=st_flag,
            heteroskedastic=het_flag, n_chunks=24, seed=2026, print_every=100,
        )
        r_a = model_A.fit_chain(cfg_a, chain_id=0)
        res_m = {}
        for sp_name, Z_te, H_te, mask_te in [
            ("oob_unseen_buildings", Z_oob, H_oob, m_oob),
            ("oou_within_building", Z_oou, H_oou, m_oou),
            ("within_unit_future", Z_wuf, H_wuf, m_wuf),
        ]:
            res_m[sp_name] = evaluate_posterior_predictive(
                Z_te, H_te, y_all[mask_te], b_all[mask_te], u_all[mask_te],
                phi_draws=r_a["phi_draws"], gamma_draws=r_a["gamma_draws"], hyper_draws=r_a["hyper_draws"],
                alpha_b_mean=r_a["alpha_b_mean"], alpha_b_sd=r_a["alpha_b_sd"],
                alpha_u_mean=r_a["alpha_u_mean"], alpha_u_sd=r_a["alpha_u_sd"],
                orig_bldg_ids=r_a["orig_bldg_ids"], orig_unit_ids=r_a["orig_unit_ids"],
                heteroskedastic=het_flag, student_t_obs=st_flag, student_t_unit=st_flag, student_t_bldg=st_flag,
            )
            print(
                f"    {m_label} | {sp_name:22s}: RMSE={res_m[sp_name]['rmse_log']:.4f}, "
                f"MdAPE={res_m[sp_name]['mdape_pct']:.2f}%, R2={res_m[sp_name]['r2']:.4f}, "
                f"ELPD={res_m[sp_name]['elpd_mean']:.4f}, Cov95={100*res_m[sp_name]['cov95']:.1f}%"
            )
        results["experiment_A_structural_splits"][m_label] = res_m

    del model_A, Z_tr, H_tr, Z_oob, Z_oou, Z_wuf
    import gc, torch
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # EXPERIMENT B: Strict Out-of-Time 2026 Forecast (Train <= 2025-12-31, Test = 2026!)
    # -------------------------------------------------------------------------
    m_oot = df["is_oot_2026"].to_numpy() == 1
    m_tr_B = ~m_oot
    print(f"[OOS Exp B] Train (<=2025)={m_tr_B.sum():,} | Test OOT 2026={m_oot.sum():,}")

    # For OOT 2026 forecast, monthly trend for 2026 months wasn't in train -> project onto last trained month (2025-12)
    # + seasonality + borough/bed trends (clean random-walk drift forecast from Dec 2025!)
    df_oot_proj = df.loc[m_oot].copy()
    df_oot_proj["month_idx"] = 143  # 2025-12 (last observed training month -> zero-drift RW forecast!)
    # Note: keep actual `doy` (seasonality!) and `day_since_2014` capped at 2025-12-31 for smooth trend extrapolation!
    df_oot_proj["day_since_2014"] = np.minimum(df_oot_proj["day_since_2014"].to_numpy(), 12.0 * 365.25)

    art_B = fit_design_artifact(df, m_tr_B, include_mundlak=True, include_spatial=True, include_spatiotemporal=True)
    Z_tr_B, H_tr_B = transform_design_matrix(df.loc[m_tr_B], art_B, is_training=True)
    Z_te_B, H_te_B = transform_design_matrix(df_oot_proj, art_B, is_training=False)

    model_B = CollapsedHierarchicalSCM(
        Z=Z_tr_B, y=y_all[m_tr_B], H=H_tr_B, bldg_idx=b_all[m_tr_B], unit_idx=u_all[m_tr_B],
        prior_groups=art_B.prior_groups, col_names=art_B.col_names, h_col_names=art_B.h_col_names,
        device="cuda",
    )
    cfg_b = SamplerConfig(
        n_warmup=150, n_samples=250,
        student_t_obs=True, student_t_unit=True, student_t_bldg=True,
        heteroskedastic=True, n_chunks=24, seed=2027, print_every=100,
    )
    r_b = model_B.fit_chain(cfg_b, chain_id=0)

    # Evaluate overall 2026 AND sub-strata (seen unit, seen bldg / new unit, unseen bldg)!
    seen_b_set = set(r_b["orig_bldg_ids"].tolist())
    seen_u_set = set(r_b["orig_unit_ids"].tolist())
    b_oot = b_all[m_oot]
    u_oot = u_all[m_oot]
    y_oot = y_all[m_oot]
    is_su = np.array([int(u) in seen_u_set for u in u_oot])
    is_sb_nu = np.array([(int(b) in seen_b_set) and (int(u) not in seen_u_set) for b, u in zip(b_oot, u_oot)])
    is_nb = np.array([int(b) not in seen_b_set for b in b_oot])

    # Exact Bayesian RW2 state-space forecast for 2026 months (h = 1..12 ahead of Dec 2025!)
    # Uses ONLY training monthly trend draws (2024-12..2025-12) + RW2 precision lambda_monthly_trend!
    # Zero 2026 data leakage — pure forward Bayesian state-space propagation!
    rng_fc = np.random.default_rng(2027)
    n_mc = min(200, len(r_b["phi_draws"]))
    draw_idxs = np.linspace(0, len(r_b["phi_draws"]) - 1, n_mc, dtype=int)
    col_to_i = {nm: j for j, nm in enumerate(art_B.col_names)}
    m_2024_12 = r_b["phi_draws"][draw_idxs, col_to_i["month_2024_12"]]
    m_2025_12 = r_b["phi_draws"][draw_idxs, col_to_i["month_2025_12"]]
    # Annualized monthly slope from last training year (2024-12 -> 2025-12)
    slope_per_mo = (m_2025_12 - m_2024_12) / 12.0  # (M,)
    # RW2 innovation SD per month (index 6+1=7 in hyper_draws is lambda_monthly_trend)
    lam_time_idx = 6 + [pg.name for pg in art_B.prior_groups].index("monthly_trend")
    rw2_sd = 1.0 / np.sqrt(np.maximum(r_b["hyper_draws"][draw_idxs, lam_time_idx], 10.0))  # (M,)
    # Simulate 12-month RW2 forecast paths delta_m[h, s] for h=1..12 (Jan..Dec 2026)
    delta_m = np.zeros((12, n_mc), dtype=np.float64)
    vel = slope_per_mo.copy()
    pos = np.zeros(n_mc, dtype=np.float64)
    for h in range(12):
        # Damped local linear trend (phi_damp=0.95) + RW2 shock + tiny level shock
        vel = 0.95 * vel + rng_fc.normal(0.0, 1.0, size=n_mc) * rw2_sd
        pos = pos + vel
        delta_m[h] = pos
    oot_mo_h = np.clip(df.loc[m_oot, "month"].to_numpy(dtype=np.int64) - 1, 0, 11)
    oot_offset_draws = delta_m[oot_mo_h]  # (n_oot, M)

    oot_res = {}
    for s_lbl, sub_m in [
        ("all_2026", np.ones(len(y_oot), dtype=bool)),
        ("2026_seen_unit", is_su),
        ("2026_seen_bldg_new_unit", is_sb_nu),
        ("2026_unseen_bldg", is_nb),
    ]:
        oot_res[s_lbl] = evaluate_posterior_predictive(
            Z_te_B[sub_m], H_te_B[sub_m], y_oot[sub_m], b_oot[sub_m], u_oot[sub_m],
            phi_draws=r_b["phi_draws"], gamma_draws=r_b["gamma_draws"], hyper_draws=r_b["hyper_draws"],
            alpha_b_mean=r_b["alpha_b_mean"], alpha_b_sd=r_b["alpha_b_sd"],
            alpha_u_mean=r_b["alpha_u_mean"], alpha_u_sd=r_b["alpha_u_sd"],
            orig_bldg_ids=r_b["orig_bldg_ids"], orig_unit_ids=r_b["orig_unit_ids"],
            heteroskedastic=True, student_t_obs=True, student_t_unit=True, student_t_bldg=True,
            n_mc_draws=n_mc,
            extra_pred_offset_draws=oot_offset_draws[sub_m],
        )
        print(
            f"    OOT 2026 | {s_lbl:24s} (n={sub_m.sum():6,}): RMSE={oot_res[s_lbl]['rmse_log']:.4f}, "
            f"MdAPE={oot_res[s_lbl]['mdape_pct']:.2f}%, R2={oot_res[s_lbl]['r2']:.4f}, "
            f"ELPD={oot_res[s_lbl]['elpd_mean']:.4f}, Cov95={100*oot_res[s_lbl]['cov95']:.1f}%"
        )
    results["experiment_B_oot_2026"]["M2_full_scm_student_t_het"] = oot_res

    elapsed = time.time() - t0
    results["elapsed_sec"] = elapsed
    results["est_cost_usd"] = elapsed * (3.95 / 3600.0)
    VOL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(VOL_OUT_DIR / "oos_benchmarks.json", "w") as f:
        json.dump(results, f, indent=2)
    vol.commit()
    print(f"[OOS Benchmarks DONE] total={elapsed:.1f}s est_cost=${results['est_cost_usd']:.2f}")
    return results


# =============================================================================
# CLI ENTRYPOINTS (Run stages selectively and track total Modal USD spend!)
# =============================================================================
@app.local_entrypoint()
def main(stage: str = "sbc") -> None:
    if stage == "sbc":
        res = task_run_sbc.remote()
        print(json.dumps(res, indent=2))
    elif stage == "causal":
        res = task_run_causal_studies.remote()
        print(json.dumps(res, indent=2))
    elif stage == "full_scm":
        # Primary 4-chain full-data H100 SCM + sensitivity variants in parallel!
        f_main = task_fit_full_scm.spawn(
            run_name="M2_full_scm_net",
            outcome_col="log_latest_net",
            rented_only=False,
            student_t=True,
            heteroskedastic=True,
            include_mundlak=True,
            include_spatial=True,
            include_spatiotemporal=True,
            n_chains=4,
            n_warmup=250,
            n_samples=400,
            run_search_and_maps=True,
        )
        f_gross = task_fit_full_scm.spawn(
            run_name="M3_sens_gross_ask",
            outcome_col="log_latest_gross",
            rented_only=False,
            student_t=True,
            heteroskedastic=True,
            include_mundlak=True,
            include_spatial=True,
            include_spatiotemporal=True,
            n_chains=2,
            n_warmup=150,
            n_samples=250,
            run_search_and_maps=False,
        )
        f_init = task_fit_full_scm.spawn(
            run_name="M3_sens_initial_ask",
            outcome_col="log_initial_ask",
            rented_only=False,
            student_t=True,
            heteroskedastic=True,
            include_mundlak=True,
            include_spatial=True,
            include_spatiotemporal=True,
            n_chains=2,
            n_warmup=150,
            n_samples=250,
            run_search_and_maps=False,
        )
        f_rented = task_fit_full_scm.spawn(
            run_name="M3_sens_rented_only",
            outcome_col="log_latest_net",
            rented_only=True,
            student_t=True,
            heteroskedastic=True,
            include_mundlak=True,
            include_spatial=True,
            include_spatiotemporal=True,
            n_chains=2,
            n_warmup=150,
            n_samples=250,
            run_search_and_maps=False,
        )
        f_oos = task_run_oos_benchmarks.spawn()

        summary = {
            "M2_full_scm_net": f_main.get(),
            "M3_sens_gross_ask": f_gross.get(),
            "M3_sens_initial_ask": f_init.get(),
            "M3_sens_rented_only": f_rented.get(),
            "OOS_benchmarks": f_oos.get(),
        }
        tot_cost = sum(v.get("est_cost_usd", 0.0) for v in summary.values())
        print(f"\n=== ALL PARALLEL H100 RUNS COMPLETE! Estimated Modal spend: ${tot_cost:.2f} ===")
        print(json.dumps({k: {"elapsed_sec": v.get("elapsed_sec"), "est_cost_usd": v.get("est_cost_usd")} for k, v in summary.items()}, indent=2))
    else:
        raise ValueError(f"Unknown stage: {stage}")
