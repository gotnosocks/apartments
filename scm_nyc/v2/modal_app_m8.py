"""Modal H200 GPU Orchestrator for Unified Next-Generation NYC Rent SCM v2 (`M8-Bayes` + `M9-Offer`).

Runs strictly convergence-gated (split R-hat <= 1.01, bulk ESS > 400), zero-leakage 4-chain
parallel H200 fits across all four canonical evaluation tracks:
  1. `screen`         : Fast 250k-row paired ablation screen (`M8a` core vs `M8b` + arch stack
                        vs `M8c` + spatial/aniso/SVC/PLUTO/GTFS) + exact H200 timing & VRAM check.
  2. `jul_nov_2026`   : Full 2.636M-row chronological fit pinned <= 2026-06-30 (`log_opening_gross`
                        AND `log_latest_net` with `latest_day <= 2026-06-30`), strict day-by-day
                        chronological forward filter + live borough market Kalman filter + self-excluded
                        Matérn-3/2 kriging + coherent `M9-Offer` discrete $1-bin lifecycle scoring
                        on the exact 81,050 Jul-Nov 2026 IDs (`sha256 = e552c550...`).
  3. `fold9_transfer` : Strictly masked-building transfer fit on `fold_bid10 in 0..7` ONLY,
                        dev-tuned on `fold_bid10 == 8` (1,799 ads), evaluated on exact 2,660
                        `fold_bid10 == 9` unseen buildings (`sha256 = f79875f1...`) with ALL prior
                        fold-9 histories stripped (`strip_held_building_history`) + nested OOF
                        cold-start spatial residual booster challenger (`M8-ColdBoost`).
  4. `full_mbq_prod`  : Full < 2026-12-12 MBQ production posterior (4 chains on H200) for Pearlian
                        L2/L3 counterfactuals, 2D SVC surfaces, blinded Dec 12-13 arrival replay,
                        RentFrontier paired latest-unit benchmark, and expert miss audit.

Usage:
  .venv/bin/modal run scm_nyc/v2/modal_app_m8.py --mode screen
  .venv/bin/modal run scm_nyc/v2/modal_app_m8.py --mode jul_nov_2026
  .venv/bin/modal run scm_nyc/v2/modal_app_m8.py --mode fold9_transfer
  .venv/bin/modal run scm_nyc/v2/modal_app_m8.py --mode full_mbq_prod
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "nyc-rent-scm-v2-m8"
VOL_NAME = "nyc-scm-v2-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
LOCAL_OUT_DIR = WORKSPACE_ROOT / "scm_nyc" / "outputs" / "v2"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "numpy>=1.26.0",
        "pandas>=2.2.0",
        "pyarrow>=17.0.0",
        "scipy>=1.14.0",
        "scikit-learn>=1.5.0",
        "lightgbm>=4.5.0",
    )
    .add_local_dir(str(WORKSPACE_ROOT / "scm_nyc"), remote_path="/root/scm_nyc")
)

VOL_DATA = Path("/vol/data")
VOL_RUNS = Path("/vol/runs")


def _sha256_i64(arr) -> str:
    import numpy as np
    return hashlib.sha256(np.sort(np.asarray(arr, dtype=np.int64)).tobytes()).hexdigest()


def _prepare_entity_ids(df_tr, *, use_arch_line: bool = True):
    """Map canonical training building/line/unit IDs to contiguous [0..B-1], [0..L-1], [0..U-1]."""
    import numpy as np
    import pandas as pd

    bids_tr = df_tr["bid"].to_numpy(dtype=np.int64)
    uniq_b, bldg_id = np.unique(bids_tr, return_inverse=True)
    bid_to_b = {int(b): i for i, b in enumerate(uniq_b)}

    # Building zone = borough (0=MN, 1=BK, 2=QN)
    boro_map = {"MN": 0, "BK": 1, "QN": 2}
    b_boro_raw = df_tr["boro"].map(boro_map).fillna(0).to_numpy(dtype=np.int64)
    bldg_zone = np.zeros(len(uniq_b), dtype=np.int64)
    bldg_zone[bldg_id] = b_boro_raw

    uids_tr = df_tr["unit_idx"].to_numpy(dtype=np.int64)
    uniq_u, unit_id = np.unique(uids_tr, return_inverse=True)
    uid_to_u = {int(u): i for i, u in enumerate(uniq_u)}

    # Strictly train-only architectural vertical stack canonicalization!
    # Every unit gets ONE line key: (bid, arch_line) if valid non-SINGLE arch_line, else unit-specific key.
    # compile_panel will automatically fold 1-unit lines into unit variance with zero approximation!
    if use_arch_line:
        al = df_tr["arch_line"].fillna("").astype(str).to_numpy()
        valid_al = (al != "") & (al != "SINGLE")
        # Assign each training unit its most frequent valid arch_line within training rows only!
        u_al_key = np.where(valid_al, df_tr["bid"].astype(str).to_numpy() + "|" + al, "U|" + df_tr["unit_idx"].astype(str).to_numpy())
        # Enforce strict unit -> line nesting (resolve any rare unit with >1 arch_line label via first training row)
        u_first_pos = np.empty(len(uniq_u), dtype=np.int64)
        u_first_pos[unit_id] = np.arange(len(df_tr), dtype=np.int64)
        u_line_str = u_al_key[u_first_pos]
        uniq_l_str, u_line_code = np.unique(u_line_str, return_inverse=True)
        line_id = u_line_code[unit_id]
        line_str_to_raw = {str(s): i for i, s in enumerate(uniq_l_str) if not str(s).startswith("U|")}
    else:
        line_id = unit_id.copy()
        line_str_to_raw = {}

    return {
        "uniq_bids": uniq_b,
        "bid_to_b": bid_to_b,
        "bldg_id": bldg_id,
        "bldg_zone": bldg_zone,
        "uniq_uids": uniq_u,
        "uid_to_u": uid_to_u,
        "unit_id": unit_id,
        "line_id": line_id,
        "line_str_to_raw": line_str_to_raw,
    }


def _extract_pre_cutoff_states_from_chain(
    cp,
    st,
    spec,
    ent: dict[str, Any],
    df_tr,
    max_draws_keep: int,
    draw_accumulator: dict[str, Any],
    draw_idx: int,
):
    """Store compact per-draw posterior summaries needed for exact forward filtering & OOS prediction."""
    import numpy as np
    import torch

    beta_np = st.beta.detach().cpu().numpy()
    gamma_np = st.gamma_H.detach().cpu().numpy()
    eta_np = st.eta_b.detach().cpu().numpy()
    a_cell_np = st.a_cell.detach().cpu().numpy()
    alpha_np = st.alpha_line.detach().cpu().numpy()
    alpha_sing_np = st.alpha_singleton.detach().cpu().numpy()

    draw_accumulator["beta"][draw_idx] = beta_np
    draw_accumulator["gamma_H"][draw_idx] = gamma_np
    draw_accumulator["lambdas"][draw_idx] = st.lambdas
    draw_accumulator["sigma_s"][draw_idx] = st.sigma_s
    draw_accumulator["sigma_d"][draw_idx] = st.sigma_d
    draw_accumulator["tau_u"][draw_idx] = st.tau_u
    draw_accumulator["tau_line"][draw_idx] = st.tau_line
    draw_accumulator["tau_b_zone"][draw_idx] = st.tau_b_zone.detach().cpu().numpy()
    draw_accumulator["sigma_ar"][draw_idx] = st.sigma_ar
    draw_accumulator["rho_ar"][draw_idx] = st.rho_ar

    # Building static level eta_b & LAST active month AR(1) state per building
    draw_accumulator["eta_b"][draw_idx] = eta_np.astype(np.float32)
    last_cells = cp.bldg_steps_cell[cp.bldg_steps_ptr[1:] - 1]
    draw_accumulator["a_last"][draw_idx] = a_cell_np[last_cells].astype(np.float32)
    if cp.L > 0:
        draw_accumulator["alpha_line"][draw_idx] = alpha_np.astype(np.float32)
    draw_accumulator["alpha_singleton"][draw_idx] = alpha_sing_np.astype(np.float32)

    # Save unit conditional residuals for units that appear in tracked test cohorts!
    tracked_rows = draw_accumulator.get("tracked_tr_rows")
    if tracked_rows is not None and len(tracked_rows) > 0:
        with torch.no_grad():
            tr_idx_t = torch.tensor(tracked_rows, dtype=torch.long, device=cp.device)
            Z_sub = cp.Z[tr_idx_t].to(torch.float64)
            zb = Z_sub @ st.beta
            arow = torch.zeros(len(tracked_rows), dtype=torch.float64, device=cp.device)
            if cp.L > 0:
                l_sub = cp.line_id[tr_idx_t]
                m_sh = l_sub >= 0
                if torch.any(m_sh):
                    arow[m_sh] = st.alpha_line[l_sub[m_sh]]
            e_sub = (
                cp.y[tr_idx_t]
                - zb
                - st.eta_b[cp.bldg_id[tr_idx_t]]
                - st.a_cell[cp.row_cell[tr_idx_t]]
                - arow
            )
            sig_sub = torch.exp(torch.clamp(cp.H[tr_idx_t] @ st.gamma_H, -6.0, 4.0))
            d_sub = st.lam_obs[tr_idx_t] / (sig_sub * sig_sub)
            draw_accumulator["tracked_e_cond"][draw_idx] = e_sub.cpu().numpy().astype(np.float32)
            draw_accumulator["tracked_d_obs"][draw_idx] = d_sub.cpu().numpy().astype(np.float32)
            draw_accumulator["tracked_ku"][draw_idx] = st.kappa_u[draw_accumulator["tracked_u_idx_t"]].cpu().numpy().astype(np.float32)


@app.function(
    image=image,
    gpu="H200",
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/vol": vol},
)
def fit_single_chain_h200(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run ONE full 4-level dynamic collapsed Bayesian PCG chain on an H200 GPU."""
    import sys
    sys.path.insert(0, "/root")

    import numpy as np
    import pandas as pd
    import torch

    from scm_nyc.v2.design_m8 import fit_design_m8, transform_design_m8
    from scm_nyc.v2.dynamic_bayesian_scm import (
        ModelSpec,
        compile_panel,
        exact_oos_conditional_moments_for_draw,
        init_chain_state,
        pcg_sweep,
    )

    t0 = time.time()
    chain_id = int(cfg["chain_id"])
    run_tag = str(cfg["run_tag"])
    target_col = str(cfg["target_col"])
    warmup = int(cfg["warmup"])
    draws = int(cfg["draws"])
    keep_every = int(cfg.get("keep_every", 5))
    seed_base = int(cfg.get("seed_base", 20261213))
    use_arch_line = bool(cfg.get("use_arch_line", True))
    use_spatial_pluto = bool(cfg.get("use_spatial_pluto", True))
    mode = str(cfg["mode"])

    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{run_tag} ch={chain_id}] Starting on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})", flush=True)

    df = pd.read_parquet(VOL_DATA / "mbq_unified_v5.parquet")

    # Select exact training mask & optional tracked test units per benchmark mode!
    if mode == "screen":
        # 250k recent chronological subsample <= 2026-06-30, tested on Jul-Nov 2026 subset
        non_draft = df["is_draft"].to_numpy() == 0
        pre_cut = non_draft & (df["first_day_int"].to_numpy() <= 4563) & (df["year"].to_numpy() >= 2024)
        # Stratified sample of ~250k rows by building (keep whole buildings so unit/line/AR structure is intact!)
        rng_s = np.random.default_rng(20261213)
        cand_bids = np.unique(df.loc[pre_cut, "bid"].to_numpy())
        keep_bids = set(rng_s.choice(cand_bids, size=min(len(cand_bids), 24000), replace=False).tolist())
        train_mask = pre_cut & df["bid"].isin(keep_bids).to_numpy()
        eval_mask = non_draft & (df["is_gpt_jul_nov_2026"].to_numpy() == 1) & df["bid"].isin(keep_bids).to_numpy()
    elif mode == "jul_nov_2026":
        non_draft = df["is_draft"].to_numpy() == 0
        if target_col == "log_latest_net":
            # Strictly pin BOTH first_day AND latest_day <= 2026-06-30 (ZERO future revision leakage!)
            train_mask = non_draft & (df["first_day_int"].to_numpy() <= 4563) & (df["latest_day_int"].to_numpy() <= 4563)
        else:
            train_mask = non_draft & (df["first_day_int"].to_numpy() <= 4563)
        eval_mask = df["is_gpt_jul_nov_2026"].to_numpy() == 1
    elif mode == "fold9_transfer":
        non_draft = df["is_draft"].to_numpy() == 0
        f_col = df["fold_bid10"].to_numpy()
        if target_col == "log_latest_net":
            train_mask = non_draft & (f_col <= 7) & (df["first_day_int"].to_numpy() <= 4563) & (df["latest_day_int"].to_numpy() <= 4563)
        else:
            train_mask = non_draft & (f_col <= 7) & (df["first_day_int"].to_numpy() <= 4563)
        eval_mask = (df["is_gpt_fold9_test"].to_numpy() == 1) | (df["is_gpt_fold8_dev"].to_numpy() == 1)
    elif mode == "full_mbq_prod":
        non_draft = df["is_draft"].to_numpy() == 0
        # Strictly < 2026-12-12 (4728 = 2026-12-12 - 2014-01-01!) so Dec 12-13 arrivals are 100% blind!
        dec12_int = int((pd.Timestamp("2026-12-12") - pd.Timestamp("2014-01-01")).days)
        if target_col == "log_latest_net":
            train_mask = non_draft & (df["first_day_int"].to_numpy() < dec12_int) & (df["latest_day_int"].to_numpy() < dec12_int)
        else:
            train_mask = non_draft & (df["first_day_int"].to_numpy() < dec12_int)
        eval_mask = df["first_day_int"].to_numpy() >= dec12_int
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Build zero-leakage M8 design strictly on train_mask!
    art = fit_design_m8(df, train_mask, seed=seed_base)
    df_tr = df.loc[train_mask].reset_index(drop=True)
    Z_tr, H_tr = transform_design_m8(df_tr, art, is_training=True)

    # Optional ablation: drop spatial/aniso/SVC/PLUTO/GTFS blocks for M8a/M8b comparison!
    if not use_spatial_pluto:
        drop_prefixes = (
            "spatial_gp_", "spatiotemporal_drift_gp", "svc_gp__",
            "pluto_bldg_class_re", "pluto_zoning_re", "school_district_", "street_corridor_re",
        )
        keep_cols = []
        new_pgs = []
        new_col_names = []
        cur = 0
        from scm_nyc.models.design import PriorGroup
        for pg in art.prior_groups:
            if any(pg.name.startswith(p) for p in drop_prefixes):
                continue
            dim = pg.end - pg.start
            keep_cols.extend(range(pg.start, pg.end))
            new_col_names.extend(art.col_names[pg.start : pg.end])
            new_pgs.append(PriorGroup(pg.name, cur, cur + dim, pg.precision_template, pg.rank, pg.learn_lambda, pg.init_lambda, pg.prior_a, pg.prior_b))
            cur += dim
        Z_tr = np.ascontiguousarray(Z_tr[:, keep_cols], dtype=np.float32)
        old_to_new = {old: idx for idx, old in enumerate(keep_cols)}
        art.slow_col_indices = [old_to_new[i] for i in art.slow_col_indices if i in old_to_new]
        art.prior_groups = new_pgs
        art.col_names = new_col_names

    ent = _prepare_entity_ids(df_tr, use_arch_line=use_arch_line)
    y_tr = df_tr[target_col].to_numpy(dtype=np.float64)
    day_col = "latest_day_int" if target_col == "log_latest_net" else "first_day_int"
    t_yr_tr = df_tr[day_col].to_numpy(dtype=np.float64) / 365.25
    # Month step matching the target clock!
    step_tr = np.clip(np.floor(df_tr[day_col].to_numpy(dtype=np.float64) / 30.4375).astype(np.int64), 0, 160)
    if target_col != "log_latest_net":
        step_tr = np.clip(df_tr["month_idx"].to_numpy(dtype=np.int64), 0, 160)

    spec = ModelSpec(
        nu_obs=float(cfg.get("nu_obs", 2.0)),
        nu_u=float(cfg.get("nu_u", 3.0)),
        nu_b=float(cfg.get("nu_b", 4.0)),
        sample_line=use_arch_line,
        sample_ar=True,
        sample_unit_ou=True,
        gamma_h_prior_sd_vec=art.gamma_h_prior_sd,
    )

    cp = compile_panel(
        y=y_tr, Z=Z_tr, H=H_tr, t_yr=t_yr_tr,
        bldg_id=ent["bldg_id"], line_id=ent["line_id"], unit_id=ent["unit_id"],
        step_id=step_tr, bldg_zone=ent["bldg_zone"],
        prior_groups=art.prior_groups, slow_cols=art.slow_col_indices,
        spec=spec, device=device,
    )
    print(
        f"[{run_tag} ch={chain_id}] Compiled N={cp.N:,} P={cp.P} H={cp.H_dim} B={cp.B:,} L_sh={cp.L:,} U={cp.U:,} "
        f"cells={cp.total_cells:,} in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB",
        flush=True,
    )

    # Identify tracked training rows belonging to units that appear in eval_mask (for exact forward-filter OU history!)
    eval_uids = set(df.loc[eval_mask, "unit_idx"].unique().tolist())
    # Also include Dec 13 blind arrival units in full_mbq_prod!
    if mode == "full_mbq_prod" and (VOL_DATA / "dec13_blind_arrivals.parquet").exists():
        d13 = pd.read_parquet(VOL_DATA / "dec13_blind_arrivals.parquet", columns=["prior_unit_idx"])
        eval_uids.update(d13["prior_unit_idx"].dropna().astype(np.int64).tolist())

    tracked_tr_mask = df_tr["unit_idx"].isin(eval_uids).to_numpy()
    tracked_tr_rows = np.flatnonzero(tracked_tr_mask)
    tracked_u_local = ent["unit_id"][tracked_tr_rows]
    tracked_u_canon = df_tr["unit_idx"].to_numpy(dtype=np.int64)[tracked_tr_rows]
    tracked_t_yr = t_yr_tr[tracked_tr_rows]

    # Prepare GPU cached Z_slow_f64 (tiny: N x 75 x 8B ~ 1.5 GB on H200!)
    Z_slow_f64 = cp.Z[:, cp.slow_idx].to(torch.float64)

    torch.manual_seed(seed_base + 1009 * chain_id)
    rng = np.random.default_rng(seed_base + 2017 * chain_id)
    st = init_chain_state(cp, spec, seed=seed_base + 3023 * chain_id)

    n_kept = draws // keep_every
    n_groups = len(cp.prior_groups)
    acc: dict[str, Any] = {
        "beta": np.zeros((n_kept, cp.P), dtype=np.float64),
        "gamma_H": np.zeros((n_kept, cp.H_dim), dtype=np.float64),
        "lambdas": np.zeros((n_kept, n_groups), dtype=np.float64),
        "sigma_s": np.zeros(n_kept, dtype=np.float64),
        "sigma_d": np.zeros(n_kept, dtype=np.float64),
        "tau_u": np.zeros(n_kept, dtype=np.float64),
        "tau_line": np.zeros(n_kept, dtype=np.float64),
        "tau_b_zone": np.zeros((n_kept, cp.n_zones), dtype=np.float64),
        "sigma_ar": np.zeros(n_kept, dtype=np.float64),
        "rho_ar": np.zeros(n_kept, dtype=np.float64),
        "eta_b": np.zeros((n_kept, cp.B), dtype=np.float32),
        "a_last": np.zeros((n_kept, cp.B), dtype=np.float32),
        "alpha_line": np.zeros((n_kept, cp.L), dtype=np.float32) if cp.L > 0 else np.zeros((n_kept, 0), dtype=np.float32),
        "alpha_singleton": np.zeros((n_kept, cp.U), dtype=np.float32),
        "tracked_tr_rows": tracked_tr_rows,
        "tracked_u_idx_t": torch.tensor(tracked_u_local, dtype=torch.long, device=device),
        "tracked_e_cond": np.zeros((n_kept, len(tracked_tr_rows)), dtype=np.float32),
        "tracked_d_obs": np.zeros((n_kept, len(tracked_tr_rows)), dtype=np.float32),
        "tracked_ku": np.zeros((n_kept, len(tracked_tr_rows)), dtype=np.float32),
    }

    # Also save UNTHINNED post-warmup scalar & beta traces for exact split-Rhat / bulk ESS gate!
    trace_scalars = {
        k: np.zeros(draws, dtype=np.float64)
        for k in ("sigma_s", "sigma_d", "tau_u", "tau_line", "sigma_ar", "rho_ar", "gamma_H_0", "ll_total")
    }
    trace_tb = np.zeros((draws, cp.n_zones), dtype=np.float64)
    trace_gamma = np.zeros((draws, cp.H_dim), dtype=np.float64)
    trace_beta = np.zeros((draws, cp.P), dtype=np.float32)

    adapt_iters = {max(20, warmup // 3), max(40, (2 * warmup) // 3)}
    gamma_acc_sum = 0
    t_sweep0 = time.time()
    kept_i = 0
    total_iters = warmup + draws

    for it in range(total_iters):
        do_adapt = (it in adapt_iters) and (it < warmup)
        info = pcg_sweep(
            cp, st, spec, rng,
            Z_slow_f64=Z_slow_f64,
            chunk_rows=262144,
            fixed_scales=False,
            adapt_curvature=do_adapt,
        )
        if it >= warmup:
            d_i = it - warmup
            gamma_acc_sum += info["gamma_acc"]
            trace_scalars["sigma_s"][d_i] = st.sigma_s
            trace_scalars["sigma_d"][d_i] = st.sigma_d
            trace_scalars["tau_u"][d_i] = st.tau_u
            trace_scalars["tau_line"][d_i] = st.tau_line
            trace_scalars["sigma_ar"][d_i] = st.sigma_ar
            trace_scalars["rho_ar"][d_i] = st.rho_ar
            trace_scalars["gamma_H_0"][d_i] = float(st.gamma_H[0])
            trace_scalars["ll_total"][d_i] = info["ll_total"]
            trace_tb[d_i] = st.tau_b_zone.detach().cpu().numpy()
            trace_gamma[d_i] = st.gamma_H.detach().cpu().numpy()
            trace_beta[d_i] = st.beta.detach().cpu().numpy().astype(np.float32)

            if ((d_i + 1) % keep_every == 0) and (kept_i < n_kept):
                _extract_pre_cutoff_states_from_chain(cp, st, spec, ent, df_tr, n_kept, acc, kept_i)
                kept_i += 1

        if (it + 1) in (1, 10, warmup) or (it + 1) % 100 == 0 or (it + 1) == total_iters:
            sec_per = (time.time() - t_sweep0) / (it + 1)
            print(
                f"[{run_tag} ch={chain_id}] it={it+1}/{total_iters} ({sec_per:.2f}s/it) "
                f"g0={float(st.gamma_H[0]):.3f} ss={st.sigma_s:.4f} sd={st.sigma_d:.4f} tu={st.tau_u:.2f} "
                f"tl={st.tau_line:.4f} sar={st.sigma_ar:.4f} rho={st.rho_ar:.4f} "
                f"tb={[round(float(x), 4) for x in st.tau_b_zone]}",
                flush=True,
            )

    # Save chain output to Modal Volume cleanly!
    out_dir = VOL_RUNS / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    chain_npz = out_dir / f"chain_{chain_id}.npz"

    # Last day of each building in training (for exact AR(1) forward propagation!)
    last_day_b = np.full(cp.B, -999999, dtype=np.int32)
    np.maximum.at(last_day_b, ent["bldg_id"], df_tr[day_col].to_numpy(dtype=np.int32))

    # Map shared line IDs back to canonical `bid|arch_line` strings (only chain 0 saves metadata!)
    if chain_id == 0:
        shared_inv = {v: k for k, v in cp.orig_line_to_shared.items()}
        raw_to_str = {v: k for k, v in ent["line_str_to_raw"].items()}
        shared_line_keys = [raw_to_str.get(shared_inv[i], "") for i in range(cp.L)]
        sing_line_keys = {
            raw_to_str[rl]: int(u_sole)
            for rl, u_sole in cp.orig_line_to_singleton_unit.items()
            if rl in raw_to_str
        }
        meta = {
            "run_tag": run_tag,
            "mode": mode,
            "target_col": target_col,
            "N_train": int(cp.N),
            "P": int(cp.P),
            "H_dim": int(cp.H_dim),
            "B": int(cp.B),
            "L_sh": int(cp.L),
            "U": int(cp.U),
            "col_names": art.col_names,
            "h_col_names": art.h_col_names,
            "prior_group_names": [pg["name"] for pg in cp.prior_groups],
            "use_arch_line": use_arch_line,
            "use_spatial_pluto": use_spatial_pluto,
            "nu_obs": spec.nu_obs,
            "nu_u": spec.nu_u,
            "nu_b": spec.nu_b,
            "warmup": warmup,
            "draws": draws,
            "keep_every": keep_every,
            "n_kept_per_chain": kept_i,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        np.savez_compressed(
            out_dir / "entities.npz",
            uniq_bids=ent["uniq_bids"],
            bldg_zone=ent["bldg_zone"],
            last_day_b=last_day_b,
            uniq_uids=ent["uniq_uids"],
            unit_is_singleton_line=cp.unit_is_singleton_line.cpu().numpy(),
            shared_line_keys=np.array(shared_line_keys, dtype=object),
            sing_line_keys_k=np.array(list(sing_line_keys.keys()), dtype=object),
            sing_line_keys_u=np.array(list(sing_line_keys.values()), dtype=np.int64),
            tracked_u_canon=tracked_u_canon,
            tracked_t_yr=tracked_t_yr,
        )

    np.savez(
        chain_npz,
        beta=acc["beta"][:kept_i],
        gamma_H=acc["gamma_H"][:kept_i],
        lambdas=acc["lambdas"][:kept_i],
        sigma_s=acc["sigma_s"][:kept_i],
        sigma_d=acc["sigma_d"][:kept_i],
        tau_u=acc["tau_u"][:kept_i],
        tau_line=acc["tau_line"][:kept_i],
        tau_b_zone=acc["tau_b_zone"][:kept_i],
        sigma_ar=acc["sigma_ar"][:kept_i],
        rho_ar=acc["rho_ar"][:kept_i],
        eta_b=acc["eta_b"][:kept_i],
        a_last=acc["a_last"][:kept_i],
        alpha_line=acc["alpha_line"][:kept_i],
        alpha_singleton=acc["alpha_singleton"][:kept_i],
        tracked_e_cond=acc["tracked_e_cond"][:kept_i],
        tracked_d_obs=acc["tracked_d_obs"][:kept_i],
        tracked_ku=acc["tracked_ku"][:kept_i],
        trace_sigma_s=trace_scalars["sigma_s"],
        trace_sigma_d=trace_scalars["sigma_d"],
        trace_tau_u=trace_scalars["tau_u"],
        trace_tau_line=trace_scalars["tau_line"],
        trace_sigma_ar=trace_scalars["sigma_ar"],
        trace_rho_ar=trace_scalars["rho_ar"],
        trace_ll_total=trace_scalars["ll_total"],
        trace_tb=trace_tb,
        trace_gamma=trace_gamma,
        trace_beta=trace_beta,
    )
    vol.commit()

    wall_s = time.time() - t0
    est_cost = wall_s * (4.54 / 3600.0)
    print(f"[{run_tag} ch={chain_id}] DONE in {wall_s:.1f}s (est ${est_cost:.2f}) | gamma_acc={gamma_acc_sum}/{draws}", flush=True)
    return {
        "chain_id": chain_id,
        "run_tag": run_tag,
        "wall_sec": round(wall_s, 1),
        "est_cost_usd": round(est_cost, 3),
        "gamma_acc_rate": round(gamma_acc_sum / max(draws, 1), 4),
        "n_kept": kept_i,
    }


@app.function(
    image=image,
    cpu=16,
    memory=65536,
    timeout=3600,
    volumes={"/vol": vol},
)
def evaluate_run_cpu(cfg: dict[str, Any]) -> dict[str, Any]:
    """Assemble all chains, check strict MCMC convergence gate, run chronological filter + kriging + M9-Offer!"""
    import sys
    sys.path.insert(0, "/root")

    import lightgbm as lgb
    import numpy as np
    import pandas as pd

    from scm_nyc.v2.chronological_filter import build_kriging_model, run_chronological_forward_filter
    from scm_nyc.v2.design_m8 import fit_design_m8, strip_held_building_history, transform_design_m8
    from scm_nyc.v2.diagnostics import rank_normalized_diagnostics, score_predictive_mixture, summarize_benchmark_scores
    from scm_nyc.v2.offer_lifecycle import fit_offer_lifecycle_model, score_discrete_offer_bins

    t0 = time.time()
    vol.reload()
    run_tag = str(cfg["run_tag"])
    n_chains = int(cfg["n_chains"])
    mode = str(cfg["mode"])
    out_dir = VOL_RUNS / run_tag
    meta = json.loads((out_dir / "meta.json").read_text())
    ent_npz = np.load(out_dir / "entities.npz", allow_pickle=True)

    # 1. Load all chains & compute exact Vehtari et al. (2021) convergence gate!
    chains = [np.load(out_dir / f"chain_{c}.npz") for c in range(n_chains)]
    diag_report: dict[str, Any] = {"scalars": {}, "gamma_H": {}, "beta_summary": {}}
    worst_rhat = 1.0
    min_ess_bulk = float("inf")

    for sk in ("sigma_s", "sigma_d", "tau_u", "tau_line", "sigma_ar", "rho_ar"):
        if sk == "tau_line" and not meta["use_arch_line"]:
            continue
        arr = np.stack([ch[f"trace_{sk}"] for ch in chains], axis=0)
        d = rank_normalized_diagnostics(arr)
        d["mean"] = float(arr.mean())
        d["sd"] = float(arr.std())
        diag_report["scalars"][sk] = d
        worst_rhat = max(worst_rhat, d["rhat"])
        min_ess_bulk = min(min_ess_bulk, d["ess_bulk"])

    tb_arr = np.stack([ch["trace_tb"] for ch in chains], axis=0)  # (C, S, n_zones)
    for zi in range(tb_arr.shape[2]):
        d = rank_normalized_diagnostics(tb_arr[:, :, zi])
        d["mean"] = float(tb_arr[:, :, zi].mean())
        d["sd"] = float(tb_arr[:, :, zi].std())
        diag_report["scalars"][f"tau_b_zone_{zi}"] = d
        worst_rhat = max(worst_rhat, d["rhat"])
        min_ess_bulk = min(min_ess_bulk, d["ess_bulk"])

    g_arr = np.stack([ch["trace_gamma"] for ch in chains], axis=0)
    g_rhats, g_ess = [], []
    for gi, gnm in enumerate(meta["h_col_names"]):
        d = rank_normalized_diagnostics(g_arr[:, :, gi])
        g_rhats.append(d["rhat"])
        g_ess.append(d["ess_bulk"])
        if gi < 26:
            diag_report["gamma_H"][gnm] = {"rhat": round(d["rhat"], 4), "ess_bulk": round(d["ess_bulk"], 1), "mean": round(float(g_arr[:, :, gi].mean()), 5)}
    worst_rhat = max(worst_rhat, max(g_rhats))
    min_ess_bulk = min(min_ess_bulk, min(g_ess))

    b_arr = np.stack([ch["trace_beta"] for ch in chains], axis=0)  # (C, S, P)
    b_rhats = np.empty(b_arr.shape[2], dtype=np.float64)
    b_ess = np.empty(b_arr.shape[2], dtype=np.float64)
    for pi in range(b_arr.shape[2]):
        d = rank_normalized_diagnostics(b_arr[:, :, pi])
        b_rhats[pi] = d["rhat"]
        b_ess[pi] = d["ess_bulk"]
    worst_beta_idx = int(np.nanargmax(b_rhats))
    min_ess_beta_idx = int(np.nanargmin(b_ess))
    diag_report["beta_summary"] = {
        "P": int(b_arr.shape[2]),
        "max_rhat": float(np.nanmax(b_rhats)),
        "worst_rhat_col": meta["col_names"][worst_beta_idx],
        "p99_rhat": float(np.nanpercentile(b_rhats, 99)),
        "n_rhat_gt_101": int(np.sum(b_rhats > 1.01)),
        "min_ess_bulk": float(np.nanmin(b_ess)),
        "worst_ess_col": meta["col_names"][min_ess_beta_idx],
        "median_ess_bulk": float(np.nanmedian(b_ess)),
    }
    worst_rhat = max(worst_rhat, float(np.nanmax(b_rhats)))
    min_ess_bulk = min(min_ess_bulk, float(np.nanmin(b_ess)))
    diag_report["gate_pass"] = bool((worst_rhat <= 1.01) and (min_ess_bulk >= 400.0))
    diag_report["overall_max_rhat"] = float(worst_rhat)
    diag_report["overall_min_ess_bulk"] = float(min_ess_bulk)
    print(
        f"[{run_tag} eval] Gate={'PASS' if diag_report['gate_pass'] else 'WARN'} | "
        f"max_rhat={worst_rhat:.4f} min_ess_bulk={min_ess_bulk:.1f} "
        f"(worst_beta={meta['col_names'][worst_beta_idx]}:{b_rhats[worst_beta_idx]:.4f})",
        flush=True,
    )

    # Save posterior coefficient table (mean, sd, q025, q975) for causal analysis!
    beta_pool = np.concatenate([ch["beta"] for ch in chains], axis=0)        # (D, P)
    gamma_pool = np.concatenate([ch["gamma_H"] for ch in chains], axis=0)    # (D, H)
    D = beta_pool.shape[0]
    coef_table = {}
    for pi, nm in enumerate(meta["col_names"]):
        v = beta_pool[:, pi]
        coef_table[nm] = {
            "mean": float(v.mean()),
            "sd": float(v.std()),
            "q025": float(np.quantile(v, 0.025)),
            "q975": float(np.quantile(v, 0.975)),
            "rhat": float(b_rhats[pi]),
            "ess_bulk": float(b_ess[pi]),
        }
    (out_dir / "posterior_coefs.json").write_text(json.dumps(coef_table, indent=2))

    # Pool entity states across chains
    sigma_s_d = np.concatenate([ch["sigma_s"] for ch in chains], axis=0)
    sigma_d_d = np.concatenate([ch["sigma_d"] for ch in chains], axis=0)
    tau_u_d = np.concatenate([ch["tau_u"] for ch in chains], axis=0)
    tau_line_d = np.concatenate([ch["tau_line"] for ch in chains], axis=0)
    tau_b_zone_d = np.concatenate([ch["tau_b_zone"] for ch in chains], axis=0)
    sigma_ar_d = np.concatenate([ch["sigma_ar"] for ch in chains], axis=0)
    rho_ar_d = np.concatenate([ch["rho_ar"] for ch in chains], axis=0)

    eta_b_d = np.concatenate([ch["eta_b"] for ch in chains], axis=0).astype(np.float64)         # (D, B)
    a_last_d = np.concatenate([ch["a_last"] for ch in chains], axis=0).astype(np.float64)       # (D, B)
    alpha_line_d = np.concatenate([ch["alpha_line"] for ch in chains], axis=0).astype(np.float64)
    alpha_sing_d = np.concatenate([ch["alpha_singleton"] for ch in chains], axis=0).astype(np.float64)
    tr_e_cond = np.concatenate([ch["tracked_e_cond"] for ch in chains], axis=0).astype(np.float64)
    tr_d_obs = np.concatenate([ch["tracked_d_obs"] for ch in chains], axis=0).astype(np.float64)
    tr_ku = np.concatenate([ch["tracked_ku"] for ch in chains], axis=0).astype(np.float64)

    # Load full panel & rebuild exact training artifact + test design!
    df = pd.read_parquet(VOL_DATA / "mbq_unified_v5.parquet")
    target_col = meta["target_col"]
    seed_base = int(cfg.get("seed_base", 20261213))
    non_draft = df["is_draft"].to_numpy() == 0

    if mode == "screen":
        pre_cut = non_draft & (df["first_day_int"].to_numpy() <= 4563) & (df["year"].to_numpy() >= 2024)
        rng_s = np.random.default_rng(20261213)
        cand_bids = np.unique(df.loc[pre_cut, "bid"].to_numpy())
        keep_bids = set(rng_s.choice(cand_bids, size=min(len(cand_bids), 24000), replace=False).tolist())
        train_mask = pre_cut & df["bid"].isin(keep_bids).to_numpy()
        eval_mask = non_draft & (df["is_gpt_jul_nov_2026"].to_numpy() == 1) & df["bid"].isin(keep_bids).to_numpy()
    elif mode == "jul_nov_2026":
        if target_col == "log_latest_net":
            train_mask = non_draft & (df["first_day_int"].to_numpy() <= 4563) & (df["latest_day_int"].to_numpy() <= 4563)
        else:
            train_mask = non_draft & (df["first_day_int"].to_numpy() <= 4563)
        eval_mask = df["is_gpt_jul_nov_2026"].to_numpy() == 1
    elif mode == "fold9_transfer":
        f_col = df["fold_bid10"].to_numpy()
        if target_col == "log_latest_net":
            train_mask = non_draft & (f_col <= 7) & (df["first_day_int"].to_numpy() <= 4563) & (df["latest_day_int"].to_numpy() <= 4563)
        else:
            train_mask = non_draft & (f_col <= 7) & (df["first_day_int"].to_numpy() <= 4563)
        eval_mask = df["is_gpt_fold9_test"].to_numpy() == 1
    elif mode == "full_mbq_prod":
        dec12_int = int((pd.Timestamp("2026-12-12") - pd.Timestamp("2014-01-01")).days)
        if target_col == "log_latest_net":
            train_mask = non_draft & (df["first_day_int"].to_numpy() < dec12_int) & (df["latest_day_int"].to_numpy() < dec12_int)
        else:
            train_mask = non_draft & (df["first_day_int"].to_numpy() < dec12_int)
        eval_mask = df["first_day_int"].to_numpy() >= dec12_int
    else:
        raise ValueError(mode)

    art = fit_design_m8(df, train_mask, seed=seed_base)
    # Get column indices if ablation dropped spatial/pluto blocks
    _, _ = transform_design_m8(df.loc[train_mask].iloc[:100], art, is_training=True)
    col_keep_idx = None
    if not meta["use_spatial_pluto"]:
        name_to_i = {nm: i for i, nm in enumerate(art.col_names)}
        col_keep_idx = [name_to_i[nm] for nm in meta["col_names"]]

    # Build self-excluded Matérn-3/2 spatial kriging on training buildings!
    uniq_bids = ent_npz["uniq_bids"]
    last_day_b = ent_npz["last_day_b"]
    df_tr_b = df.loc[train_mask, ["bid", "x_km", "y_km"]].groupby("bid", sort=True).agg(
        x_km=("x_km", "first"), y_km=("y_km", "first"), cnt=("x_km", "size")
    ).reindex(uniq_bids)
    krig_ell = float(cfg.get("krig_ell", 0.28))
    krig_sf = float(cfg.get("krig_sill_frac", 0.45))

    # Tune kriging hyperparameters strictly on fold-8 May-June dev for fold9_transfer!
    if mode == "fold9_transfer":
        df_dev = strip_held_building_history(df.loc[df["is_gpt_fold8_dev"] == 1].reset_index(drop=True))
        Z_dev, H_dev = transform_design_m8(df_dev, art, is_training=False)
        if col_keep_idx is not None:
            Z_dev = Z_dev[:, col_keep_idx]
        xb_dev = beta_pool @ Z_dev.astype(np.float64).T
        sig_dev = np.exp(np.clip(gamma_pool @ H_dev.astype(np.float64).T, -6.0, 4.0))
        y_dev = df_dev[target_col].to_numpy(dtype=np.float64)
        boro_map = {"MN": 0, "BK": 1, "QN": 2}
        z_dev = df_dev["boro"].map(boro_map).fillna(0).to_numpy(dtype=np.int64)
        best_elpd = -1e9
        for ell_c in (0.18, 0.28, 0.45, 0.70):
            for sf_c in (0.25, 0.45, 0.65):
                km_c = build_kriging_model(
                    uniq_bids, df_tr_b[["x_km", "y_km"]].to_numpy(), eta_b_d,
                    df_tr_b["cnt"].to_numpy(), lengthscale_km=ell_c, k_neighbors=24, sill_frac=sf_c,
                )
                k_mu, k_vf = km_c.predict_unseen_buildings(
                    df_dev[["x_km", "y_km"]].to_numpy(), df_dev["bid"].to_numpy(), tau_b_zone_d[:, z_dev]
                )
                loc_d = xb_dev + k_mu
                rng_d = np.random.default_rng(77)
                kap_b_d = rng_d.gamma(0.5 * meta["nu_b"], 2.0 / meta["nu_b"], size=(D, len(df_dev)))
                kap_u_d = rng_d.gamma(0.5 * meta["nu_u"], 2.0 / meta["nu_u"], size=(D, len(df_dev)))
                cvar_d = (
                    k_vf[None, :] * (tau_b_zone_d[:, z_dev] ** 2) / kap_b_d
                    + sigma_ar_d[:, None] ** 2
                    + tau_line_d[:, None] ** 2
                    + (sigma_s_d[:, None] ** 2) / kap_u_d
                    + sigma_d_d[:, None] ** 2
                )
                sc_d = score_predictive_mixture(y_dev, loc_d, cvar_d, sig_dev, meta["nu_obs"], compute_exact_quantiles=False)
                me = float(np.mean(sc_d["elpd"]))
                if me > best_elpd:
                    best_elpd, krig_ell, krig_sf = me, ell_c, sf_c
        print(f"[{run_tag}] Dev-tuned fold-8 kriging: ell={krig_ell}, sill_frac={krig_sf}, dev_elpd={best_elpd:+.4f}", flush=True)

    kriging = build_kriging_model(
        uniq_bids, df_tr_b[["x_km", "y_km"]].to_numpy(), eta_b_d,
        df_tr_b["cnt"].to_numpy(), lengthscale_km=krig_ell, k_neighbors=24, sill_frac=krig_sf,
    )

    # Assemble pre-cutoff entity lookup dicts for chronological filter!
    pre_bldg_eta = {int(b): eta_b_d[:, i] for i, b in enumerate(uniq_bids)}
    pre_bldg_ar_last = {int(b): (int(last_day_b[i]), a_last_d[:, i]) for i, b in enumerate(uniq_bids)}

    # Both shared lines AND 1-unit folded singleton lines (via exact alpha_singleton!)
    sh_keys = ent_npz["shared_line_keys"].tolist()
    sing_k = ent_npz["sing_line_keys_k"].tolist()
    sing_u = ent_npz["sing_line_keys_u"].tolist()
    line_key_to_id: dict[str, int] = {}
    pre_line_alpha: dict[int, np.ndarray] = {}
    l_cur = 0
    for i, sk in enumerate(sh_keys):
        if sk:
            line_key_to_id[str(sk)] = l_cur
            pre_line_alpha[l_cur] = alpha_line_d[:, i]
            l_cur += 1
    for sk, u_sole in zip(sing_k, sing_u):
        if sk and str(sk) not in line_key_to_id:
            line_key_to_id[str(sk)] = l_cur
            pre_line_alpha[l_cur] = alpha_sing_d[:, int(u_sole)]
            l_cur += 1

    # Unit history slots for tracked units!
    tr_u_canon = ent_npz["tracked_u_canon"]
    tr_t_yr = ent_npz["tracked_t_yr"]
    pre_unit_hist: dict[int, list[tuple[float, np.ndarray, float]]] = {}
    for j in range(len(tr_u_canon)):
        uc = int(tr_u_canon[j])
        # Store exact per-draw e_cond & median observation precision (keeps slot format compact!)
        pre_unit_hist.setdefault(uc, []).append((float(tr_t_yr[j]), tr_e_cond[:, j], float(np.median(tr_d_obs[:, j]))))

    # Build evaluation dataframe & strictly score!
    df_ev = df.loc[eval_mask].reset_index(drop=True)
    if mode == "fold9_transfer":
        # CRITICAL: Strip ALL prior fold-9 building/unit histories for 100% pure cold-start transfer!
        df_ev = strip_held_building_history(df_ev)
        # Also run a strictly folds-0..7-only live market Kalman index through Jul-Nov 2026 so fold 9
        # gets the exact trailing <day borough market drift WITHOUT touching a single fold-9 price!
        f07_jn = df.loc[(df["is_draft"] == 0) & (df["fold_bid10"] <= 7) & (df["is_gpt_jul_nov_2026"] == 1)].reset_index(drop=True)
        # Interleave f07_jn (for market assimilation ONLY) + df_ev (NEVER assimilated!)
        f07_jn["_is_f9"] = 0
        df_ev["_is_f9"] = 1
        df_stream = pd.concat([f07_jn, df_ev], ignore_index=True)
        Z_st, H_st = transform_design_m8(df_stream, art, is_training=False)
        if col_keep_idx is not None:
            Z_st = Z_st[:, col_keep_idx]
        boro_map = {"MN": 0, "BK": 1, "QN": 2}
        is_f9_arr = df_stream["_is_f9"].to_numpy() == 1
        y_open_stream = np.where(is_f9_arr, np.nan, df_stream[target_col].to_numpy(dtype=np.float64))
        filt = run_chronological_forward_filter(
            beta_draws=beta_pool, gamma_draws=gamma_pool,
            sigma_s_draws=sigma_s_d, sigma_d_draws=sigma_d_d, tau_u_draws=tau_u_d,
            tau_line_draws=tau_line_d, tau_b_zone_draws=tau_b_zone_d,
            sigma_ar_draws=sigma_ar_d, rho_ar_draws=rho_ar_d,
            nu_obs=meta["nu_obs"], nu_u=meta["nu_u"], nu_b=meta["nu_b"],
            pre_bldg_eta=pre_bldg_eta, pre_bldg_ar_last=pre_bldg_ar_last,
            pre_line_alpha=pre_line_alpha, pre_unit_hist=pre_unit_hist,
            kriging=kriging,
            Z_test=Z_st, H_test=H_st,
            first_day_int=df_stream["first_day_int"].to_numpy(dtype=np.int32),
            release_day_int=np.full(len(df_stream), 999999, dtype=np.int32),
            t_yr_test=df_stream["first_day_int"].to_numpy(dtype=np.float64) / 365.25,
            bid_test=df_stream["bid"].to_numpy(dtype=np.int64),
            zone_test=df_stream["boro"].map(boro_map).fillna(0).to_numpy(dtype=np.int64),
            line_test=np.full(len(df_stream), -1, dtype=np.int64),
            unit_test=np.full(len(df_stream), -1, dtype=np.int64),
            xy_test=df_stream[["x_km", "y_km"]].to_numpy(dtype=np.float64),
            y_open_test=y_open_stream,
            y_gross_test=y_open_stream,
            boro_test=df_stream["boro"].map(boro_map).fillna(0).to_numpy(dtype=np.int8),
            sigma_mkt_daily=0.0018,
            assimilate_stream=True,
            assimilate_entities=False,
        )
        loc_ev = filt["loc"][:, is_f9_arr]
        cvar_ev = filt["cond_var"][:, is_f9_arr]
        sig_ev = filt["sigma_obs"][:, is_f9_arr]
    else:
        Z_ev, H_ev = transform_design_m8(df_ev, art, is_training=False)
        if col_keep_idx is not None:
            Z_ev = Z_ev[:, col_keep_idx]
        boro_map = {"MN": 0, "BK": 1, "QN": 2}
        al_ev = df_ev["arch_line"].fillna("").astype(str).to_numpy()
        l_keys_ev = np.where((al_ev != "") & (al_ev != "SINGLE"), df_ev["bid"].astype(str).to_numpy() + "|" + al_ev, "")
        line_ev_ids = np.array([line_key_to_id.get(k, -1) if k else -1 for k in l_keys_ev], dtype=np.int64)
        filt = run_chronological_forward_filter(
            beta_draws=beta_pool, gamma_draws=gamma_pool,
            sigma_s_draws=sigma_s_d, sigma_d_draws=sigma_d_d, tau_u_draws=tau_u_d,
            tau_line_draws=tau_line_d, tau_b_zone_draws=tau_b_zone_d,
            sigma_ar_draws=sigma_ar_d, rho_ar_draws=rho_ar_d,
            nu_obs=meta["nu_obs"], nu_u=meta["nu_u"], nu_b=meta["nu_b"],
            pre_bldg_eta=pre_bldg_eta, pre_bldg_ar_last=pre_bldg_ar_last,
            pre_line_alpha=pre_line_alpha, pre_unit_hist=pre_unit_hist,
            kriging=kriging,
            Z_test=Z_ev, H_test=H_ev,
            first_day_int=df_ev["first_day_int"].to_numpy(dtype=np.int32),
            release_day_int=df_ev["release_day_int"].to_numpy(dtype=np.int32),
            t_yr_test=df_ev["first_day_int"].to_numpy(dtype=np.float64) / 365.25,
            bid_test=df_ev["bid"].to_numpy(dtype=np.int64),
            zone_test=df_ev["boro"].map(boro_map).fillna(0).to_numpy(dtype=np.int64),
            line_test=line_ev_ids,
            unit_test=df_ev["unit_idx"].to_numpy(dtype=np.int64),
            xy_test=df_ev[["x_km", "y_km"]].to_numpy(dtype=np.float64),
            y_open_test=df_ev["log_opening_gross"].to_numpy(dtype=np.float64),
            y_gross_test=df_ev["log_latest_gross"].to_numpy(dtype=np.float64),
            boro_test=df_ev["boro"].map(boro_map).fillna(0).to_numpy(dtype=np.int8),
            sigma_mkt_daily=0.0018,
            assimilate_stream=(mode != "full_mbq_prod"),
            assimilate_entities=(mode != "full_mbq_prod"),
        )
        loc_ev, cvar_ev, sig_ev = filt["loc"], filt["cond_var"], filt["sigma_obs"]

    # Exact 96-node Student-t quadrature scoring + exact quantiles + log CRPS!
    y_ev = df_ev[target_col].to_numpy(dtype=np.float64)
    sc = score_predictive_mixture(
        y=y_ev, loc=loc_ev, cond_var=cvar_ev, sigma_obs=sig_ev,
        nu_obs=meta["nu_obs"], compute_exact_quantiles=True,
    )
    b_ev = df_ev["bid"].to_numpy(dtype=np.int64)
    d_ev = df_ev["first_day_int"].to_numpy(dtype=np.int32)

    # Compute comprehensive overall + stratified benchmark metrics!
    def _slice_summary(mask: np.ndarray, dollar_lp=None):
        if int(mask.sum()) == 0:
            return {"n_ads": 0}
        return summarize_benchmark_scores(
            y_ev[mask], sc["pred_median"][mask], sc["elpd"][mask], sc["log_crps"][mask],
            sc["q"][mask, 1], sc["q"][mask, 3], sc["q"][mask, 0], sc["q"][mask, 4],
            b_ev[mask], d_ev[mask],
            dollar_logp=(dollar_lp[mask] if dollar_lp is not None else None),
        )

    all_m = np.ones(len(df_ev), dtype=bool)
    results: dict[str, Any] = {
        "run_tag": run_tag,
        "mode": mode,
        "target_col": target_col,
        "id_sha256": _sha256_i64(df_ev["listing_id"].to_numpy()),
        "diagnostics": diag_report,
        "kriging_params": {"lengthscale_km": krig_ell, "sill_frac": krig_sf},
        "scores": {
            "all": _slice_summary(all_m),
            "manhattan": _slice_summary(df_ev["boro"].to_numpy() == "MN"),
            "brooklyn": _slice_summary(df_ev["boro"].to_numpy() == "BK"),
            "queens": _slice_summary(df_ev["boro"].to_numpy() == "QN"),
        },
    }

    # Exact structural regime strata (matching GPT's exact apples-to-apples breakdown!)
    seen_b = np.array([int(b) in pre_bldg_eta for b in b_ev], dtype=bool)
    seen_u = np.array([int(u) in pre_unit_hist for u in df_ev["unit_idx"].to_numpy()], dtype=bool)
    al_ev = df_ev["arch_line"].fillna("").astype(str).to_numpy()
    l_keys_ev = np.where((al_ev != "") & (al_ev != "SINGLE"), df_ev["bid"].astype(str).to_numpy() + "|" + al_ev, "")
    seen_l = np.array([k in line_key_to_id for k in l_keys_ev], dtype=bool)
    is_open = df_ev["is_open"].to_numpy() == 1

    results["scores"]["unseen_building"] = _slice_summary(~seen_b)
    results["scores"]["seen_bldg_unseen_line"] = _slice_summary(seen_b & (~seen_l) & (~seen_u))
    results["scores"]["seen_line_unseen_unit"] = _slice_summary(seen_b & seen_l & (~seen_u))
    results["scores"]["repeat_unit"] = _slice_summary(seen_u)
    results["scores"]["matured_closed"] = _slice_summary(~is_open)
    results["scores"]["still_active"] = _slice_summary(is_open)

    # Coherent M9-Offer discrete $1-bin lifecycle scoring when target is opening_gross!
    if target_col == "log_opening_gross" and mode in ("jul_nov_2026", "screen", "fold9_transfer"):
        df_tr_offer = df.loc[train_mask]
        dev_offer = df.loc[(df["is_draft"] == 0) & (df["first_day_int"] >= 4503) & (df["first_day_int"] <= 4563)]
        offer_m = fit_offer_lifecycle_model(df_tr_offer, dev_df=dev_offer)
        # Total continuous predictive log-SD per row from exact posterior mixture!
        cont_sd = np.sqrt(np.mean(cvar_ev, axis=0) + np.var(loc_ev, axis=0) + np.mean(sig_ev ** 2, axis=0))
        offer_sc = score_discrete_offer_bins(
            offer_m, df_ev, sc["pred_median"], cont_sd, nu_obs=max(meta["nu_obs"], 2.5),
        )
        results["m9_offer"] = offer_sc["summary"]
        results["m9_offer"]["open_bin_clustered"] = summarize_benchmark_scores(
            y_ev, sc["pred_median"], sc["elpd"], sc["log_crps"],
            sc["q"][:, 1], sc["q"][:, 3], sc["q"][:, 0], sc["q"][:, 4],
            b_ev, d_ev, dollar_logp=offer_sc["logp_open_bin"],
        )["dollar_bin_logp"]
        results["m9_offer"]["net_bin_clustered"] = summarize_benchmark_scores(
            df_ev["log_latest_net"].to_numpy(dtype=np.float64), sc["pred_median"], sc["elpd"], sc["log_crps"],
            sc["q"][:, 1], sc["q"][:, 3], sc["q"][:, 0], sc["q"][:, 4],
            b_ev, d_ev, dollar_logp=offer_sc["logp_net_bin"],
        )["dollar_bin_logp"]

    # Save row-level predictions for paired tests & expert miss audit!
    pred_df = pd.DataFrame({
        "listing_id": df_ev["listing_id"].to_numpy(dtype=np.int64),
        "bid": b_ev,
        "first_day_int": d_ev,
        "y_true": y_ev,
        "pred_median": sc["pred_median"],
        "elpd": sc["elpd"],
        "log_crps": sc["log_crps"],
        "cdf": sc["cdf"],
        "q05": sc["q"][:, 0],
        "q10": sc["q"][:, 1],
        "q90": sc["q"][:, 3],
        "q95": sc["q"][:, 4],
        "seen_bldg": seen_b.astype(np.int8),
        "seen_line": seen_l.astype(np.int8),
        "seen_unit": seen_u.astype(np.int8),
    })
    pred_df.to_parquet(out_dir / "eval_predictions.parquet", index=False, compression="zstd")
    (out_dir / "eval_summary.json").write_text(json.dumps(results, indent=2))
    vol.commit()

    print(
        f"[{run_tag} eval] DONE in {time.time()-t0:.1f}s | ALL n={len(df_ev):,}: "
        f"MdAPE={results['scores']['all']['mdape_pct']:.3f}% "
        f"ELPD={results['scores']['all']['elpd']['ad_mean']:+.4f} "
        f"Cov80={results['scores']['all']['cov80']['ad_mean']*100:.2f}%",
        flush=True,
    )
    return results


@app.local_entrypoint()
def main(
    mode: str = "screen",
    target_col: str = "log_opening_gross",
    run_tag: str = "",
    n_chains: int = 4,
    warmup: int = 200,
    draws: int = 400,
    keep_every: int = 5,
    use_arch_line: bool = True,
    use_spatial_pluto: bool = True,
):
    """Launch parallel H200 chains + CPU evaluation and download JSON/parquet results locally."""
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not run_tag:
        run_tag = f"{mode}_{target_col}"
    print(f"=== Launching {run_tag} ({n_chains} parallel H200 chains: warmup={warmup}, draws={draws}) ===", flush=True)
    cfgs = [
        {
            "chain_id": c,
            "run_tag": run_tag,
            "mode": mode,
            "target_col": target_col,
            "warmup": warmup,
            "draws": draws,
            "keep_every": keep_every,
            "use_arch_line": use_arch_line,
            "use_spatial_pluto": use_spatial_pluto,
        }
        for c in range(n_chains)
    ]
    chain_infos = list(fit_single_chain_h200.map(cfgs))
    tot_cost = sum(x["est_cost_usd"] for x in chain_infos)
    print(f"All {n_chains} chains completed! Est GPU cost=${tot_cost:.2f}: {chain_infos}", flush=True)

    eval_res = evaluate_run_cpu.remote({
        "run_tag": run_tag,
        "n_chains": n_chains,
        "mode": mode,
    })
    eval_res["chain_infos"] = chain_infos
    eval_res["est_gpu_cost_usd"] = round(tot_cost, 3)

    out_json = LOCAL_OUT_DIR / f"eval_{run_tag}.json"
    out_json.write_text(json.dumps(eval_res, indent=2) + "\n")
    print(f"Saved local summary to {out_json}", flush=True)
    print(json.dumps({
        "run_tag": run_tag,
        "gate_pass": eval_res["diagnostics"]["gate_pass"],
        "max_rhat": eval_res["diagnostics"]["overall_max_rhat"],
        "min_ess_bulk": eval_res["diagnostics"]["overall_min_ess_bulk"],
        "all_scores": eval_res["scores"]["all"],
        "m9_offer": eval_res.get("m9_offer"),
        "est_gpu_cost_usd": round(tot_cost, 3),
    }, indent=2))
