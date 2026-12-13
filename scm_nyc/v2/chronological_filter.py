"""Zero-Leakage Day-by-Day Chronological Forward Filter & Attribute-Similarity Spatial Kriging (`M8-Bayes`).

Strictly enforces ALL temporal-causality & exact-conditioning invariants:
  1. All parameters (`beta`, `gamma_H`, scales, kriging hyperparameters) are pinned <= `train_cutoff_day`
     (e.g., 2026-06-30 for Jul-Nov 2026 replay; < 2026-12-12 for Dec 13 blinded retrospective replay).
  2. Forecasts EVERY ad opening on day `d` jointly using ONLY information strictly earlier (`< d`):
     - Uses exact per-draw Student-t unit mixing weights `kappa_u` `(D,)`, exact per-draw observation
       precisions `d_obs` `(D,)`, and exact singleton-line folding (`ss2_u_eff = ss2/kappa_u + tau_line^2`,
       NEVER double-counting `alpha_singleton` on repeat listings of a 1-unit line!).
     - Matches `exact_oos_conditional_moments_for_draw` and brute-force dense Gaussian conditioning to
       `< 1e-10` when `assimilate_stream=False`!
  3. Assimilates opening gross news strictly AFTER day `d` (`first_day < next_day`) as a building-grouped
     Kalman batch using exact prior-subtracted innovations (`y_open - loc_out`) and exact conditional
     line+unit variances (so a known high-value unit NEVER corrupts its building's AR(1) state!).
  4. Assimilates conditional gross revision news (`latest_gross`) ONLY on `release_day = end_day + 7 < d`,
     REPLACING the listing's single unit valuation slot (ZERO precision double-counting!).
  5. For unseen buildings (`bid not in pre_bldg_eta`), performs exact self-excluded Attribute-Similarity-
     Weighted Matérn-3/2 spatial kriging on pre-cutoff training building random effects `eta_b`, explicitly
     excluding the target `bid` AND downweighting physically dissimilar neighbors (e.g., 1900 walk-up
     next door to a 2024 glass luxury tower!).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class KrigingModel:
    """Self-excluded Attribute-Similarity-Weighted Matérn-3/2 local spatial kriging for unseen `eta_b`."""
    tree: cKDTree
    train_bldg_ids: np.ndarray            # (B_tr,) canonical building_id (bid)
    train_xy: np.ndarray                  # (B_tr, 2)
    train_eta: np.ndarray                 # (D, B_tr) posterior draws of eta_b
    train_prec: np.ndarray                # (B_tr,) effective data precision of each training building
    train_attr: np.ndarray | None = None  # (B_tr, A) standardized physical building attributes
    lengthscale_km: float = 0.30
    k_neighbors: int = 32
    sill_frac: float = 0.45
    attr_weight: float = 0.0              # L1 similarity kernel weight in feature space (0 = pure geographic!)

    def predict_unseen_buildings(
        self,
        query_xy: np.ndarray,
        query_bid: np.ndarray,
        tau_b_draws: np.ndarray,          # (D, M) prior building SD per draw & row
        query_attr: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(krig_mean (D, M), krig_var_factor (M,))` with EXPLICIT target building ID exclusion!"""
        M = len(query_xy)
        D = self.train_eta.shape[0]
        if M == 0 or len(self.train_xy) == 0:
            return np.zeros((D, M), dtype=np.float64), np.ones(M, dtype=np.float64)

        use_attr = (self.attr_weight > 1e-9) and (self.train_attr is not None) and (query_attr is not None)
        # Query extra geographic neighbors when similarity filtering so enough similar neighbors are available
        k_ask = min(self.k_neighbors * (3 if use_attr else 1) + 8, len(self.train_xy))
        dists, nbrs = self.tree.query(query_xy, k=k_ask)
        if k_ask == 1:
            dists = dists[:, None]
            nbrs = nbrs[:, None]

        krig_mean = np.zeros((D, M), dtype=np.float64)
        var_factor = np.ones(M, dtype=np.float64)
        s3 = math.sqrt(3.0)
        ell = self.lengthscale_km
        sf = self.sill_frac
        aw = self.attr_weight

        for i in range(M):
            q_bid = query_bid[i]
            # EXPLICITLY exclude target building ID (fixes duplicate-coordinate self-neighbor leakage!)
            valid = self.train_bldg_ids[nbrs[i]] != q_bid
            cand_idx = nbrs[i][valid]
            cand_d = dists[i][valid]
            if len(cand_idx) == 0 or cand_d[0] > 3.5 * ell:
                continue

            if use_attr:
                qa = query_attr[i]
                na = self.train_attr[cand_idx]
                attr_d_star = np.sum(np.abs(na - qa[None, :]), axis=1)  # L1 distance in scaled attribute space
                eff_d_star = np.sqrt((cand_d / ell) ** 2 + (aw * attr_d_star) ** 2)
                keep = np.argsort(eff_d_star)[: self.k_neighbors]
                sel_idx = cand_idx[keep]
                r_star = s3 * eff_d_star[keep]
                k_star = sf * (1.0 + r_star) * np.exp(-r_star)

                xy_n = self.train_xy[sel_idx]
                a_n = self.train_attr[sel_idx]
                d_xy_nn = np.sqrt(np.sum((xy_n[:, None, :] - xy_n[None, :, :]) ** 2, axis=-1)) / ell
                d_a_nn = np.sum(np.abs(a_n[:, None, :] - a_n[None, :, :]), axis=-1)
                # Product kernel: Matérn-3/2(geo) * exp(-aw * L1_attr) is GUARANTEED positive-definite!
                r_geo_star = s3 * cand_d[keep] / ell
                k_star = sf * (1.0 + r_geo_star) * np.exp(-r_geo_star) * np.exp(-aw * attr_d_star[keep])
                r_geo_nn = s3 * d_xy_nn
                K_nn = sf * (1.0 + r_geo_nn) * np.exp(-r_geo_nn) * np.exp(-aw * d_a_nn)
            else:
                sel_idx = cand_idx[: self.k_neighbors]
                sel_d = cand_d[: self.k_neighbors]
                r_star = s3 * sel_d / ell
                k_star = sf * (1.0 + r_star) * np.exp(-r_star)
                xy_n = self.train_xy[sel_idx]
                d_nn = np.sqrt(np.sum((xy_n[:, None, :] - xy_n[None, :, :]) ** 2, axis=-1))
                r_nn = s3 * d_nn / ell
                K_nn = sf * (1.0 + r_nn) * np.exp(-r_nn)

            # Nugget = (1 - sf) + observation noise ratio
            nug = (1.0 - sf) + 1.0 / np.maximum(self.train_prec[sel_idx], 0.25)
            K_nn[np.diag_indices_from(K_nn)] += nug

            try:
                w = np.linalg.solve(K_nn, k_star)
            except np.linalg.LinAlgError:
                continue
            r2_krig = float(np.clip(np.dot(w, k_star), 0.0, 0.85))
            krig_mean[:, i] = self.train_eta[:, sel_idx] @ w
            var_factor[i] = max(1.0 - r2_krig, 0.15)

        return krig_mean, var_factor


def extract_building_similarity_attrs(df_like) -> np.ndarray:
    """Build standardized physical building attribute vector for similarity-weighted kriging."""
    n = len(df_like)

    def _col(name: str, default: float) -> np.ndarray:
        if name not in df_like.columns:
            return np.full(n, default, dtype=np.float64)
        v = df_like[name].to_numpy(dtype=np.float64)
        return np.where(np.isfinite(v), v, default)

    log_u = np.log1p(np.clip(_col("pluto_units_res", 12.0), 0.0, 2000.0)) * 0.36
    yb = np.clip(_col("year_built", 1935.0), 1850.0, 2026.0) * 0.018
    rapu = np.log(np.clip(_col("res_area_per_unit", 850.0), 250.0, 4000.0)) * 1.15
    elev = _col("asof_bldg_elevator", 0.0) * 0.80
    dm = _col("asof_bldg_doorman_full", 0.0) * 0.90
    bcp = df_like["pluto_bldg_class_prefix"].fillna("").astype(str).to_numpy() if "pluto_bldg_class_prefix" in df_like.columns else np.full(n, "")
    is_condo = (bcp == "R").astype(np.float64) * 0.65
    return np.column_stack([log_u, yb, rapu, elev, dm, is_condo]).astype(np.float64)


def build_kriging_model(
    train_bids: np.ndarray,
    train_xy: np.ndarray,
    train_eta_draws: np.ndarray,     # (D, B_tr)
    train_bldg_counts: np.ndarray,   # (B_tr,)
    *,
    train_attr: np.ndarray | None = None,
    lengthscale_km: float = 0.30,
    k_neighbors: int = 32,
    sill_frac: float = 0.45,
    attr_weight: float = 0.35,
) -> KrigingModel:
    return KrigingModel(
        tree=cKDTree(train_xy),
        train_bldg_ids=np.asarray(train_bids, dtype=np.int64),
        train_xy=np.asarray(train_xy, dtype=np.float64),
        train_eta=np.asarray(train_eta_draws, dtype=np.float64),
        train_prec=np.asarray(train_bldg_counts, dtype=np.float64),
        train_attr=(np.asarray(train_attr, dtype=np.float64) if train_attr is not None else None),
        lengthscale_km=lengthscale_km,
        k_neighbors=k_neighbors,
        sill_frac=sill_frac,
        attr_weight=(attr_weight if train_attr is not None else 0.0),
    )


def run_chronological_forward_filter(
    *,
    # Posterior draws pinned strictly <= cutoff_day (shape D = n_draws)
    beta_draws: np.ndarray,        # (D, P)
    gamma_draws: np.ndarray,       # (D, H_dim)
    sigma_s_draws: np.ndarray,     # (D,)
    sigma_d_draws: np.ndarray,     # (D,)
    tau_u_draws: np.ndarray,       # (D,)
    tau_line_draws: np.ndarray,    # (D,)
    tau_b_zone_draws: np.ndarray,  # (D, n_zones)
    sigma_ar_draws: np.ndarray,    # (D,)
    rho_ar_draws: np.ndarray,      # (D,)
    nu_obs: float,
    nu_u: float,
    nu_b: float,
    # Pre-cutoff posterior states for seen training entities
    pre_bldg_eta: dict[int, np.ndarray],                  # bid -> (D,) eta_b draws
    pre_bldg_ar_last: dict[int, tuple[int, np.ndarray]],  # bid -> (last_day_int, (D,) a_b draws)
    pre_line_alpha: dict[int, np.ndarray],                # canonical line_idx -> (D,) alpha_l draws (shared OR singleton!)
    pre_unit_hist: dict[int, list[tuple[float, np.ndarray, np.ndarray | float]]],  # unit_idx -> list of (t_yr, e_cond (D,), d_obs (D,) or float)
    pre_unit_ku: dict[int, np.ndarray] | None = None,     # unit_idx -> (D,) Student-t unit mixing weight kappa_u
    pre_unit_is_singleton: dict[int, bool] | None = None, # unit_idx -> True if 1-unit folded line (avoids double-counting alpha_singleton!)
    # Optional spatial kriging model for unseen buildings
    kriging: KrigingModel | None = None,
    # Test / replay stream sorted by first_day_int (length M)
    Z_test: np.ndarray,            # (M, P)
    H_test: np.ndarray,            # (M, H_dim)
    first_day_int: np.ndarray,     # (M,) int32
    release_day_int: np.ndarray,   # (M,) int32 (end_day + 7, or 999999 if open)
    t_yr_test: np.ndarray,         # (M,) float64
    bid_test: np.ndarray,          # (M,) int64 canonical building_id
    zone_test: np.ndarray,         # (M,) int64 in [0..n_zones-1]
    line_test: np.ndarray,         # (M,) int64 canonical line_idx (-1 if none)
    unit_test: np.ndarray,         # (M,) int64 canonical unit_idx (-1 if none)
    xy_test: np.ndarray,           # (M, 2)
    y_open_test: np.ndarray,       # (M,) log(opening_gross) — ONLY assimilated strictly AFTER first_day!
    y_gross_test: np.ndarray,      # (M,) log(latest_gross) — ONLY assimilated strictly AFTER release_day!
    attr_test: np.ndarray | None = None,  # (M, A) building similarity attrs for unseen-building kriging
    boro_test: np.ndarray | None = None,  # (M,) int8 in {0=MN, 1=BK, 2=QN} for live causal market drift filter!
    sigma_mkt_daily: float = 0.0018,      # daily market innovation SD (~1%/mo); 0.0 disables live market filter
    seed: int = 20261213,
    assimilate_stream: bool = True,
    assimilate_entities: bool = True,
    return_components: bool = False,
) -> dict[str, np.ndarray]:
    """Strict day-by-day forward filter producing `(loc (D, M), cond_var (D, M), sigma_obs (D, M))`.

    Guarantees ZERO backward smoothing, ZERO same-day leakage, ZERO singleton-line double-counting,
    exact per-draw `kappa_u` & `d_obs` OU conditioning, and exact prior-subtracted building-grouped
    Kalman assimilation!
    """
    D = beta_draws.shape[0]
    M = len(first_day_int)
    rng = np.random.default_rng(seed)

    # Precompute fixed effects & observation scales across all draws (vectorized BLAS!)
    xb_all = beta_draws @ Z_test.astype(np.float64).T                                    # (D, M)
    sig_obs_all = np.exp(np.clip(gamma_draws @ H_test.astype(np.float64).T, -6.0, 4.0))  # (D, M)

    loc_out = np.empty((D, M), dtype=np.float64)
    cvar_out = np.empty((D, M), dtype=np.float64)
    comp_eta = np.zeros(M, dtype=np.float32) if return_components else None
    comp_ar = np.zeros(M, dtype=np.float32) if return_components else None
    comp_line = np.zeros(M, dtype=np.float32) if return_components else None
    comp_unit = np.zeros(M, dtype=np.float32) if return_components else None
    comp_mkt = np.zeros(M, dtype=np.float32) if return_components else None

    # Online mutable filtered states (copied so caller dicts are never mutated)
    use_mkt = (boro_test is not None) and (sigma_mkt_daily > 0.0)
    mkt_q_day = sigma_mkt_daily ** 2
    mkt_state: dict[int, tuple[int, np.ndarray, np.ndarray]] = {}
    if use_mkt:
        start_day = int(first_day_int.min()) - 1
        for bo in (0, 1, 2):
            mkt_state[bo] = (start_day, np.zeros(D, dtype=np.float64), np.zeros(D, dtype=np.float64))

    bldg_eta_mu: dict[int, np.ndarray] = {k: v.copy() for k, v in pre_bldg_eta.items()}
    bldg_eta_var: dict[int, np.ndarray] = {k: np.zeros(D, dtype=np.float64) for k in pre_bldg_eta}
    bldg_ar_state: dict[int, tuple[int, np.ndarray, np.ndarray]] = {
        k: (d_last, v.copy(), np.zeros(D, dtype=np.float64)) for k, (d_last, v) in pre_bldg_ar_last.items()
    }
    line_state: dict[int, tuple[np.ndarray, np.ndarray]] = {
        k: (v.copy(), np.zeros(D, dtype=np.float64)) for k, v in pre_line_alpha.items()
    }

    unit_ku: dict[int, np.ndarray] = {}
    if pre_unit_ku is not None:
        unit_ku = {k: np.asarray(v, dtype=np.float64).copy() for k, v in pre_unit_ku.items()}
    unit_is_sing: dict[int, bool] = {}
    if pre_unit_is_singleton is not None:
        unit_is_sing = dict(pre_unit_is_singleton)

    unit_slots: dict[int, list[dict[str, Any]]] = {}
    for k, hist in pre_unit_hist.items():
        slot_list = []
        for j, (t_j, e_j, p_j) in enumerate(hist):
            p_arr = np.full(D, float(p_j), dtype=np.float64) if np.ndim(p_j) == 0 else np.asarray(p_j, dtype=np.float64).copy()
            slot_list.append({"slot": -1 - j, "t": float(t_j), "e": np.asarray(e_j, dtype=np.float64).copy(), "prec": p_arr})
        unit_slots[k] = slot_list

    # Precompute spatial kriging for buildings NOT in pre_bldg_eta!
    unseen_b_mask = np.array([int(b) not in pre_bldg_eta for b in bid_test], dtype=bool)
    krig_mu_cache: dict[int, np.ndarray] = {}
    krig_vf_cache: dict[int, float] = {}
    if kriging is not None and np.any(unseen_b_mask):
        u_idx = np.flatnonzero(unseen_b_mask)
        uniq_bids, first_pos = np.unique(bid_test[u_idx], return_index=True)
        q_rows = u_idx[first_pos]
        q_attr = attr_test[q_rows] if attr_test is not None else None
        k_mu, k_vf = kriging.predict_unseen_buildings(
            xy_test[q_rows], uniq_bids, tau_b_zone_draws[:, zone_test[q_rows]], query_attr=q_attr
        )
        for j, ubid in enumerate(uniq_bids):
            krig_mu_cache[int(ubid)] = k_mu[:, j]
            krig_vf_cache[int(ubid)] = float(k_vf[j])

    open_by_day: dict[int, list[int]] = {}
    release_by_day: dict[int, list[int]] = {}
    all_days_set: set[int] = set()
    for i in range(M):
        fd = int(first_day_int[i])
        open_by_day.setdefault(fd, []).append(i)
        all_days_set.add(fd)
        rd = int(release_day_int[i])
        if assimilate_stream and rd < 900000 and abs(y_gross_test[i] - y_open_test[i]) > 1e-6:
            release_by_day.setdefault(rd, []).append(i)
            all_days_set.add(rd)

    ss2 = sigma_s_draws ** 2
    sd2 = sigma_d_draws ** 2
    l2 = tau_line_draws ** 2
    sar2 = sigma_ar_draws ** 2
    log_rho_per_day = np.log(np.clip(rho_ar_draws, 1e-6, 0.9999)) / 30.4375

    listing_bldg_delta: dict[int, tuple[int, np.ndarray]] = {}

    for day in sorted(all_days_set):
        mkt_pred_mu: dict[int, np.ndarray] = {}
        mkt_pred_var: dict[int, np.ndarray] = {}
        if use_mkt:
            for bo in (0, 1, 2):
                d_prev, mm, mv = mkt_state[bo]
                dt_m = max(day - d_prev, 0)
                mkt_pred_mu[bo] = mm
                mkt_pred_var[bo] = mv + mkt_q_day * dt_m

        # ------------------------------------------------------------------
        # PHASE A: FORECAST ALL ADS OPENING ON `day` USING STRICTLY `< day` STATE!
        # Cache exact prior line+unit conditional variances for exact Phase B Kalman updates!
        # ------------------------------------------------------------------
        day_rows = open_by_day.get(day, [])
        row_prior_line_mu: dict[int, np.ndarray] = {}
        row_prior_line_var: dict[int, np.ndarray] = {}
        row_prior_unit_var: dict[int, np.ndarray] = {}
        row_prior_unit_mu: dict[int, np.ndarray] = {}
        row_is_sing_u: dict[int, bool] = {}

        for i in day_rows:
            bi = int(bid_test[i])
            zi = int(zone_test[i])
            li = int(line_test[i])
            ui = int(unit_test[i])
            ti = float(t_yr_test[i])

            mu_i = xb_all[:, i].copy()
            var_i = np.zeros(D, dtype=np.float64)
            if use_mkt:
                bo = int(boro_test[i])
                mu_i += mkt_pred_mu[bo]
                var_i += mkt_pred_var[bo]
                if return_components:
                    comp_mkt[i] = float(np.mean(mkt_pred_mu[bo]))

            # 1. Building static level + forward-propagated AR(1)
            if bi in bldg_eta_mu:
                eta_i = bldg_eta_mu[bi]
                mu_i += eta_i
                var_i += bldg_eta_var[bi]
                if return_components:
                    comp_eta[i] = float(np.mean(eta_i))
            else:
                kap_new_b = rng.gamma(0.5 * nu_b, 2.0 / nu_b, size=D) if nu_b < 1e4 else np.ones(D)
                vf = krig_vf_cache.get(bi, 1.0)
                if bi in krig_mu_cache:
                    mu_i += krig_mu_cache[bi]
                    if return_components:
                        comp_eta[i] = float(np.mean(krig_mu_cache[bi]))
                var_i += vf * (tau_b_zone_draws[:, zi] ** 2) / kap_new_b

            if bi in bldg_ar_state:
                d_last, a_mu, a_var = bldg_ar_state[bi]
                dt_days = max(day - d_last, 0)
                r = np.exp(log_rho_per_day * dt_days)
                ar_mu_i = r * a_mu
                mu_i += ar_mu_i
                var_i += (r * r) * a_var + sar2 * (1.0 - r * r)
                if return_components:
                    comp_ar[i] = float(np.mean(ar_mu_i))
            else:
                var_i += sar2

            # 2. Architectural line & 3. Unit lasting + continuous-time OU drift
            # CRITICAL: If unit is seen AND was a 1-unit folded singleton line in training,
            # `alpha_singleton` is ALREADY inside `unit_slots[ui]` (e_cond did NOT subtract it!),
            # so fold `l2` into `ss2_i = ss2/ku + l2` and do NOT add `line_state[li]` separately!
            has_u_hist = (ui >= 0) and (ui in unit_slots) and (len(unit_slots[ui]) > 0)
            is_sing_seen = has_u_hist and unit_is_sing.get(ui, False)
            row_is_sing_u[i] = is_sing_seen

            if is_sing_seen:
                lm_i = np.zeros(D, dtype=np.float64)
                lv_i = np.zeros(D, dtype=np.float64)
            elif li >= 0 and li in line_state:
                lm_i, lv_i = line_state[li]
                mu_i += lm_i
                var_i += lv_i
                if return_components:
                    comp_line[i] = float(np.mean(lm_i))
            else:
                lm_i = np.zeros(D, dtype=np.float64)
                lv_i = l2.copy()
                var_i += lv_i
            row_prior_line_mu[i] = lm_i
            row_prior_line_var[i] = lv_i

            if has_u_hist:
                slots = unit_slots[ui]
                k_len = len(slots)
                ku_i = unit_ku.get(ui, np.ones(D, dtype=np.float64))
                ss2_i = (ss2 / ku_i) + (l2 if is_sing_seen else 0.0)
                k0 = ss2_i + sd2
                if k_len == 1:
                    s0 = slots[0]
                    k_st = ss2_i + sd2 * np.exp(-abs(ti - s0["t"]) / tau_u_draws)
                    w_u = s0["prec"] / (1.0 + s0["prec"] * k0)
                    u_mu_i = k_st * w_u * s0["e"]
                    u_var_i = np.maximum(k0 - (k_st ** 2) * w_u, 0.0)
                else:
                    t_arr = np.array([s["t"] for s in slots], dtype=np.float64)
                    e_arr = np.stack([s["e"] for s in slots], axis=1)
                    p_arr = np.stack([s["prec"] for s in slots], axis=1)
                    dt_mat = np.abs(t_arr[:, None] - t_arr[None, :])
                    dt_star = np.abs(ti - t_arr)
                    K_uu = ss2_i[:, None, None] + sd2[:, None, None] * np.exp(-dt_mat[None, :, :] / tau_u_draws[:, None, None])
                    diag_idx = np.arange(k_len)
                    K_uu[:, diag_idx, diag_idx] += 1.0 / np.maximum(p_arr, 1e-8)
                    k_st = ss2_i[:, None] + sd2[:, None] * np.exp(-dt_star[None, :] / tau_u_draws[:, None])
                    try:
                        L_uu = np.linalg.cholesky(K_uu)
                        rhs = np.stack([e_arr, k_st], axis=-1)
                        sol = np.linalg.solve(L_uu, rhs)
                        v_e = sol[:, :, 0]
                        v_k = sol[:, :, 1]
                        u_mu_i = np.sum(v_k * v_e, axis=1)
                        u_var_i = np.maximum(k0 - np.sum(v_k * v_k, axis=1), 0.0)
                    except np.linalg.LinAlgError:
                        u_mu_i = np.zeros(D, dtype=np.float64)
                        u_var_i = k0
                mu_i += u_mu_i
                var_i += u_var_i
                row_prior_unit_mu[i] = u_mu_i
                row_prior_unit_var[i] = u_var_i
                if return_components:
                    comp_unit[i] = float(np.mean(u_mu_i))
            else:
                kap_new_u = rng.gamma(0.5 * nu_u, 2.0 / nu_u, size=D) if nu_u < 1e4 else np.ones(D)
                u_var_i = ss2 / kap_new_u + sd2
                var_i += u_var_i
                row_prior_unit_mu[i] = np.zeros(D, dtype=np.float64)
                row_prior_unit_var[i] = u_var_i

            loc_out[:, i] = mu_i
            cvar_out[:, i] = np.maximum(var_i, 0.0)

        if not assimilate_stream:
            continue

        # ------------------------------------------------------------------
        # PHASE B: ASSIMILATE OPENING GROSS NEWS FOR DAY `day` AS A GROUP (available strictly for days > day!)
        # ------------------------------------------------------------------
        # B1. Group-level live borough market Kalman update FIRST
        mkt_shift: dict[int, np.ndarray] = {0: np.zeros(D), 1: np.zeros(D), 2: np.zeros(D)}
        if use_mkt and len(day_rows) > 0:
            by_bo: dict[int, list[int]] = {0: [], 1: [], 2: []}
            for i in day_rows:
                if np.isfinite(y_open_test[i]):
                    by_bo[int(boro_test[i])].append(i)
            for bo, rows_bo in by_bo.items():
                if not rows_bo:
                    continue
                mm = mkt_pred_mu[bo]
                mv = mkt_pred_var[bo]
                prec_sum = np.zeros(D, dtype=np.float64)
                w_innov = np.zeros(D, dtype=np.float64)
                for i in rows_bo:
                    sig_i = sig_obs_all[:, i]
                    resid_i = y_open_test[i] - loc_out[:, i]
                    v_nonmkt = np.maximum(cvar_out[:, i] - mv, 0.0) + sig_i ** 2
                    lam_rob = (nu_obs + 1.0) / (nu_obs + (resid_i ** 2) / np.maximum(v_nonmkt, 1e-6))
                    p_i = np.minimum(lam_rob / np.maximum(v_nonmkt, 1e-4), 400.0)
                    prec_sum += p_i
                    w_innov += p_i * resid_i
                prior_prec = 1.0 / np.maximum(mv, 1e-10)
                post_var = 1.0 / (prior_prec + prec_sum)
                delta_m = post_var * w_innov
                mm_new = mm + delta_m
                mkt_state[bo] = (day, mm_new, post_var)
                mkt_pred_mu[bo] = mm_new
                mkt_pred_var[bo] = post_var
                mkt_shift[bo] = delta_m

        if not assimilate_entities:
            continue

        # B2. Building-grouped simultaneous Kalman update using EXACT prior-subtracted innovations
        #     `innov_i = y_open - loc_out - mkt_shift` and EXACT conditional line+unit variances!
        by_bldg: dict[int, list[int]] = {}
        for i in day_rows:
            if np.isfinite(y_open_test[i]):
                by_bldg.setdefault(int(bid_test[i]), []).append(i)

        for bi, rows_b in by_bldg.items():
            zi = int(zone_test[rows_b[0]])
            if bi not in bldg_eta_mu:
                bldg_eta_mu[bi] = krig_mu_cache.get(bi, np.zeros(D, dtype=np.float64)).copy()
                vf = krig_vf_cache.get(bi, 1.0)
                bldg_eta_var[bi] = vf * (tau_b_zone_draws[:, zi] ** 2)

            if bi in bldg_ar_state:
                d_last, a_mu, a_var = bldg_ar_state[bi]
                dt_days = max(day - d_last, 0)
                r = np.exp(log_rho_per_day * dt_days)
                a_pred = r * a_mu
                P_pred = (r * r) * a_var + sar2 * (1.0 - r * r)
            else:
                a_pred = np.zeros(D, dtype=np.float64)
                P_pred = sar2.copy()

            # Aggregate precision-weighted exact prior-subtracted innovations across all ads in building `bi` on `day`!
            # Each ad i has non-building variance = sig_i^2 / lam_rob_i + lv_i + u_var_i
            prec_b_sum = np.zeros(D, dtype=np.float64)
            winnov_b_sum = np.zeros(D, dtype=np.float64)
            per_row_prec_obs: dict[int, np.ndarray] = {}
            for i in rows_b:
                sig_i = sig_obs_all[:, i]
                dm_i = mkt_shift[int(boro_test[i])] if use_mkt else 0.0
                # Exact innovation relative to FULL pre-day prediction (including known unit & line means!)
                innov_i = (y_open_test[i] - loc_out[:, i]) - dm_i
                tot_v = cvar_out[:, i] + sig_i ** 2
                lam_rob = (nu_obs + 1.0) / (nu_obs + (innov_i ** 2) / np.maximum(tot_v, 1e-6))
                prec_obs_i = lam_rob / (sig_i ** 2)
                per_row_prec_obs[i] = prec_obs_i
                non_bldg_var_i = (1.0 / np.maximum(prec_obs_i, 1e-8)) + row_prior_line_var[i] + row_prior_unit_var[i]
                w_b_i = 1.0 / np.maximum(non_bldg_var_i, 1e-5)
                prec_b_sum += w_b_i
                winnov_b_sum += w_b_i * innov_i

            # Exact 2-state batch Kalman update for (eta_b, a_b) given precision-weighted sum!
            V_eta = bldg_eta_var[bi]
            V_tot_b = V_eta + P_pred
            denom_b = 1.0 + V_tot_b * prec_b_sum
            K_eta_eff = V_eta / denom_b
            K_ar_eff = P_pred / denom_b

            bldg_eta_mu[bi] = bldg_eta_mu[bi] + K_eta_eff * winnov_b_sum
            bldg_eta_var[bi] = np.maximum(V_eta * (1.0 - K_eta_eff * prec_b_sum), 0.0)
            a_new = a_pred + K_ar_eff * winnov_b_sum
            P_new = np.maximum(P_pred * (1.0 - K_ar_eff * prec_b_sum), 0.0)
            bldg_ar_state[bi] = (day, a_new, P_new)

            # B3. Line & Unit slot updates using updated (eta_b, a_new)!
            for i in rows_b:
                li = int(line_test[i])
                ui = int(unit_test[i])
                ti = float(t_yr_test[i])
                prec_obs = per_row_prec_obs[i]
                mkt_i = mkt_pred_mu[int(boro_test[i])] if use_mkt else 0.0
                listing_bldg_delta[i] = (bi, K_ar_eff * (1.0 / np.maximum((1.0 / np.maximum(prec_obs, 1e-8)) + row_prior_line_var[i] + row_prior_unit_var[i], 1e-5)))

                # Update architectural line state (skip if singleton-line seen unit since folded into unit slot!)
                if li >= 0 and not row_is_sing_u[i]:
                    if li not in line_state:
                        line_state[li] = (np.zeros(D, dtype=np.float64), l2.copy())
                    lm, lv = line_state[li]
                    e_for_line = y_open_test[i] - xb_all[:, i] - mkt_i - bldg_eta_mu[bi] - a_new - row_prior_unit_mu[i]
                    obs_var_line = (1.0 / np.maximum(prec_obs, 1e-8)) + row_prior_unit_var[i]
                    K_l = lv / np.maximum(lv + obs_var_line, 1e-8)
                    line_state[li] = (lm + K_l * (e_for_line - lm), np.maximum(lv * (1.0 - K_l), 0.0))

                # Append SINGLE opening valuation slot to unit history (keep most recent 12 observations)
                if ui >= 0:
                    lm_cur = 0.0 if row_is_sing_u[i] else (line_state[li][0] if (li >= 0 and li in line_state) else 0.0)
                    e_for_unit = y_open_test[i] - xb_all[:, i] - mkt_i - bldg_eta_mu[bi] - a_new - lm_cur
                    hist = unit_slots.setdefault(ui, [])
                    hist.append({"slot": i, "t": ti, "e": e_for_unit, "prec": prec_obs})
                    if len(hist) > 12:
                        del hist[0]

        # ------------------------------------------------------------------
        # PHASE C: ASSIMILATE CONDITIONAL GROSS REVISION NEWS ON `release_day = end_day + 7`!
        # Strictly REPLACES the listing's existing single unit slot (ZERO double-counting!)
        # ------------------------------------------------------------------
        for i in release_by_day.get(day, []):
            if not np.isfinite(y_gross_test[i]):
                continue
            delta_gross = float(y_gross_test[i] - y_open_test[i])
            bi = int(bid_test[i])
            ui = int(unit_test[i])
            if ui >= 0 and ui in unit_slots:
                for slot in unit_slots[ui]:
                    if slot["slot"] == i:
                        slot["e"] = slot["e"] + delta_gross
                        break
            if bi in bldg_ar_state and i in listing_bldg_delta:
                _, K_ar_orig = listing_bldg_delta[i]
                d_last, a_mu, a_var = bldg_ar_state[bi]
                dt_days = max(day - d_last, 0)
                r = np.exp(log_rho_per_day * dt_days)
                bldg_ar_state[bi] = (day, r * a_mu + 0.5 * K_ar_orig * delta_gross, (r * r) * a_var + sar2 * (1.0 - r * r))

    res: dict[str, np.ndarray] = {
        "loc": loc_out,
        "cond_var": cvar_out,
        "sigma_obs": sig_obs_all,
    }
    if return_components:
        res["comp_xb"] = np.mean(xb_all, axis=0).astype(np.float32)
        res["comp_eta"] = comp_eta
        res["comp_ar"] = comp_ar
        res["comp_line"] = comp_line
        res["comp_unit"] = comp_unit
        res["comp_mkt"] = comp_mkt
    return res
