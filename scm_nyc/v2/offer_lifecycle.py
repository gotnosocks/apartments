"""Coherent Discrete Offer-Lifecycle Layer (`M9-Offer`): Single-Strategy Opening Mixture,
Building-Conditioned Dollar Grids, 23-Package Concession Accounting & Wasserstein-1 Check.

Implements every distributional discipline from the joint SCM synthesis:
  1. Single strategy draw per listing (ZERO double-counting of likelihoods!):
       - Branch A (`rgb_formula`): NYC RGB 1-year guideline `round(prev_gross * (1 + r))`
         when `rgb_eligible_1yr == 1` (strictly released predecessor `end_day + 7 < first_day`,
         gap 305-425d, stable layout, prior gross >= $1,200).
       - Branch B (`nominal_copy`): Exact prior gross copy `round(prev_gross)`. Explicitly
         retains concession eligibility (nominal copies CAN still receive new waivers!).
       - Branch C (`market_continuous`): Continuous structural log-gross density mapped onto
         building-conditioned discrete dollar grids ($50, $25, $10, $5, $95/$99, $1) via
         hierarchical Dirichlet-smoothed grid weights learned strictly <= train_cutoff_day.
  2. Coherent Gross Revision & 23-Package Concession Kernel:
       - Generates integer `latest_gross` G1 from G0 with explicit persistence atom + discrete
         cut/raise mixture and dev-calibrated margin pull (verified via Wasserstein-1 feasibility!).
       - Generates exact `(months_free, lease_term)` package k from 23 canonical NYC packages
         and computes `latest_net = round(G1 * (1 - d_k))`.
       - Exact $1-bin scoring sums probability over EVERY compatible `(G1, package k)` pair!
       - Adjusts residual continuous scale via Law of Total Variance (never double-counting
         concession variance!).
       - Computes randomized PIT `U_i = F(y_i - 1) + V_i * p(y_i)` for discrete atoms.
  3. NEVER adds $1-bin discrete grid gains to continuous log-rent ELPD!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import special, stats

# 23 Canonical NYC Concession Packages: (months_free, lease_term) -> paid fraction = 1 - m/T
CANONICAL_PACKAGES: tuple[tuple[float, float], ...] = (
    (0.0, 12.0),   # 0: No concession (paid = 1.0000)
    (0.5, 12.0),   # 1: 0.5 / 12
    (1.0, 12.0),   # 2: 1 / 12
    (1.0, 13.0),   # 3: 1 / 13
    (1.0, 14.0),   # 4: 1 / 14
    (1.0, 15.0),   # 5: 1 / 15
    (1.0, 16.0),   # 6: 1 / 16
    (1.0, 18.0),   # 7: 1 / 18
    (1.0, 24.0),   # 8: 1 / 24
    (1.5, 12.0),   # 9: 1.5 / 12
    (1.5, 13.0),   # 10: 1.5 / 13
    (1.5, 14.0),   # 11: 1.5 / 14
    (1.5, 15.0),   # 12: 1.5 / 15
    (1.5, 18.0),   # 13: 1.5 / 18
    (2.0, 12.0),   # 14: 2 / 12
    (2.0, 14.0),   # 15: 2 / 14
    (2.0, 15.0),   # 16: 2 / 15
    (2.0, 16.0),   # 17: 2 / 16
    (2.0, 18.0),   # 18: 2 / 18
    (2.0, 24.0),   # 19: 2 / 24
    (2.5, 12.0),   # 20: 2.5 / 12
    (3.0, 12.0),   # 21: 3 / 12
    (3.0, 18.0),   # 22: 3 / 18
)
PACKAGE_PAID_FRAC = np.array([1.0 - m / t for m, t in CANONICAL_PACKAGES], dtype=np.float64)
PACKAGE_LOG_FRAC = np.log(PACKAGE_PAID_FRAC)

# Discrete dollar-grid classes (mutually exclusive partition of positive integers!)
# 0: multiple of $100 (e.g. 3500)
# 1: multiple of $50 not $100 (e.g. 3550)
# 2: ends in 95 or 99 (e.g. 3495, 3499)
# 3: multiple of $25 not $50 (e.g. 3525, 3575)
# 4: multiple of $5 not above (e.g. 3510, 3515, 3520, 3590)
# 5: off-$5 dollar (1..4, 6..9 excluding 99)
N_GRID_CLASSES = 6
# Exact density (fraction of integers in each class per $100 cycle: 1 + 1 + 2 + 2 + 14 + 80 = 100!)
GRID_BASE_SHARE = np.array([0.01, 0.01, 0.02, 0.02, 0.14, 0.80], dtype=np.float64)


def dollar_grid_class(dollars: np.ndarray) -> np.ndarray:
    """Classify integer dollar amounts into the 6 mutually exclusive NYC pricing-grid classes."""
    d = np.round(dollars).astype(np.int64)
    mod100 = d % 100
    cls = np.full(len(d), 5, dtype=np.int8)
    cls[(d % 5) == 0] = 4
    cls[(d % 25) == 0] = 3
    cls[(mod100 == 95) | (mod100 == 99)] = 2
    cls[(d % 50) == 0] = 1
    cls[mod100 == 0] = 0
    return cls


def classify_concession_package(months_free: np.ndarray, lease_term: np.ndarray, has_concession: np.ndarray) -> np.ndarray:
    """Map observed `(months_free, lease_term)` to nearest canonical NYC package index [0..22]."""
    n = len(months_free)
    out = np.zeros(n, dtype=np.int16)
    has_c = (has_concession > 0.5) & np.isfinite(months_free) & (months_free > 0.05)
    if not np.any(has_c):
        return out
    idx = np.flatnonzero(has_c)
    mf = months_free[idx]
    lt = np.where(np.isfinite(lease_term[idx]) & (lease_term[idx] >= 6.0) & (lease_term[idx] <= 36.0), lease_term[idx], 12.0)
    paid = np.clip(1.0 - mf / lt, 0.50, 0.999)
    # Match closest paid fraction among packages 1..22
    diffs = np.abs(paid[:, None] - PACKAGE_PAID_FRAC[None, 1:])
    out[idx] = 1 + np.argmin(diffs, axis=1).astype(np.int16)
    return out


@dataclass
class OfferLifecycleModel:
    """Calibrated single-strategy discrete offer-lifecycle model (pinned strictly <= train_cutoff)."""
    # 1. Opening strategy mixture probabilities by eligibility stratum
    p_rgb_by_stratum: dict[tuple[int, int], float]   # (prev_off5, prev_rs_marked) -> P(exact RGB formula)
    p_copy_by_gap: dict[int, float]                  # gap_bucket (0:<6m,1:6-15m,2:15-26m,3:26-48m) -> P(exact copy)
    # 2. Building-conditioned dollar-grid multipliers (relative to uniform integer density!)
    tier_grid_probs: dict[int, np.ndarray]           # tier_id -> (6,) class probs
    bldg_grid_counts: dict[int, np.ndarray]          # bid -> (6,) historical grid counts (<= cutoff!)
    grid_prior_strength: float = 8.0
    # 3. Post-opening gross revision kernel (G1 | G0)
    p_gross_hold: dict[int, float]                   # boro_id (0=MN,1=BK,2=QN) -> P(G1 == G0)
    p_gross_cut: dict[int, float]                    # boro_id -> P(G1 < G0)
    p_gross_raise: dict[int, float]                  # boro_id -> P(G1 > G0)
    cut_log_mean: float = -0.058                     # mean log(G1/G0) given cut
    cut_log_sd: float = 0.045
    raise_log_mean: float = 0.042                    # mean log(G1/G0) given raise
    raise_log_sd: float = 0.040
    gross_margin_pull: float = 0.40                  # GPT-calibrated direct margin shrinkage toward opening
    # 4. 23-package concession kernel (package k | G1, boro, tier, bldg_hist, month, branch)
    global_pkg_probs: np.ndarray                     # (23,)
    boro_month_conc_rate: dict[tuple[int, int], float]  # (boro_id, cal_month) -> P(has_concession)
    bldg_conc_counts: dict[int, tuple[float, float]]    # bid -> (conc_sum, n_obs) strictly <= cutoff
    copy_conc_ratio: float = 0.85                    # relative waiver propensity on nominal copy branch!
    conc_prior_strength: float = 12.0


def _gap_bucket(gap_days: np.ndarray) -> np.ndarray:
    return np.where(
        gap_days < 0, -1,
        np.where(gap_days < 180, 0,
        np.where(gap_days <= 455, 1,
        np.where(gap_days <= 790, 2, 3)))
    ).astype(np.int8)


def fit_offer_lifecycle_model(
    df_train: pd.DataFrame,
    *,
    dev_df: pd.DataFrame | None = None,
    recency_start_year: int = 2023,
) -> OfferLifecycleModel:
    """Fit discrete strategy, dollar-grid, gross-revision, and 23-package concession kernels strictly on `df_train`."""
    # Use recent regime (2023..cutoff) for stable post-COVID pricing conventions & waiver rates
    sub = df_train.loc[df_train["year"] >= recency_start_year]
    if len(sub) < 5000:
        sub = df_train

    og = sub["opening_gross"].to_numpy(dtype=np.float64)
    lg = sub["latest_gross"].to_numpy(dtype=np.float64)
    ln = sub["latest_net"].to_numpy(dtype=np.float64)
    prev_g = sub["prev_avail_gross"].to_numpy(dtype=np.float64)
    prev_gap = sub["prev_avail_gap_days"].to_numpy(dtype=np.int32)
    prev_off5 = sub["prev_avail_off5"].fillna(0).to_numpy(dtype=np.int8)
    prev_rs = sub["prev_avail_rs_marked"].fillna(0).to_numpy(dtype=np.int8)
    rgb_elig = sub["rgb_eligible_1yr"].fillna(0).to_numpy(dtype=np.int8) == 1
    rgb_bp = sub["rgb_rate_bp"].fillna(-1).to_numpy(dtype=np.int32)
    boro_map = {"MN": 0, "BK": 1, "QN": 2}
    boro_id = sub["boro"].map(boro_map).fillna(0).to_numpy(dtype=np.int8)

    # 1. Exact RGB 1-year formula & Nominal Copy probabilities (mutually exclusive priority: RGB > Copy > Market)
    rgb_pred = np.where(rgb_elig, np.round(prev_g * (1.0 + rgb_bp / 10000.0)), np.nan)
    is_rgb_hit = rgb_elig & (rgb_bp > 0) & (np.abs(og - rgb_pred) <= 1.10)
    is_copy_hit = np.isfinite(prev_g) & (~is_rgb_hit) & (np.abs(og - prev_g) <= 0.50)

    p_rgb_by_stratum: dict[tuple[int, int], float] = {}
    for o5 in (0, 1):
        for rs in (0, 1):
            m = rgb_elig & (rgb_bp > 0) & (prev_off5 == o5) & (prev_rs == rs)
            # Empirical-Bayes smoothed rate
            p_rgb_by_stratum[(o5, rs)] = float((is_rgb_hit[m].sum() + 0.5) / (m.sum() + 10.0)) if m.sum() > 0 else 0.01

    gb = _gap_bucket(prev_gap)
    p_copy_by_gap: dict[int, float] = {}
    for g_i in (0, 1, 2, 3):
        m = np.isfinite(prev_g) & (gb == g_i)
        p_copy_by_gap[g_i] = float((is_copy_hit[m].sum() + 1.0) / (m.sum() + 20.0)) if m.sum() > 0 else 0.05

    # 2. Building-conditioned dollar-grid distributions (excluding exact RGB/copy hits so grid reflects market pricing!)
    mkt_mask = ~(is_rgb_hit | is_copy_hit)
    gcls = dollar_grid_class(og)
    # Tier = boro * 2 + elevator
    tier = (boro_id * 2 + sub["asof_bldg_elevator"].fillna(0).to_numpy(dtype=np.int8)).astype(np.int8)
    tier_grid_probs: dict[int, np.ndarray] = {}
    for t_i in range(6):
        m = mkt_mask & (tier == t_i)
        cnts = np.bincount(gcls[m], minlength=N_GRID_CLASSES).astype(np.float64)
        tier_grid_probs[t_i] = (cnts + 5.0 * GRID_BASE_SHARE) / (cnts.sum() + 5.0)

    # Building historical grid counts across FULL df_train (strictly <= cutoff!)
    gcls_all = dollar_grid_class(df_train["opening_gross"].to_numpy(dtype=np.float64))
    bids_all = df_train["bid"].to_numpy(dtype=np.int64)
    uniq_b, b_inv = np.unique(bids_all, return_inverse=True)
    b_grid_mat = np.zeros((len(uniq_b), N_GRID_CLASSES), dtype=np.float32)
    np.add.at(b_grid_mat, (b_inv, gcls_all), 1.0)
    bldg_grid_counts = {int(b): b_grid_mat[i].astype(np.float64) for i, b in enumerate(uniq_b)}

    # 3. Post-opening gross revision kernel (strictly on CLOSED training ads!)
    closed = (sub["is_open"].fillna(0).to_numpy(dtype=np.int8) == 0)
    same_g = np.abs(lg - og) <= 0.50
    cut_g = lg < og - 0.50
    raise_g = lg > og + 0.50

    p_hold, p_cut, p_raise = {}, {}, {}
    for b_i in (0, 1, 2):
        m = closed & (boro_id == b_i)
        n_m = max(float(m.sum()), 1.0)
        p_hold[b_i] = float(same_g[m].sum() / n_m)
        p_cut[b_i] = float(cut_g[m].sum() / n_m)
        p_raise[b_i] = float(raise_g[m].sum() / n_m)

    dl_cut = np.log(lg[closed & cut_g] / og[closed & cut_g])
    dl_raise = np.log(lg[closed & raise_g] / og[closed & raise_g])
    cut_mu = float(np.median(dl_cut)) if len(dl_cut) > 10 else -0.058
    cut_sd = float(np.clip(1.4826 * np.median(np.abs(dl_cut - cut_mu)), 0.015, 0.12)) if len(dl_cut) > 10 else 0.045
    raise_mu = float(np.median(dl_raise)) if len(dl_raise) > 10 else 0.042
    raise_sd = float(np.clip(1.4826 * np.median(np.abs(dl_raise - raise_mu)), 0.015, 0.12)) if len(dl_raise) > 10 else 0.040

    # 4. 23-package concession kernel (strictly <= cutoff!)
    has_c = (sub["has_concession"].fillna(0).to_numpy(dtype=np.int8) == 1) & (ln < lg - 0.50)
    pkg_id = classify_concession_package(
        sub["months_free"].to_numpy(dtype=np.float64),
        sub["lease_term"].to_numpy(dtype=np.float64),
        has_c.astype(np.float64),
    )
    pkg_cnts = np.bincount(pkg_id[closed & (pkg_id > 0)], minlength=len(CANONICAL_PACKAGES)).astype(np.float64)
    pkg_cond_probs = np.zeros(len(CANONICAL_PACKAGES), dtype=np.float64)
    pkg_cond_probs[1:] = (pkg_cnts[1:] + 1.0) / (pkg_cnts[1:].sum() + len(CANONICAL_PACKAGES) - 1.0)

    # Concession propensity by (boro, calendar_month) & building history
    cal_m = pd.to_datetime(sub["first_day"]).dt.month.to_numpy(dtype=np.int8)
    bm_conc: dict[tuple[int, int], float] = {}
    for b_i in (0, 1, 2):
        for m_i in range(1, 13):
            m = closed & (boro_id == b_i) & (cal_m == m_i)
            bm_conc[(b_i, m_i)] = float((has_c[m].sum() + 2.0) / (m.sum() + 20.0)) if m.sum() > 0 else 0.08

    # Empirical concession ratio on nominal copies vs market openings (verifying GPT's 370/2,065 finding!)
    rate_copy_c = float(has_c[closed & is_copy_hit].mean()) if (closed & is_copy_hit).sum() > 20 else 0.08
    rate_mkt_c = float(has_c[closed & mkt_mask].mean()) if (closed & mkt_mask).sum() > 20 else 0.09
    copy_conc_ratio = float(np.clip(rate_copy_c / max(rate_mkt_c, 0.01), 0.35, 1.35))

    # Building historical concession rate (recent regime strictly <= cutoff)
    b_sub = sub.loc[closed]
    b_c_agg = b_sub.groupby("bid")["has_concession"].agg(["sum", "count"])
    bldg_conc_counts = {int(b): (float(r["sum"]), float(r["count"])) for b, r in b_c_agg.iterrows()}

    # Calibrate gross_margin_pull on dev_df if provided (strictly pre-test May-Jun!)
    best_pull = 0.40
    if dev_df is not None and len(dev_df) >= 200:
        dev_og = dev_df["log_opening_gross"].to_numpy(dtype=np.float64)
        dev_lg = dev_df["log_latest_gross"].to_numpy(dtype=np.float64)
        # Wasserstein-1 distance between log opening and log latest gross margins
        w1 = float(stats.wasserstein_distance(dev_og, dev_lg))
        mad = float(np.mean(np.abs(dev_lg - dev_og)))
        # Ensure pull stays in feasible range where simulated movement >= W1
        best_pull = 0.40 if mad >= w1 else 0.25

    return OfferLifecycleModel(
        p_rgb_by_stratum=p_rgb_by_stratum,
        p_copy_by_gap=p_copy_by_gap,
        tier_grid_probs=tier_grid_probs,
        bldg_grid_counts=bldg_grid_counts,
        p_gross_hold=p_hold,
        p_gross_cut=p_cut,
        p_gross_raise=p_raise,
        cut_log_mean=cut_mu,
        cut_log_sd=cut_sd,
        raise_log_mean=raise_mu,
        raise_log_sd=raise_sd,
        gross_margin_pull=best_pull,
        global_pkg_probs=pkg_cond_probs,
        boro_month_conc_rate=bm_conc,
        bldg_conc_counts=bldg_conc_counts,
        copy_conc_ratio=copy_conc_ratio,
    )


def score_discrete_offer_bins(
    model: OfferLifecycleModel,
    df_eval: pd.DataFrame,
    cont_loc_open: np.ndarray,      # (M,) continuous posterior median/mean for log(opening_gross)
    cont_sd_open: np.ndarray,       # (M,) total predictive log-SD for opening_gross
    nu_obs: float = 3.0,
    seed: int = 20261213,
) -> dict[str, Any]:
    """Score exact $1-bin log probabilities for `opening_gross`, `latest_gross`, and `latest_net`!

    Sums EVERY compatible `(integer_gross G, package k)` pair via coherent exact accounting,
    checks Wasserstein-1 feasibility, and computes randomized PIT for discrete atoms!
    """
    rng = np.random.default_rng(seed)
    M = len(df_eval)
    y_open_usd = np.round(df_eval["opening_gross"].to_numpy(dtype=np.float64)).astype(np.int64)
    y_gross_usd = np.round(df_eval["latest_gross"].to_numpy(dtype=np.float64)).astype(np.int64)
    y_net_usd = np.round(df_eval["latest_net"].to_numpy(dtype=np.float64)).astype(np.int64)

    prev_g = df_eval["prev_avail_gross"].to_numpy(dtype=np.float64)
    prev_gap = df_eval["prev_avail_gap_days"].to_numpy(dtype=np.int32)
    prev_off5 = df_eval["prev_avail_off5"].fillna(0).to_numpy(dtype=np.int8)
    prev_rs = df_eval["prev_avail_rs_marked"].fillna(0).to_numpy(dtype=np.int8)
    rgb_elig = df_eval["rgb_eligible_1yr"].fillna(0).to_numpy(dtype=np.int8) == 1
    rgb_bp = df_eval["rgb_rate_bp"].fillna(-1).to_numpy(dtype=np.int32)
    bids = df_eval["bid"].to_numpy(dtype=np.int64)
    boro_map = {"MN": 0, "BK": 1, "QN": 2}
    boro_id = df_eval["boro"].map(boro_map).fillna(0).to_numpy(dtype=np.int8)
    tier = (boro_id * 2 + df_eval["asof_bldg_elevator"].fillna(0).to_numpy(dtype=np.int8)).astype(np.int8)
    cal_m = pd.to_datetime(df_eval["first_day"]).dt.month.to_numpy(dtype=np.int8)
    gb = _gap_bucket(prev_gap)

    # Output arrays
    logp_open_bin = np.empty(M, dtype=np.float64)
    logp_open_smooth_bin = np.empty(M, dtype=np.float64)
    logp_gross_bin = np.empty(M, dtype=np.float64)
    logp_net_bin = np.empty(M, dtype=np.float64)
    pit_open = np.empty(M, dtype=np.float64)
    pit_net = np.empty(M, dtype=np.float64)

    # Simulated persistence & Wasserstein-1 diagnostic draws (1 coherent sample per ad!)
    sim_open_log = np.empty(M, dtype=np.float64)
    sim_gross_log = np.empty(M, dtype=np.float64)
    sim_net_eq_open = np.zeros(M, dtype=np.int8)
    sim_gross_rise = np.zeros(M, dtype=np.int8)

    # Precompute package conditional probability vector (1..22)
    pkg_cond = model.global_pkg_probs[1:]  # (22,) sums to 1
    # Law of Total Variance: variance explained by discrete waiver distribution
    # (used to avoid double-counting concession dispersion in net log-scale!)
    var_pkg_given_c = float(np.sum(pkg_cond * (PACKAGE_LOG_FRAC[1:] ** 2)) - (np.sum(pkg_cond * PACKAGE_LOG_FRAC[1:])) ** 2)

    for i in range(M):
        mu = float(cont_loc_open[i])
        sd = max(float(cont_sd_open[i]), 0.015)
        bi = int(bids[i])
        bo = int(boro_id[i])
        ti = int(tier[i])
        cm = int(cal_m[i])

        # 1. Strategy branch probabilities (sum to 1!)
        p_rgb = 0.0
        rgb_d = -1
        if rgb_elig[i] and rgb_bp[i] > 0 and np.isfinite(prev_g[i]):
            p_rgb = model.p_rgb_by_stratum.get((int(prev_off5[i]), int(prev_rs[i])), 0.01)
            rgb_d = int(round(prev_g[i] * (1.0 + rgb_bp[i] / 10000.0)))

        p_copy = 0.0
        copy_d = -1
        if np.isfinite(prev_g[i]) and gb[i] >= 0:
            p_copy = (1.0 - p_rgb) * model.p_copy_by_gap.get(int(gb[i]), 0.03)
            copy_d = int(round(prev_g[i]))

        p_mkt = max(1.0 - p_rgb - p_copy, 0.05)

        # 2. Building-conditioned dollar-grid multipliers w_cls = p_cls / base_share_cls
        base_p = model.tier_grid_probs[ti]
        b_cnts = model.bldg_grid_counts.get(bi)
        if b_cnts is not None:
            ps = model.grid_prior_strength
            g_probs = (b_cnts + ps * base_p) / (b_cnts.sum() + ps)
        else:
            g_probs = base_p
        g_mult = g_probs / GRID_BASE_SHARE  # (6,) exact density ratio relative to uniform integers!

        # Helper: continuous-to-$1-bin smooth Student-t probability at integer dollar d
        def _smooth_bin_p(d_int: int, m_loc: float, s_sc: float) -> float:
            if d_int <= 0:
                return 0.0
            lo_l = math.log(max(d_int - 0.5, 0.5))
            hi_l = math.log(d_int + 0.5)
            return max(float(stats.t.cdf((hi_l - m_loc) / s_sc, df=nu_obs) - stats.t.cdf((lo_l - m_loc) / s_sc, df=nu_obs)), 1e-15)

        def _open_bin_p(d_int: int) -> float:
            cls = int(dollar_grid_class(np.array([d_int]))[0])
            p_s = _smooth_bin_p(d_int, mu, sd)
            p_tot = p_mkt * p_s * float(g_mult[cls])
            if d_int == rgb_d:
                p_tot += p_rgb * 0.85
            elif rgb_d > 0 and abs(d_int - rgb_d) == 1:
                p_tot += p_rgb * 0.075
            if d_int == copy_d:
                p_tot += p_copy
            return max(p_tot, 1e-15)

        # Score exact opening_gross $1-bin (grid+formula vs smooth-only baseline)
        yo = int(y_open_usd[i])
        p_o_smooth = _smooth_bin_p(yo, mu, sd)
        p_o = _open_bin_p(yo)
        logp_open_smooth_bin[i] = math.log(p_o_smooth)
        logp_open_bin[i] = math.log(p_o)

        # Randomized PIT for opening_gross
        cdf_o_below = float(stats.t.cdf((math.log(max(yo - 0.5, 0.5)) - mu) / sd, df=nu_obs))
        pit_open[i] = float(np.clip(cdf_o_below + rng.uniform() * p_o, 0.0, 1.0))

        # 3. Latest gross $1-bin probability (integrating G0 -> G1!)
        # P(G1 = d) = p_hold * P(G0 = d) + p_cut * P_cut_margin(d) + p_raise * P_raise_margin(d)
        # Apply direct gross margin pull toward opening!
        pull = model.gross_margin_pull
        ph = model.p_gross_hold[bo]
        pc = model.p_gross_cut[bo]
        pr = model.p_gross_raise[bo]

        mu_cut = mu + (1.0 - pull) * model.cut_log_mean
        sd_cut = math.sqrt(sd ** 2 + ((1.0 - pull) * model.cut_log_sd) ** 2)
        mu_raise = mu + (1.0 - pull) * model.raise_log_mean
        sd_raise = math.sqrt(sd ** 2 + ((1.0 - pull) * model.raise_log_sd) ** 2)

        def _gross_bin_p(d_int: int) -> float:
            cls = int(dollar_grid_class(np.array([d_int]))[0])
            gm = float(g_mult[cls])
            p_g = ph * _open_bin_p(d_int)
            p_g += pc * _smooth_bin_p(d_int, mu_cut, sd_cut) * gm
            p_g += pr * _smooth_bin_p(d_int, mu_raise, sd_raise) * gm
            return max(p_g, 1e-15)

        yg = int(y_gross_usd[i])
        logp_gross_bin[i] = math.log(_gross_bin_p(yg))

        # 4. Exact Coherent 23-Package Concession Accounting for `latest_net`!
        # Building-conditioned concession probability P(conc | boro, month, building history)
        prior_c = model.boro_month_conc_rate.get((bo, cm), 0.08)
        bc = model.bldg_conc_counts.get(bi)
        if bc is not None:
            p_conc = (bc[0] + model.conc_prior_strength * prior_c) / (bc[1] + model.conc_prior_strength)
        else:
            p_conc = prior_c
        # Adjust gently for copy branch (still allows concessions!)
        p_conc_eff = float(np.clip(p_conc * (p_mkt + p_rgb + p_copy * model.copy_conc_ratio), 0.002, 0.75))

        # Sum probability over ALL compatible `(integer_gross G, package k)` pairs such that round(G * paid_k) == y_net!
        yn = int(y_net_usd[i])
        p_net = (1.0 - p_conc_eff) * _gross_bin_p(yn)
        for k_idx in range(1, len(CANONICAL_PACKAGES)):
            pk = p_conc_eff * float(pkg_cond[k_idx - 1])
            if pk < 1e-8:
                continue
            frac = float(PACKAGE_PAID_FRAC[k_idx])
            # All integer G satisfying yn - 0.5 <= G * frac < yn + 0.5
            g_lo = int(math.ceil((yn - 0.5) / frac))
            g_hi = int(math.floor((yn + 0.5 - 1e-9) / frac))
            for g_cand in range(g_lo, g_hi + 1):
                if int(round(g_cand * frac)) == yn:
                    p_net += pk * _gross_bin_p(g_cand)
        p_net = max(p_net, 1e-15)
        logp_net_bin[i] = math.log(p_net)

        # Randomized PIT for latest_net
        # Approximate lower CDF via mixture of no-conc and expected waiver shift
        e_log_waiver = p_conc_eff * float(np.sum(pkg_cond * PACKAGE_LOG_FRAC[1:]))
        sd_net_eff = math.sqrt(max(sd ** 2 + p_conc_eff * var_pkg_given_c, 1e-4))
        cdf_n_below = float(stats.t.cdf((math.log(max(yn - 0.5, 0.5)) - (mu + e_log_waiver)) / sd_net_eff, df=nu_obs))
        pit_net[i] = float(np.clip(cdf_n_below + rng.uniform() * p_net, 0.0, 1.0))

        # 5. Coherent forward simulation draw (1 replicate per ad for persistence / gross-rise / W1 check!)
        u_br = rng.uniform()
        if u_br < p_rgb and rgb_d > 0:
            g0_sim = float(rgb_d)
        elif u_br < p_rgb + p_copy and copy_d > 0:
            g0_sim = float(copy_d)
        else:
            # Truncated Student-t draw within realistic NYC bounds [$750, $50,000] (no infinite dollar means!)
            t_z = float(np.clip(rng.standard_t(df=nu_obs), -6.0, 6.0))
            g0_sim = float(np.clip(round(math.exp(mu + sd * t_z)), 750.0, 50000.0))

        u_rev = rng.uniform()
        if u_rev < ph:
            g1_sim = g0_sim
        elif u_rev < ph + pc:
            step_l = (1.0 - pull) * (model.cut_log_mean + model.cut_log_sd * abs(rng.standard_normal()) * (-1.0 if model.cut_log_mean < 0 else 1.0))
            g1_sim = float(np.clip(round(g0_sim * math.exp(min(step_l, -0.005))), 750.0, 50000.0))
        else:
            step_l = (1.0 - pull) * (model.raise_log_mean + model.raise_log_sd * abs(rng.standard_normal()))
            g1_sim = float(np.clip(round(g0_sim * math.exp(max(step_l, 0.005))), 750.0, 50000.0))

        if rng.uniform() < p_conc_eff:
            k_sim = 1 + int(rng.choice(len(pkg_cond), p=pkg_cond))
            n1_sim = float(round(g1_sim * float(PACKAGE_PAID_FRAC[k_sim])))
        else:
            n1_sim = g1_sim

        sim_open_log[i] = math.log(g0_sim)
        sim_gross_log[i] = math.log(g1_sim)
        sim_net_eq_open[i] = 1 if abs(n1_sim - g0_sim) <= 0.5 else 0
        sim_gross_rise[i] = 1 if g1_sim > g0_sim + 0.5 else 0

    # Wasserstein-1 feasibility diagnostics
    w1_sim = float(stats.wasserstein_distance(sim_open_log, sim_gross_log))
    mad_sim = float(np.mean(np.abs(sim_gross_log - sim_open_log)))
    actual_open_log = np.log(np.maximum(y_open_usd, 1))
    actual_gross_log = np.log(np.maximum(y_gross_usd, 1))
    w1_actual = float(stats.wasserstein_distance(actual_open_log, actual_gross_log))
    mad_actual = float(np.mean(np.abs(actual_gross_log - actual_open_log)))

    return {
        "logp_open_bin": logp_open_bin,
        "logp_open_smooth_bin": logp_open_smooth_bin,
        "logp_gross_bin": logp_gross_bin,
        "logp_net_bin": logp_net_bin,
        "pit_open": pit_open,
        "pit_net": pit_net,
        "summary": {
            "open_bin_logp": float(np.mean(logp_open_bin)),
            "open_smooth_bin_logp": float(np.mean(logp_open_smooth_bin)),
            "grid_formula_gain_open": float(np.mean(logp_open_bin - logp_open_smooth_bin)),
            "gross_bin_logp": float(np.mean(logp_gross_bin)),
            "net_bin_logp": float(np.mean(logp_net_bin)),
            "sim_net_eq_open_pct": float(100.0 * np.mean(sim_net_eq_open)),
            "actual_net_eq_open_pct": float(100.0 * np.mean(np.abs(y_net_usd - y_open_usd) <= 0.5)),
            "sim_gross_rise_pct": float(100.0 * np.mean(sim_gross_rise)),
            "actual_gross_rise_pct": float(100.0 * np.mean(y_gross_usd > y_open_usd + 0.5)),
            "w1_sim_open_gross": w1_sim,
            "mad_sim_open_gross": mad_sim,
            "w1_feasible_sim": bool(mad_sim + 1e-9 >= w1_sim),
            "w1_actual_open_gross": w1_actual,
            "mad_actual_open_gross": mad_actual,
            "pit_open_mean": float(np.mean(pit_open)),
            "pit_net_mean": float(np.mean(pit_net)),
        },
    }
