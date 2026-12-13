"""Exact 4-Level Dynamic Collapsed Bayesian GPU Structural Causal Model (`M8-Bayes`).

Unifies RentFrontier's dynamic covariance kernel with Gemini's architectural vertical stack,
spatial/SVC GPs, and causal hierarchical architecture in a strictly invariant Partially
Collapsed Gibbs (PCG) sampler in FP64 PyTorch (CPU or CUDA H200/A100):

    y_i = z_i' beta + eta_{b(i)} + a_{b(i)}(m_i) + alpha_{l(i)} + s_{u(i)} + d_{u(i)}(t_i) + eps_i

  - Level 1 (Observation): eps_i ~ sigma_i * StudentT(nu_obs), log sigma_i = h_i' gamma_H
      (heteroskedasticity across borough, era, building class, lease phase, & monthly SV-GP)
  - Level 2 (Unit): s_u ~ sigma_s * StudentT(nu_u) lasting level +
      d_u(t) stationary continuous-time Ornstein-Uhlenbeck drift with Cov = sigma_d^2 exp(-|dt|/tau_u)
  - Level 3 (Architectural Vertical Stack / Line): alpha_l ~ Normal(0, tau_line^2)
      (every unit belongs to exactly one line nested inside one building; shared vertical stacks
       transfer exact structural line information to unseen units in the same stack!)
  - Level 4 (Building Static + Dynamic Monthly AR(1)):
      eta_b ~ tau_{b, zone(b)} * StudentT(nu_b) static building level +
      a_b(m) stationary monthly AR(1) path: a_b(m) = rho * a_b(m-1) + Normal(0, sigma_ar^2 (1 - rho^2))

Strict Partially Collapsed Gibbs (PCG) Invariance Order (fixing all P0/P1 defects in v1):
  1. Collapsed global beta draw | a_b (integrating out eta_b, alpha_l, s_u, d_u via exact 3-level Woodbury).
  2. Collapsed slow-column redraw | (integrating out ALL FOUR: eta_b, a_b, alpha_l, s_u, d_u simultaneously!).
  3. Collapsed scale slice updates:
     (3a) (log sigma_s, log sigma_d, log tau_u, log tau_line) integrating out ALL FOUR latent levels!
     (3b) (log tau_{b,z}, log sigma_ar, logit rho_ar) integrating out ALL FOUR latent levels!
  4. Exact JOINT back-sampling of ALL FOUR latent blocks at the updated scales & beta:
     (4a) (eta_b, a_b^{obs}) jointly per building (with alpha_l, s_u, d_u integrated out)
     (4b) alpha_l | (eta_b, a_b) (with s_u, d_u integrated out)
     (4c) (s_u, u_vec) jointly | (eta_b, a_b, alpha_l) via exact Matheron rule
  5. Conditional updates given freshly drawn effects:
     (5a) Auxiliary Student-t mixing weights kappa_u, kappa_b (conjugate Gamma + ASIS interweaving)
     (5b) Marginalized Student-t gamma_H via exact symmetric Laplace-MH (evaluating BOTH forward & reverse
          proposals!) followed immediately by exact conjugate Gamma redraw of lambda_i
     (5c) Hierarchical shrinkage precisions lambda_g (exact full rank of P_g, zero clipping)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from scm_nyc.models.design import PriorGroup
from scm_nyc.v2.diagnostics import rank_normalized_diagnostics

# Padded bucket sizes for batched unit Cholesky (exact FP64!) & building active-month Cholesky
UNIT_PADS = (2, 3, 4, 6, 8, 12, 16, 24, 40)
CELL_PADS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 168)


@dataclass
class ModelSpec:
    nu_obs: float = 2.0
    nu_u: float = 3.0
    nu_b: float = 4.0
    # Weakly informative HalfNormal / LogNormal priors (matching rentfrontier)
    prior_sigma_s: float = 0.12
    prior_sigma_d: float = 0.12
    prior_log_tau_u: tuple[float, float] = (math.log(3.0), 1.0)
    prior_tau_line: float = 0.10
    prior_tau_b: float = 0.25
    prior_sigma_ar: float = 0.12
    prior_logit_rho: tuple[float, float] = (2.5, 1.5)  # centers rho ~ 0.924, wide on (0.3, 0.996)
    prior_gamma_sd: float = 0.50
    sample_line: bool = True
    sample_ar: bool = True
    sample_unit_ou: bool = True
    gamma_h_prior_sd_vec: np.ndarray | None = None  # optional per-col prior SD for gamma_H (e.g. SV-GP smoothness)
    gamma_h_prec_mat: np.ndarray | None = None      # optional full prior precision matrix for gamma_H


@dataclass
class CompiledPanel:
    """Precomputed static index structures for O(N) batched GPU 4-level collapsed inference."""
    N: int
    P: int
    H_dim: int
    B: int
    L: int
    U: int
    n_zones: int
    device: torch.device

    # Observations & design
    y: torch.Tensor              # (N,) float64
    Z: torch.Tensor              # (N, P) float32 (cast to float64 per chunk for crossproducts!)
    H: torch.Tensor              # (N, H_dim) float64
    t_yr: torch.Tensor           # (N,) float64 time in years
    bldg_id: torch.Tensor        # (N,) int64 in [0, B-1]
    line_id: torch.Tensor        # (N,) int64 in [-1, L-1] (-1 = singleton line folded into unit!)
    sh_rows: torch.Tensor        # (N_sh,) int64 rows belonging to shared lines (>=2 train units)
    sh_line_id: torch.Tensor     # (N_sh,) int64 line_id[sh_rows] in [0, L-1]
    unit_id: torch.Tensor        # (N,) int64 in [0, U-1]
    step_id: torch.Tensor        # (N,) int64 month_idx

    bldg_zone: torch.Tensor      # (B,) int64 in [0, n_zones-1]
    line_bldg: torch.Tensor      # (L,) int64 in [0, B-1]
    unit_line: torch.Tensor      # (U,) int64 in [-1, L-1]
    unit_is_singleton_line: torch.Tensor  # (U,) bool (exact folding of 1-unit lines into unit variance!)
    unit_bldg: torch.Tensor      # (U,) int64 in [0, B-1]
    orig_line_to_shared: dict[int, int]   # maps raw input line_id -> shared line_id in [0..L-1]
    orig_line_to_singleton_unit: dict[int, int]  # maps raw 1-unit line_id -> sole training unit_id!

    # Unit buckets for exact batched Cholesky:
    # single_rows: rows belonging to n_u == 1 units; single_units: their unit ids
    single_rows: torch.Tensor    # (N_s,) int64
    single_units: torch.Tensor   # (N_s,) int64
    unit_buckets: list[dict[str, torch.Tensor]]  # each has row_idx (M, k), mask (M, k), unit_ids (M,), dt (M, k, k), pad_k

    # Building active-month cell layout (for exact collapsed AR(1) + static level!)
    # Each building b has C_b active steps stored in flat cell array [0..total_cells-1]
    row_cell: torch.Tensor       # (N,) int64 global cell index in [0..total_cells-1]
    total_cells: int
    cell_bldg: torch.Tensor      # (total_cells,) int64
    cell_step: torch.Tensor      # (total_cells,) int64 actual month_idx of each cell
    bldg_cell_buckets: list[dict[str, Any]]  # grouped by padded C_b: bldg_ids (Mb,), cell_ids (Mb, m), mask (Mb, m), gaps (Mb, m-1), m_pad, n_valid (Mb,)

    # Flat index maps for fast O(N) scatter-add of A_b^{(1)} = E_b^T W E_b and line SM correction
    # Within each bucket, cell (b_local, p) maps to flat cell_flat_idx; pair (p, q) maps to flat H_slot
    cell_b_bucket: torch.Tensor  # (total_cells,) int64
    cell_b_local: torch.Tensor   # (total_cells,) int64
    cell_pos_in_b: torch.Tensor  # (total_cells,) int64 in [0..m_pad-1]
    cell_H_offset: torch.Tensor  # (total_cells,) int64 base offset in flat_A of building b
    cell_m_pad: torch.Tensor     # (total_cells,) int64 m_pad of building b
    total_A_entries: int

    # Row-level flat offsets into flat_A for diagonal terms (same-row) & unit-bucket off-diagonal pairs
    row_A_diag: torch.Tensor     # (N,) int64 flat index in flat_A for (p(i), p(i))
    # Shared-line-cell pair layout for exact rank-1 Sherman-Morrison subtraction on flat_A and flat_g!
    n_lc_pairs: int
    sh_row_lc_pair: torch.Tensor # (N_sh,) int64 in [0..n_lc_pairs-1]
    lcp_line: torch.Tensor       # (n_lc_pairs,) int64
    lcp_cell: torch.Tensor       # (n_lc_pairs,) int64
    pp_a: torch.Tensor           # (N_pp,) int64
    pp_b: torch.Tensor           # (N_pp,) int64
    pp_line: torch.Tensor        # (N_pp,) int64
    pp_A_slot: torch.Tensor      # (N_pp,) int64 flat index in flat_A

    # Slow columns & prior groups
    slow_idx: torch.Tensor       # (P_s,) int64
    prior_groups: list[dict[str, Any]]
    gamma_prec: torch.Tensor     # (H_dim, H_dim) float64

    # Lookup tables for OOS prediction (CPU numpy)
    bldg_steps_ptr: np.ndarray   # (B+1,)
    bldg_steps_val: np.ndarray   # (total_cells,) sorted month_idx per building
    bldg_steps_cell: np.ndarray  # (total_cells,) cell index corresponding to each step
    unit_rows_ptr: np.ndarray    # (U+1,)
    unit_rows_idx: np.ndarray    # (N,) row indices sorted by unit_id


def compile_panel(
    y: np.ndarray,
    Z: np.ndarray,
    H: np.ndarray,
    t_yr: np.ndarray,
    bldg_id: np.ndarray,
    line_id: np.ndarray,
    unit_id: np.ndarray,
    step_id: np.ndarray,
    bldg_zone: np.ndarray,
    prior_groups: list[PriorGroup],
    slow_cols: list[int] | np.ndarray,
    spec: ModelSpec,
    device: str | torch.device = "cpu",
) -> CompiledPanel:
    """Compile raw numpy arrays into zero-overhead batched GPU/CPU index structures."""
    dev = torch.device(device)
    N, P = Z.shape
    H_dim = H.shape[1]
    bldg_id = np.asarray(bldg_id, dtype=np.int64)
    line_id = np.asarray(line_id, dtype=np.int64)
    unit_id = np.asarray(unit_id, dtype=np.int64)
    step_id = np.asarray(step_id, dtype=np.int64)
    bldg_zone = np.asarray(bldg_zone, dtype=np.int64)
    t_yr = np.asarray(t_yr, dtype=np.float64)

    B = int(bldg_id.max()) + 1
    U = int(unit_id.max()) + 1
    n_zones = int(bldg_zone.max()) + 1

    # Verify strict nesting: unit -> raw_line -> building
    unit_raw_line = np.full(U, -1, dtype=np.int64)
    unit_bldg = np.full(U, -1, dtype=np.int64)
    unit_raw_line[unit_id] = line_id
    unit_bldg[unit_id] = bldg_id
    assert np.all(unit_raw_line[unit_id] == line_id), "Every unit must belong to a single line!"
    assert np.all(unit_bldg[unit_id] == bldg_id), "Every unit must belong to a single building!"

    # Exact Shared-Only Line Folding:
    # Any line with >= 2 training units gets an explicit shared line_id in [0..L_sh-1];
    # any line with == 1 training unit (or input line_id < 0) is folded EXACTLY into that
    # unit's lasting variance (`ss2_u_eff = ss2_u + tau_line^2`) with zero approximation!
    pos_u = np.flatnonzero(unit_raw_line >= 0)
    orig_line_to_shared: dict[int, int] = {}
    orig_line_to_singleton_unit: dict[int, int] = {}
    unit_line = np.full(U, -1, dtype=np.int64)
    if len(pos_u) > 0:
        uniq_l, l_inv, l_ucnt = np.unique(unit_raw_line[pos_u], return_inverse=True, return_counts=True)
        sh_cursor = 0
        for idx_l, (raw_l, cnt_u) in enumerate(zip(uniq_l, l_ucnt)):
            if cnt_u >= 2:
                orig_line_to_shared[int(raw_l)] = sh_cursor
                sh_cursor += 1
            else:
                # Sole training unit for this raw_l (for exact OOS transfer if a new unit arrives in this line!)
                u_sole = int(pos_u[l_inv == idx_l][0])
                orig_line_to_singleton_unit[int(raw_l)] = u_sole
        L = sh_cursor
        # Map units to shared line id (-1 if singleton!)
        mapped_l = np.array([orig_line_to_shared.get(int(rl), -1) for rl in uniq_l], dtype=np.int64)
        unit_line[pos_u] = mapped_l[l_inv]
    else:
        L = 0

    unit_is_singleton_line = unit_line < 0
    row_sh_line = unit_line[unit_id]
    sh_rows = np.flatnonzero(row_sh_line >= 0)
    sh_line_id = row_sh_line[sh_rows]

    line_bldg = np.full(L, -1, dtype=np.int64)
    if L > 0:
        line_bldg[sh_line_id] = bldg_id[sh_rows]
        assert np.all(line_bldg[sh_line_id] == bldg_id[sh_rows]), "Every shared line must belong to a single building!"

    # 1. Build unit buckets sorted by (unit_id, t_yr)
    ord_u = np.lexsort((t_yr, unit_id))
    u_sorted = unit_id[ord_u]
    u_counts = np.bincount(u_sorted, minlength=U)
    u_starts = np.zeros(U + 1, dtype=np.int64)
    np.cumsum(u_counts, out=u_starts[1:])

    single_u = np.flatnonzero(u_counts == 1)
    single_rows = ord_u[u_starts[single_u]]

    multi_u = np.flatnonzero(u_counts >= 2)
    max_u_len = int(u_counts[multi_u].max()) if len(multi_u) else 0
    pad_list = list(UNIT_PADS)
    if max_u_len > pad_list[-1]:
        pad_list.append(max_u_len)

    unit_buckets: list[dict[str, torch.Tensor]] = []
    lo_len = 2
    for pad_k in pad_list:
        sel = multi_u[(u_counts[multi_u] >= lo_len) & (u_counts[multi_u] <= pad_k)]
        lo_len = pad_k + 1
        if len(sel) == 0:
            continue
        M_u = len(sel)
        r_idx = np.zeros((M_u, pad_k), dtype=np.int64)
        mask = np.zeros((M_u, pad_k), dtype=bool)
        t_mat = np.zeros((M_u, pad_k), dtype=np.float64)
        # Vectorized fill using ragged expansion
        lens = u_counts[sel]
        starts = u_starts[sel]
        total_r = int(lens.sum())
        row_pos = np.repeat(np.arange(M_u, dtype=np.int64), lens)
        # Intra-unit offsets 0..len-1
        cum = np.cumsum(lens)
        col_pos = np.arange(total_r, dtype=np.int64) - np.repeat(cum - lens, lens)
        flat_ord = np.repeat(starts, lens) + col_pos
        orig_rows = ord_u[flat_ord]
        r_idx[row_pos, col_pos] = orig_rows
        mask[row_pos, col_pos] = True
        t_mat[row_pos, col_pos] = t_yr[orig_rows]
        dt = np.abs(t_mat[:, :, None] - t_mat[:, None, :])
        unit_buckets.append({
            "pad_k": pad_k,
            "unit_ids": torch.tensor(sel, dtype=torch.long, device=dev),
            "row_idx": torch.tensor(r_idx, dtype=torch.long, device=dev),
            "mask": torch.tensor(mask, dtype=torch.bool, device=dev),
            "dt": torch.tensor(dt, dtype=torch.float64, device=dev),
        })

    # 2. Build building active-month cell layout
    # Unique (bldg_id, step_id) sorted lexicographically!
    step_min = int(step_id.min())
    step_span = int(step_id.max() - step_min) + 1
    bs_code = bldg_id * step_span + (step_id - step_min)
    uniq_bs, row_cell = np.unique(bs_code, return_inverse=True)
    total_cells = len(uniq_bs)
    cell_bldg = uniq_bs // step_span
    cell_step = (uniq_bs % step_span) + step_min

    b_cell_counts = np.bincount(cell_bldg, minlength=B)
    b_cell_starts = np.zeros(B + 1, dtype=np.int64)
    np.cumsum(b_cell_counts, out=b_cell_starts[1:])

    # Assign buildings into padded active-cell buckets
    max_c = int(b_cell_counts.max()) if B > 0 else 1
    c_pads = list(CELL_PADS)
    if max_c > c_pads[-1]:
        c_pads.append(max_c)

    bldg_cell_buckets: list[dict[str, Any]] = []
    cell_b_bucket = np.zeros(total_cells, dtype=np.int64)
    cell_b_local = np.zeros(total_cells, dtype=np.int64)
    cell_pos_in_b = np.zeros(total_cells, dtype=np.int64)
    cell_H_offset = np.zeros(total_cells, dtype=np.int64)
    cell_m_pad = np.zeros(total_cells, dtype=np.int64)

    flat_A_cursor = 0
    lo_c = 1
    for m_pad in c_pads:
        sel_b = np.flatnonzero((b_cell_counts >= lo_c) & (b_cell_counts <= m_pad))
        lo_c = m_pad + 1
        if len(sel_b) == 0:
            continue
        bkt_idx = len(bldg_cell_buckets)
        Mb = len(sel_b)
        c_ids = np.zeros((Mb, m_pad), dtype=np.int64)
        c_mask = np.zeros((Mb, m_pad), dtype=bool)
        c_steps = np.zeros((Mb, m_pad), dtype=np.int64)

        lens = b_cell_counts[sel_b]
        starts = b_cell_starts[sel_b]
        tot_c = int(lens.sum())
        b_loc = np.repeat(np.arange(Mb, dtype=np.int64), lens)
        cum = np.cumsum(lens)
        c_pos = np.arange(tot_c, dtype=np.int64) - np.repeat(cum - lens, lens)
        flat_c = np.repeat(starts, lens) + c_pos

        c_ids[b_loc, c_pos] = flat_c
        c_mask[b_loc, c_pos] = True
        c_steps[b_loc, c_pos] = cell_step[flat_c]

        cell_b_bucket[flat_c] = bkt_idx
        cell_b_local[flat_c] = b_loc
        cell_pos_in_b[flat_c] = c_pos
        cell_H_offset[flat_c] = flat_A_cursor + b_loc * (m_pad * m_pad)
        cell_m_pad[flat_c] = m_pad

        # Gaps between consecutive observed steps (for exact tridiagonal AR(1) prior precision!)
        if m_pad > 1:
            gaps = np.maximum(c_steps[:, 1:] - c_steps[:, :-1], 1).astype(np.float64)
            gap_valid = c_mask[:, 1:] & c_mask[:, :-1]
        else:
            gaps = np.zeros((Mb, 0), dtype=np.float64)
            gap_valid = np.zeros((Mb, 0), dtype=bool)

        bldg_cell_buckets.append({
            "m_pad": m_pad,
            "Mb": Mb,
            "A_offset": flat_A_cursor,
            "bldg_ids": torch.tensor(sel_b, dtype=torch.long, device=dev),
            "cell_ids": torch.tensor(c_ids, dtype=torch.long, device=dev),
            "mask": torch.tensor(c_mask, dtype=torch.bool, device=dev),
            "gaps": torch.tensor(gaps, dtype=torch.float64, device=dev),
            "gap_valid": torch.tensor(gap_valid, dtype=torch.bool, device=dev),
            "n_valid": torch.tensor(lens, dtype=torch.float64, device=dev),
        })
        flat_A_cursor += Mb * m_pad * m_pad

    total_A_entries = flat_A_cursor

    # Row-level diagonal slot into flat_A
    row_A_diag = cell_H_offset[row_cell] + cell_pos_in_b[row_cell] * (cell_m_pad[row_cell] + 1)

    # Precompute unit-bucket pair A-slots for fast batched off-diagonal accumulation into flat_A!
    for ub in unit_buckets:
        r_np = ub["row_idx"].cpu().numpy()
        m_np = ub["mask"].cpu().numpy()
        c_mat = row_cell[r_np]
        base_mat = cell_H_offset[c_mat]  # same for all valid entries in a unit (same building!)
        mpad_mat = cell_m_pad[c_mat]
        pos_mat = cell_pos_in_b[c_mat]
        # (M_u, k, k) flat slot in flat_A
        slot_mat = base_mat[:, :, None] + pos_mat[:, :, None] * mpad_mat[:, :, None] + pos_mat[:, None, :]
        pair_valid = m_np[:, :, None] & m_np[:, None, :]
        # Zero out invalid slots safely (their W entries are 0 anyway!)
        slot_mat = np.where(pair_valid, slot_mat, 0)
        ub["A_slots"] = torch.tensor(slot_mat, dtype=torch.long, device=dev)

    # 3. Shared-Line-Cell pair layout for exact rank-1 Sherman-Morrison subtraction on flat_A and flat_g!
    if L > 0 and len(sh_rows) > 0:
        lc_code = sh_line_id * total_cells + row_cell[sh_rows]
        uniq_lc, sh_row_lc_pair = np.unique(lc_code, return_inverse=True)
        n_lc_pairs = len(uniq_lc)
        lcp_line = uniq_lc // total_cells
        lcp_cell = uniq_lc % total_cells

        lc_counts = np.bincount(lcp_line, minlength=L)
        lc_starts = np.zeros(L, dtype=np.int64)
        if L > 1:
            np.cumsum(lc_counts[:-1], out=lc_starts[1:])
        sq = lc_counts * lc_counts
        pp_line = np.repeat(np.arange(L, dtype=np.int64), sq)
        sq_starts = np.zeros(L, dtype=np.int64)
        if L > 1:
            np.cumsum(sq[:-1], out=sq_starts[1:])
        within = np.arange(len(pp_line), dtype=np.int64) - np.repeat(sq_starts, sq)
        cnt_rep = lc_counts[pp_line]
        st_rep = lc_starts[pp_line]
        pp_a = st_rep + within // cnt_rep
        pp_b = st_rep + within % cnt_rep
        ca = lcp_cell[pp_a]
        cb = lcp_cell[pp_b]
        assert np.array_equal(cell_H_offset[ca], cell_H_offset[cb]), "Line-cell pair spans two buildings!"
        pp_A_slot = cell_H_offset[ca] + cell_pos_in_b[ca] * cell_m_pad[ca] + cell_pos_in_b[cb]
    else:
        n_lc_pairs = 0
        sh_row_lc_pair = np.zeros(0, dtype=np.int64)
        lcp_line = np.zeros(0, dtype=np.int64)
        lcp_cell = np.zeros(0, dtype=np.int64)
        pp_a = np.zeros(0, dtype=np.int64)
        pp_b = np.zeros(0, dtype=np.int64)
        pp_line = np.zeros(0, dtype=np.int64)
        pp_A_slot = np.zeros(0, dtype=np.int64)

    # 4. Prior groups (strictly FULL RANK of P_template including any ridge!)
    pg_compiled = []
    for pg in prior_groups:
        P_mat = np.asarray(pg.precision_template, dtype=np.float64)
        full_rk = float(np.linalg.matrix_rank(P_mat))
        pg_compiled.append({
            "name": pg.name,
            "start": pg.start,
            "end": pg.end,
            "P_template": torch.tensor(P_mat, dtype=torch.float64, device=dev),
            "rank": full_rk,
            "learn_lambda": bool(pg.learn_lambda),
            "init_lambda": float(pg.init_lambda),
            "prior_a": float(pg.prior_a),
            "prior_b": float(pg.prior_b),
        })

    # Gamma_H prior precision
    if spec.gamma_h_prec_mat is not None:
        g_prec = np.asarray(spec.gamma_h_prec_mat, dtype=np.float64)
    elif spec.gamma_h_prior_sd_vec is not None:
        sd_v = np.asarray(spec.gamma_h_prior_sd_vec, dtype=np.float64)
        g_prec = np.diag(1.0 / (sd_v ** 2))
    else:
        g_prec = np.eye(H_dim, dtype=np.float64) / (spec.prior_gamma_sd ** 2)
        g_prec[0, 0] = 0.25  # wide prior on log_sigma intercept

    return CompiledPanel(
        N=N, P=P, H_dim=H_dim, B=B, L=L, U=U, n_zones=n_zones, device=dev,
        y=torch.tensor(y, dtype=torch.float64, device=dev),
        Z=torch.tensor(Z, dtype=torch.float32, device=dev),
        H=torch.tensor(H, dtype=torch.float64, device=dev),
        t_yr=torch.tensor(t_yr, dtype=torch.float64, device=dev),
        bldg_id=torch.tensor(bldg_id, dtype=torch.long, device=dev),
        line_id=torch.tensor(row_sh_line, dtype=torch.long, device=dev),
        sh_rows=torch.tensor(sh_rows, dtype=torch.long, device=dev),
        sh_line_id=torch.tensor(sh_line_id, dtype=torch.long, device=dev),
        unit_id=torch.tensor(unit_id, dtype=torch.long, device=dev),
        step_id=torch.tensor(step_id, dtype=torch.long, device=dev),
        bldg_zone=torch.tensor(bldg_zone, dtype=torch.long, device=dev),
        line_bldg=torch.tensor(line_bldg, dtype=torch.long, device=dev),
        unit_line=torch.tensor(unit_line, dtype=torch.long, device=dev),
        unit_is_singleton_line=torch.tensor(unit_is_singleton_line, dtype=torch.bool, device=dev),
        unit_bldg=torch.tensor(unit_bldg, dtype=torch.long, device=dev),
        orig_line_to_shared=orig_line_to_shared,
        orig_line_to_singleton_unit=orig_line_to_singleton_unit,
        single_rows=torch.tensor(single_rows, dtype=torch.long, device=dev),
        single_units=torch.tensor(single_u, dtype=torch.long, device=dev),
        unit_buckets=unit_buckets,
        row_cell=torch.tensor(row_cell, dtype=torch.long, device=dev),
        total_cells=total_cells,
        cell_bldg=torch.tensor(cell_bldg, dtype=torch.long, device=dev),
        cell_step=torch.tensor(cell_step, dtype=torch.long, device=dev),
        bldg_cell_buckets=bldg_cell_buckets,
        cell_b_bucket=torch.tensor(cell_b_bucket, dtype=torch.long, device=dev),
        cell_b_local=torch.tensor(cell_b_local, dtype=torch.long, device=dev),
        cell_pos_in_b=torch.tensor(cell_pos_in_b, dtype=torch.long, device=dev),
        cell_H_offset=torch.tensor(cell_H_offset, dtype=torch.long, device=dev),
        cell_m_pad=torch.tensor(cell_m_pad, dtype=torch.long, device=dev),
        total_A_entries=total_A_entries,
        row_A_diag=torch.tensor(row_A_diag, dtype=torch.long, device=dev),
        n_lc_pairs=n_lc_pairs,
        sh_row_lc_pair=torch.tensor(sh_row_lc_pair, dtype=torch.long, device=dev),
        lcp_line=torch.tensor(lcp_line, dtype=torch.long, device=dev),
        lcp_cell=torch.tensor(lcp_cell, dtype=torch.long, device=dev),
        pp_a=torch.tensor(pp_a, dtype=torch.long, device=dev),
        pp_b=torch.tensor(pp_b, dtype=torch.long, device=dev),
        pp_line=torch.tensor(pp_line, dtype=torch.long, device=dev),
        pp_A_slot=torch.tensor(pp_A_slot, dtype=torch.long, device=dev),
        slow_idx=torch.tensor(np.asarray(slow_cols, dtype=np.int64), dtype=torch.long, device=dev),
        prior_groups=pg_compiled,
        gamma_prec=torch.tensor(g_prec, dtype=torch.float64, device=dev),
        bldg_steps_ptr=b_cell_starts,
        bldg_steps_val=cell_step,
        bldg_steps_cell=np.arange(total_cells, dtype=np.int64),
        unit_rows_ptr=u_starts,
        unit_rows_idx=ord_u,
    )


# ---------------------------------------------------------------------------
# Exact Batched 4-Level Linear Algebra Primitives (FP64)
# ---------------------------------------------------------------------------

def build_unit_W(
    cp: CompiledPanel,
    d_obs: torch.Tensor,      # (N,) observation precisions lam_i / sigma_i^2
    kappa_u: torch.Tensor,    # (U,) unit Student-t mixing weights
    sigma_s: float,
    sigma_d: float,
    tau_u: float,
    tau_line: float = 0.0,
) -> dict[str, Any]:
    """Compute exact unit-collapsed precision W_u = (D_u^{-1} + K_u)^{-1}, row sums, and log|I + K_u D_u|.

    Singleton-line units fold `tau_line^2` directly into `ss2_u_eff` (100% exact equivalence!).
    """
    ss2_u_raw = (sigma_s ** 2) / kappa_u  # (U,)
    l2 = tau_line ** 2
    ss2_u_eff = torch.where(cp.unit_is_singleton_line, ss2_u_raw + l2, ss2_u_raw) if l2 > 0.0 else ss2_u_raw
    sd2 = sigma_d ** 2

    # Single-row units
    w_single = torch.empty(0, dtype=torch.float64, device=cp.device)
    logdet_tot = torch.zeros((), dtype=torch.float64, device=cp.device)
    w_row = torch.zeros(cp.N, dtype=torch.float64, device=cp.device)

    if len(cp.single_rows) > 0:
        d_s = d_obs[cp.single_rows]
        k0_s = ss2_u_eff[cp.single_units] + sd2
        denom = 1.0 + d_s * k0_s
        w_single = d_s / denom
        w_row[cp.single_rows] = w_single
        logdet_tot = logdet_tot + torch.sum(torch.log(denom))

    # Multi-row unit buckets: exact stabilized Cholesky of S_u = I + D_u^{1/2} K_u D_u^{1/2}
    W_buckets: list[torch.Tensor] = []
    for ub in cp.unit_buckets:
        pad_k = ub["pad_k"]
        r_idx = ub["row_idx"]   # (M, k)
        mask = ub["mask"]       # (M, k)
        u_ids = ub["unit_ids"]  # (M,)
        dt = ub["dt"]           # (M, k, k)

        d_b = torch.where(mask, d_obs[r_idx], torch.zeros((), dtype=torch.float64, device=cp.device))
        sd_b = torch.sqrt(d_b)  # (M, k)
        K_b = ss2_u_eff[u_ids][:, None, None] + sd2 * torch.exp(-dt / tau_u)  # (M, k, k)
        eye = torch.eye(pad_k, dtype=torch.float64, device=cp.device)
        S_b = eye.unsqueeze(0) + (sd_b[:, :, None] * K_b) * sd_b[:, None, :]
        L_b = torch.linalg.cholesky(S_b)
        logdet_tot = logdet_tot + 2.0 * torch.sum(torch.log(torch.diagonal(L_b, dim1=-2, dim2=-1)))

        # Solve L_b X = diag(sd_b) -> W_b = X^T X!
        rhs = torch.diag_embed(sd_b)
        X_b = torch.linalg.solve_triangular(L_b, rhs, upper=False)
        W_b = torch.bmm(X_b.transpose(-1, -2), X_b)  # (M, k, k) exact SPD!
        W_buckets.append(W_b)

        rs = W_b.sum(dim=-1)  # (M, k) row sums (padded entries are 0)
        w_row.index_put_((r_idx[mask],), rs[mask])

    return {
        "w_single": w_single,
        "W_buckets": W_buckets,
        "w_row": w_row,
        "logdet_I_KD": logdet_tot,
        "d_obs": d_obs,
        "ss2_u_raw": ss2_u_raw,
        "ss2_u_eff": ss2_u_eff,
        "l2": l2,
        "sd2": sd2,
        "tau_u": tau_u,
    }


def apply_W_vec(cp: CompiledPanel, uw: dict[str, Any], vec: torch.Tensor) -> torch.Tensor:
    """Apply unit block-diagonal precision W to `(N,)` vector `vec`."""
    out = torch.zeros_like(vec)
    if len(cp.single_rows) > 0:
        out[cp.single_rows] = uw["w_single"] * vec[cp.single_rows]
    for ub, W_b in zip(cp.unit_buckets, uw["W_buckets"]):
        r_idx = ub["row_idx"]
        mask = ub["mask"]
        v_b = torch.where(mask, vec[r_idx], torch.zeros((), dtype=torch.float64, device=cp.device))
        res_b = torch.bmm(W_b, v_b.unsqueeze(-1)).squeeze(-1)
        out.index_put_((r_idx[mask],), res_b[mask])
    return out


def apply_W_mat(cp: CompiledPanel, uw: dict[str, Any], mat: torch.Tensor) -> torch.Tensor:
    """Apply unit block-diagonal precision W to `(N, K)` matrix `mat`."""
    out = torch.zeros_like(mat)
    if len(cp.single_rows) > 0:
        out[cp.single_rows] = uw["w_single"].unsqueeze(1) * mat[cp.single_rows]
    for ub, W_b in zip(cp.unit_buckets, uw["W_buckets"]):
        r_idx = ub["row_idx"]
        mask = ub["mask"]
        m_b = mat[r_idx] * mask.unsqueeze(-1).to(mat.dtype)  # (M, k, K)
        res_b = torch.bmm(W_b, m_b)
        out[r_idx[mask]] = res_b[mask]
    return out


def compute_line_and_cell_sums(
    cp: CompiledPanel,
    uw: dict[str, Any],
    e: torch.Tensor,          # (N,) residual y - Z beta
    tau_line: float,
) -> dict[str, Any]:
    """Compute exact Level-3 shared-line SM gains & Level-4 building-cell sums (A_b^{(2)}, g_b^{(2)})!"""
    w_row = uw["w_row"]
    We = apply_W_vec(cp, uw, e)
    l2 = tau_line ** 2
    use_sh = (l2 > 0.0) and (cp.L > 0)

    # Shared-line sufficient statistics (singleton lines are ALREADY folded into unit W!)
    c_line = torch.zeros(cp.L, dtype=torch.float64, device=cp.device)
    h_line = torch.zeros(cp.L, dtype=torch.float64, device=cp.device)
    v_lcp = torch.zeros(cp.n_lc_pairs, dtype=torch.float64, device=cp.device)
    if cp.L > 0 and len(cp.sh_rows) > 0:
        w_sh = w_row[cp.sh_rows]
        c_line.scatter_add_(0, cp.sh_line_id, w_sh)
        h_line.scatter_add_(0, cp.sh_line_id, We[cp.sh_rows])
        v_lcp.scatter_add_(0, cp.sh_row_lc_pair, w_sh)
    G_line = l2 / (1.0 + l2 * c_line) if use_sh else torch.zeros_like(c_line)

    # Raw unit-collapsed building-cell sums flat_A^{(1)} and flat_g^{(1)}
    flat_A = torch.zeros(cp.total_A_entries, dtype=torch.float64, device=cp.device)
    if len(cp.single_rows) > 0:
        flat_A.scatter_add_(0, cp.row_A_diag[cp.single_rows], uw["w_single"])
    for ub, W_b in zip(cp.unit_buckets, uw["W_buckets"]):
        slots = ub["A_slots"].reshape(-1)
        vals = W_b.reshape(-1)
        flat_A.scatter_add_(0, slots, vals)

    flat_g = torch.zeros(cp.total_cells, dtype=torch.float64, device=cp.device)
    flat_g.scatter_add_(0, cp.row_cell, We)

    # Exact Rank-1 Shared-Line Sherman-Morrison subtraction on flat_A and flat_g!
    if use_sh and len(cp.pp_line) > 0:
        sub_A = G_line[cp.pp_line] * v_lcp[cp.pp_a] * v_lcp[cp.pp_b]
        flat_A.scatter_add_(0, cp.pp_A_slot, -sub_A)
        sub_g = v_lcp * G_line[cp.lcp_line] * h_line[cp.lcp_line]
        flat_g.scatter_add_(0, cp.lcp_cell, -sub_g)

    # Exact unit (+ singleton line) + shared line marginal log-likelihood terms
    ll_unit = (
        -0.5 * cp.N * math.log(2.0 * math.pi)
        + 0.5 * torch.sum(torch.log(uw["d_obs"]))
        - 0.5 * uw["logdet_I_KD"]
        - 0.5 * torch.dot(e, We)
    )
    ll_line = (
        torch.sum(-0.5 * torch.log1p(l2 * c_line) + 0.5 * G_line * (h_line ** 2))
        if use_sh
        else torch.zeros((), dtype=torch.float64, device=cp.device)
    )

    return {
        "c_line": c_line,
        "h_line": h_line,
        "G_line": G_line,
        "v_lcp": v_lcp,
        "flat_A": flat_A,
        "flat_g": flat_g,
        "We": We,
        "ll_unit": ll_unit,
        "ll_line": ll_line,
    }


def build_tridiagonal_ar_prec(
    gaps: torch.Tensor,        # (Mb, m-1)
    gap_valid: torch.Tensor,   # (Mb, m-1) bool
    mask: torch.Tensor,        # (Mb, m) bool
    n_valid: torch.Tensor,     # (Mb,)
    sigma_ar: float,
    rho_ar: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact tridiagonal AR(1) prior precision Q_ar (Mb, m, m) & exact log|Q_ar| (Mb,)."""
    Mb, m = mask.shape
    dev = mask.device
    s_ar2 = sigma_ar ** 2
    Q = torch.zeros((Mb, m, m), dtype=torch.float64, device=dev)
    idx = torch.arange(m, device=dev)

    if s_ar2 <= 1e-18:
        # Degenerate zero-AR case: pin diagonal = 1e18 on valid cells, 1.0 on pad
        diag = torch.where(mask, torch.full((Mb, m), 1e18, dtype=torch.float64, device=dev), torch.ones((Mb, m), dtype=torch.float64, device=dev))
        Q[:, idx, idx] = diag
        logdet = n_valid * math.log(1e18)
        return Q, logdet

    s0 = 1.0 / s_ar2
    diag = torch.zeros((Mb, m), dtype=torch.float64, device=dev)
    diag[:, 0] = s0  # first valid step gets stationary precision 1/s_ar^2

    logdet = -n_valid * math.log(s_ar2)
    if m > 1:
        r = torch.where(gap_valid, torch.pow(torch.full_like(gaps, rho_ar), gaps), torch.zeros_like(gaps))
        one_m_r2 = torch.clamp(1.0 - r * r, min=1e-14)
        sk = torch.where(gap_valid, 1.0 / (s_ar2 * one_m_r2), torch.zeros_like(gaps))
        # Add r_k^2 s_k to position k-1, and s_k to position k
        diag[:, :-1] = diag[:, :-1] + (r * r) * sk
        diag[:, 1:] = diag[:, 1:] + sk
        off = -r * sk
        Q[:, idx[:-1], idx[1:]] = off
        Q[:, idx[1:], idx[:-1]] = off
        logdet = logdet - torch.sum(torch.where(gap_valid, torch.log(one_m_r2), torch.zeros_like(gaps)), dim=1)

    # Padded inactive cells get identity 1.0 on diagonal (contributes log(1)=0 to logdet!)
    diag = torch.where(mask, diag, torch.ones_like(diag))
    Q[:, idx, idx] = diag
    return Q, logdet


def building_level_ar_marginal_and_sample(
    cp: CompiledPanel,
    lc: dict[str, Any],
    tau_b_zone: torch.Tensor,  # (n_zones,)
    kappa_b: torch.Tensor,     # (B,)
    sigma_ar: float,
    rho_ar: float,
    *,
    draw_sample: bool = False,
    return_factors: bool = False,
) -> dict[str, Any]:
    """Exact Level-4 building (eta_b, a_b^{obs}) marginal log-likelihood AND optional exact joint draw!"""
    flat_A = lc["flat_A"]
    flat_g = lc["flat_g"]
    prec_eta_all = kappa_b / (tau_b_zone[cp.bldg_zone] ** 2)  # (B,)

    ll_bldg = torch.zeros((), dtype=torch.float64, device=cp.device)
    eta_draw = torch.zeros(cp.B, dtype=torch.float64, device=cp.device) if draw_sample else None
    a_cell_draw = torch.zeros(cp.total_cells, dtype=torch.float64, device=cp.device) if draw_sample else None
    factors: list[dict[str, torch.Tensor]] | None = [] if return_factors else None

    for bk in cp.bldg_cell_buckets:
        m = bk["m_pad"]
        Mb = bk["Mb"]
        off = bk["A_offset"]
        b_ids = bk["bldg_ids"]
        c_ids = bk["cell_ids"]
        mask = bk["mask"]

        A_b = flat_A[off : off + Mb * m * m].reshape(Mb, m, m)
        g_b = torch.where(mask, flat_g[c_ids], torch.zeros((), dtype=torch.float64, device=cp.device))

        # Assemble (1 + m) x (1 + m) collapsed data precision H_b^{(2)} and linear term h_b^{(2)}
        # Since 1_{n_b} = E_b 1_m: H_{0, 1:} = sum_row(A_b), H_{0, 0} = sum_all(A_b)!
        H_b = torch.zeros((Mb, m + 1, m + 1), dtype=torch.float64, device=cp.device)
        row_s = A_b.sum(dim=-1)  # (Mb, m)
        H_b[:, 0, 0] = row_s.sum(dim=-1)
        H_b[:, 0, 1:] = row_s
        H_b[:, 1:, 0] = row_s
        H_b[:, 1:, 1:] = A_b

        h_b = torch.zeros((Mb, m + 1), dtype=torch.float64, device=cp.device)
        h_b[:, 0] = g_b.sum(dim=-1)
        h_b[:, 1:] = g_b

        # Add exact prior precision P_b = block_diag(prec_eta, Q_ar)
        p_eta = prec_eta_all[b_ids]  # (Mb,)
        Q_ar, logdet_Q_ar = build_tridiagonal_ar_prec(
            bk["gaps"], bk["gap_valid"], mask, bk["n_valid"], sigma_ar, rho_ar
        )
        logdet_P = torch.log(p_eta) + logdet_Q_ar

        M_b = H_b.clone()
        M_b[:, 0, 0] = M_b[:, 0, 0] + p_eta
        M_b[:, 1:, 1:] = M_b[:, 1:, 1:] + Q_ar

        L_b = torch.linalg.cholesky(M_b)  # (Mb, m+1, m+1)
        logdet_M = 2.0 * torch.sum(torch.log(torch.diagonal(L_b, dim1=-2, dim2=-1)), dim=-1)
        u_sol = torch.linalg.solve_triangular(L_b, h_b.unsqueeze(-1), upper=False).squeeze(-1)
        quad = torch.sum(u_sol * u_sol, dim=-1)

        ll_bldg = ll_bldg + torch.sum(0.5 * logdet_P - 0.5 * logdet_M + 0.5 * quad)

        if draw_sample:
            eps = torch.randn((Mb, m + 1), dtype=torch.float64, device=cp.device)
            # Solve L_b^T theta = u_sol + eps -> exact draw from N(M_b^{-1} h_b, M_b^{-1})!
            theta_b = torch.linalg.solve_triangular(
                L_b.transpose(-1, -2), (u_sol + eps).unsqueeze(-1), upper=True
            ).squeeze(-1)
            eta_draw[b_ids] = theta_b[:, 0]
            a_vals = theta_b[:, 1:]
            a_cell_draw.index_put_((c_ids[mask],), a_vals[mask])

        if return_factors:
            factors.append({"L_b": L_b, "u_sol": u_sol, "c_ids": c_ids, "mask": mask, "b_ids": b_ids, "m_pad": m})

    return {
        "ll_bldg": ll_bldg,
        "ll_total": lc["ll_unit"] + lc["ll_line"] + ll_bldg,
        "eta": eta_draw,
        "a_cell": a_cell_draw,
        "factors": factors,
    }


def collapsed_3level_normal_eqs(
    cp: CompiledPanel,
    uw: dict[str, Any],
    tau_line: float,
    tau_b_zone: torch.Tensor,
    kappa_b: torch.Tensor,
    y_minus_ar: torch.Tensor,
    *,
    chunk_rows: int = 262144,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 3-level nested Woodbury normal equations `Z^T Omega^{(3)} Z` & `Z^T Omega^{(3)} y` (given a_b).

    Integrates out (eta_b, alpha_l, s_u, d_u) analytically with O(N) memory using exact
    rank-1 line SM followed by exact rank-1 building SM!
    """
    P = cp.P
    dev = cp.device
    w_row = uw["w_row"]
    l2 = tau_line ** 2
    use_sh = (l2 > 0.0) and (cp.L > 0) and (len(cp.sh_rows) > 0)

    # Level 3: shared-line SM factors (singleton lines already folded into W!)
    c_line = torch.zeros(cp.L, dtype=torch.float64, device=dev)
    if use_sh:
        w_sh = w_row[cp.sh_rows]
        c_line.scatter_add_(0, cp.sh_line_id, w_sh)
        G_line = l2 / (1.0 + l2 * c_line)
        psi_line = 1.0 / (1.0 + l2 * c_line)
        w2_row = w_row.clone()
        w2_row[cp.sh_rows] = psi_line[cp.sh_line_id] * w_sh
    else:
        G_line = torch.zeros_like(c_line)
        w2_row = w_row

    # Level 4 (static eta_b): building SM factors
    c_bldg = torch.zeros(cp.B, dtype=torch.float64, device=dev)
    c_bldg.scatter_add_(0, cp.bldg_id, w2_row)
    v_b = (tau_b_zone[cp.bldg_zone] ** 2) / kappa_b
    G_bldg = v_b / (1.0 + v_b * c_bldg)

    # First compute y-side rhs: Omega^{(3)} y_eff
    Wy = apply_W_vec(cp, uw, y_minus_ar)
    if use_sh:
        hl_y = torch.zeros(cp.L, dtype=torch.float64, device=dev)
        hl_y.scatter_add_(0, cp.sh_line_id, Wy[cp.sh_rows])
        om2_y = Wy.clone()
        om2_y[cp.sh_rows] = om2_y[cp.sh_rows] - w_row[cp.sh_rows] * (G_line * hl_y)[cp.sh_line_id]
    else:
        om2_y = Wy
    hb_y = torch.zeros(cp.B, dtype=torch.float64, device=dev)
    hb_y.scatter_add_(0, cp.bldg_id, om2_y)
    om3_y = om2_y - w2_row * (G_bldg * hb_y)[cp.bldg_id]

    # Exact Z^T W Z + rhs = Z^T om3_y in column/row chunks (keeps peak GPU memory low!)
    ZtOZ = torch.zeros((P, P), dtype=torch.float64, device=dev)
    ZtOy = torch.zeros(P, dtype=torch.float64, device=dev)

    # Accumulate Z^T om3_y in row chunks
    for st in range(0, cp.N, chunk_rows):
        en = min(st + chunk_rows, cp.N)
        Zc = cp.Z[st:en].to(torch.float64)
        ZtOy.add_(Zc.T @ om3_y[st:en])

    # Accumulate single-row units into ZtOZ in chunks
    n_s = len(cp.single_rows)
    for st in range(0, n_s, chunk_rows):
        en = min(st + chunk_rows, n_s)
        rows = cp.single_rows[st:en]
        ws = uw["w_single"][st:en]
        Zc = cp.Z[rows].to(torch.float64)
        ZtOZ.add_(Zc.T @ (Zc * ws.unsqueeze(1)))

    # Accumulate multi-row units into ZtOZ via exact batched W_b
    for ub, W_b in zip(cp.unit_buckets, uw["W_buckets"]):
        M_u, pad_k = ub["row_idx"].shape
        batch_u = max(1, chunk_rows // max(pad_k, 1))
        for st in range(0, M_u, batch_u):
            en = min(st + batch_u, M_u)
            r_b = ub["row_idx"][st:en]
            m_b = ub["mask"][st:en]
            Z_b = cp.Z[r_b].to(torch.float64) * m_b.unsqueeze(-1)
            WZ_b = torch.bmm(W_b[st:en], Z_b)
            ZtOZ.add_(Z_b.reshape(-1, P).T @ WZ_b.reshape(-1, P))

    # Step B & C: Subtract Shared-Line Rank-1 SM & Building Rank-1 SM!
    if use_sh:
        _subtract_group_rank1(
            ZtOZ, cp.Z, cp.sh_line_id, w_row[cp.sh_rows], G_line, cp.L,
            row_subset=cp.sh_rows, chunk_rows=chunk_rows,
        )
    _subtract_group_rank1(ZtOZ, cp.Z, cp.bldg_id, w2_row, G_bldg, cp.B, chunk_rows=chunk_rows)

    # Symmetrize cleanly
    ZtOZ = 0.5 * (ZtOZ + ZtOZ.T)
    return ZtOZ, ZtOy


def _subtract_group_rank1(
    ZtOZ: torch.Tensor,
    Z: torch.Tensor,
    grp_id: torch.Tensor,
    row_wt: torch.Tensor,
    grp_gain: torch.Tensor,
    n_grps: int,
    *,
    row_subset: torch.Tensor | None = None,
    chunk_rows: int = 262144,
    col_tile: int = 384,
) -> None:
    """In-place exact subtraction `ZtOZ -= sum_g grp_gain[g] * s_g s_g^T` where `s_g = sum_{i in g} row_wt[i] * Z[i]`."""
    P = Z.shape[1]
    N_eff = len(row_subset) if row_subset is not None else Z.shape[0]
    dev = Z.device
    sqrt_g = torch.sqrt(torch.clamp(grp_gain, min=0.0))  # (n_grps,)

    # Direct single-pass GEMM up to ~3.2 GB on CUDA (400M float64) or ~200 MB on CPU!
    direct_lim = 400_000_000 if dev.type == "cuda" else 25_000_000
    if n_grps * P <= direct_lim:
        S = torch.zeros((n_grps, P), dtype=torch.float64, device=dev)
        for st in range(0, N_eff, chunk_rows):
            en = min(st + chunk_rows, N_eff)
            Zc = (Z[row_subset[st:en]] if row_subset is not None else Z[st:en]).to(torch.float64) * row_wt[st:en].unsqueeze(1)
            S.index_add_(0, grp_id[st:en], Zc)
        S.mul_(sqrt_g.unsqueeze(1))
        ZtOZ.sub_(S.T @ S)
        return

    # Tiled in columns for very large (n_grps, P)
    n_tiles = (P + col_tile - 1) // col_tile
    tiles: list[torch.Tensor] = []
    for ti in range(n_tiles):
        c0 = ti * col_tile
        c1 = min(c0 + col_tile, P)
        Si = torch.zeros((n_grps, c1 - c0), dtype=torch.float64, device=dev)
        for st in range(0, N_eff, chunk_rows):
            en = min(st + chunk_rows, N_eff)
            Zc = (Z[row_subset[st:en], c0:c1] if row_subset is not None else Z[st:en, c0:c1]).to(torch.float64) * row_wt[st:en].unsqueeze(1)
            Si.index_add_(0, grp_id[st:en], Zc)
        Si.mul_(sqrt_g.unsqueeze(1))
        for tj, Sj in enumerate(tiles):
            j0 = tj * col_tile
            j1 = min(j0 + col_tile, P)
            blk = Sj.T @ Si
            ZtOZ[j0:j1, c0:c1].sub_(blk)
            ZtOZ[c0:c1, j0:j1].sub_(blk.T)
        ZtOZ[c0:c1, c0:c1].sub_(Si.T @ Si)
        tiles.append(Si)


def collapsed_4level_slow_normal_eqs(
    cp: CompiledPanel,
    uw: dict[str, Any],
    lc: dict[str, Any],
    bldg_factors: list[dict[str, torch.Tensor]],
    Z_s: torch.Tensor,     # (N, P_s) float64
    e_other: torch.Tensor, # (N,) float64 = y - Z_{-s} beta_{-s}
    tau_line: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """EXACT 4-level collapsed normal equations `Z_s^T Omega^{(4)} Z_s` & `Z_s^T Omega^{(4)} e_other`!

    Integrates out ALL FOUR latent levels (eta_b, a_b, alpha_l, s_u, d_u) simultaneously!
    """
    dev = cp.device
    P_s = Z_s.shape[1]
    w_row = uw["w_row"]
    G_line = lc["G_line"]
    l2 = tau_line ** 2
    use_sh = (l2 > 0.0) and (cp.L > 0) and (len(cp.sh_rows) > 0)

    # 1. U1 = W Z_s, then U2 = Omega^{(2)} Z_s (shared lines only!)
    U1 = apply_W_mat(cp, uw, Z_s)
    if use_sh:
        S_l = torch.zeros((cp.L, P_s), dtype=torch.float64, device=dev)
        S_l.index_add_(0, cp.sh_line_id, U1[cp.sh_rows])
        U2 = U1.clone()
        U2[cp.sh_rows] = U2[cp.sh_rows] - (w_row[cp.sh_rows] * G_line[cp.sh_line_id]).unsqueeze(1) * S_l[cp.sh_line_id]
        Q_mat = Z_s.T @ U1 - (S_l * G_line.unsqueeze(1)).T @ S_l
    else:
        U2 = U1
        Q_mat = Z_s.T @ U1

    # Also compute e-side Omega^{(2)} e_other and building cell sums g_e^{(2)}
    We_o = apply_W_vec(cp, uw, e_other)
    if use_sh:
        hl_o = torch.zeros(cp.L, dtype=torch.float64, device=dev)
        hl_o.scatter_add_(0, cp.sh_line_id, We_o[cp.sh_rows])
        om2_e = We_o.clone()
        om2_e[cp.sh_rows] = om2_e[cp.sh_rows] - w_row[cp.sh_rows] * (G_line * hl_o)[cp.sh_line_id]
    else:
        om2_e = We_o
    rhs = Z_s.T @ om2_e

    # 2. Scatter cell sums G_cell = E^T U2 (total_cells, P_s) and g_cell = E^T om2_e (total_cells,)
    G_cell = torch.zeros((cp.total_cells, P_s), dtype=torch.float64, device=dev)
    G_cell.index_add_(0, cp.row_cell, U2)
    g_cell = torch.zeros(cp.total_cells, dtype=torch.float64, device=dev)
    g_cell.scatter_add_(0, cp.row_cell, om2_e)

    # 3. Subtract exact building-level+AR(1) Schur complement: sum_b J_b^T M_b^{-1} J_b!
    for f in bldg_factors:
        L_b = f["L_b"]      # (Mb, m+1, m+1)
        c_ids = f["c_ids"]  # (Mb, m)
        mask = f["mask"]    # (Mb, m)
        Mb, m = c_ids.shape

        Gb = G_cell[c_ids] * mask.unsqueeze(-1)  # (Mb, m, P_s)
        gb = torch.where(mask, g_cell[c_ids], torch.zeros((), dtype=torch.float64, device=dev))  # (Mb, m)

        # J_b = [sum_row(Gb); Gb] of shape (Mb, m+1, P_s), h_b = [sum(gb); gb] of shape (Mb, m+1)
        Jb = torch.zeros((Mb, m + 1, P_s), dtype=torch.float64, device=dev)
        Jb[:, 0, :] = Gb.sum(dim=1)
        Jb[:, 1:, :] = Gb

        hb = torch.zeros((Mb, m + 1), dtype=torch.float64, device=dev)
        hb[:, 0] = gb.sum(dim=1)
        hb[:, 1:] = gb

        V = torch.linalg.solve_triangular(L_b, Jb, upper=False)            # (Mb, m+1, P_s)
        u_o = torch.linalg.solve_triangular(L_b, hb.unsqueeze(-1), upper=False).squeeze(-1)  # (Mb, m+1)

        V_flat = V.reshape(-1, P_s)
        Q_mat.sub_(V_flat.T @ V_flat)
        rhs.sub_(V_flat.T @ u_o.reshape(-1))

    Q_mat = 0.5 * (Q_mat + Q_mat.T)
    return Q_mat, rhs


def draw_lines_and_units_exact(
    cp: CompiledPanel,
    uw: dict[str, Any],
    lc: dict[str, Any],
    e_base: torch.Tensor,   # y - Z beta (N,)
    eta_b: torch.Tensor,    # (B,)
    a_cell: torch.Tensor,   # (total_cells,)
    tau_line: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact joint back-sampling of shared `alpha_line`, singleton `alpha_singleton`, `s_u`, and `u_vec`!

    Uses exact Matheron's rule for `(c_u, u_vec)` followed by exact conditional Gaussian splitting
    `s_u | c_u` for singleton-line units (100% exact joint posterior equivalence!).
    Note: `u_vec` holds `s_u + d_u(t)` on shared-line rows and `(alpha_singleton + s_u + d_u(t))`
    on singleton-line rows so `alpha_row + u_vec = alpha_l + s_u + d_u(t)` everywhere!
    """
    dev = cp.device
    l2 = tau_line ** 2
    use_sh = (l2 > 0.0) and (cp.L > 0) and (len(cp.sh_rows) > 0)

    # 4b. Draw shared alpha_line | (eta_b, a_b) with (s_u, d_u) integrated out!
    alpha_row = torch.zeros(cp.N, dtype=torch.float64, device=dev)
    if use_sh:
        on_ar = torch.zeros(cp.L, dtype=torch.float64, device=dev)
        on_ar.scatter_add_(0, cp.lcp_line, lc["v_lcp"] * a_cell[cp.lcp_cell])
        mean_l = lc["G_line"] * (lc["h_line"] - lc["c_line"] * eta_b[cp.line_bldg] - on_ar)
        alpha_line = mean_l + torch.sqrt(torch.clamp(lc["G_line"], min=0.0)) * torch.randn(cp.L, dtype=torch.float64, device=dev)
        alpha_row[cp.sh_rows] = alpha_line[cp.sh_line_id]
    else:
        alpha_line = torch.zeros(cp.L, dtype=torch.float64, device=dev)

    # 4c. Draw (c_u, u_vec) jointly | (eta_b, a_b, alpha_shared) via exact Matheron's rule!
    e_cond = e_base - eta_b[cp.bldg_id] - a_cell[cp.row_cell] - alpha_row
    ss2_u_raw = uw["ss2_u_raw"]
    ss2_u_eff = uw["ss2_u_eff"]
    sd2 = uw["sd2"]
    tau_u = uw["tau_u"]
    d_obs = uw["d_obs"]

    c_draw = torch.zeros(cp.U, dtype=torch.float64, device=dev)
    u_draw = torch.zeros(cp.N, dtype=torch.float64, device=dev)

    # Single-row units: exact closed-form conditional Gaussian for (c_u, u_i)
    if len(cp.single_rows) > 0:
        r_s = cp.single_rows
        u_s = cp.single_units
        c_star = torch.sqrt(ss2_u_eff[u_s]) * torch.randn(len(u_s), dtype=torch.float64, device=dev)
        d_star = math.sqrt(sd2) * torch.randn(len(u_s), dtype=torch.float64, device=dev)
        u_star = c_star + d_star
        eps_star = torch.randn(len(u_s), dtype=torch.float64, device=dev) / torch.sqrt(d_obs[r_s])
        innov = uw["w_single"] * (e_cond[r_s] - u_star - eps_star)
        u_draw[r_s] = u_star + (ss2_u_eff[u_s] + sd2) * innov
        c_draw[u_s] = c_star + ss2_u_eff[u_s] * innov

    # Multi-row unit buckets: exact Matheron draw!
    for ub, W_b in zip(cp.unit_buckets, uw["W_buckets"]):
        pad_k = ub["pad_k"]
        r_idx = ub["row_idx"]   # (M, k)
        mask = ub["mask"]       # (M, k)
        u_ids = ub["unit_ids"]  # (M,)
        dt = ub["dt"]           # (M, k, k)
        M_u = len(u_ids)

        c_star = torch.sqrt(ss2_u_eff[u_ids]) * torch.randn(M_u, dtype=torch.float64, device=dev)  # (M,)
        if sd2 > 0.0:
            z_ou = torch.randn((M_u, pad_k), dtype=torch.float64, device=dev)
            d_star = torch.zeros((M_u, pad_k), dtype=torch.float64, device=dev)
            d_star[:, 0] = math.sqrt(sd2) * z_ou[:, 0]
            for j in range(1, pad_k):
                rho_j = torch.exp(-dt[:, j, j - 1] / tau_u)
                d_star[:, j] = rho_j * d_star[:, j - 1] + math.sqrt(sd2) * torch.sqrt(torch.clamp(1.0 - rho_j * rho_j, min=0.0)) * z_ou[:, j]
        else:
            d_star = torch.zeros((M_u, pad_k), dtype=torch.float64, device=dev)

        u_star = (c_star.unsqueeze(1) + d_star) * mask
        d_b = torch.where(mask, d_obs[r_idx], torch.ones((), dtype=torch.float64, device=dev))
        eps_star = (torch.randn((M_u, pad_k), dtype=torch.float64, device=dev) / torch.sqrt(d_b)) * mask
        e_b = torch.where(mask, e_cond[r_idx], torch.zeros((), dtype=torch.float64, device=dev))

        innov = torch.bmm(W_b, (e_b - u_star - eps_star).unsqueeze(-1)).squeeze(-1)  # (M, k)
        K_b = ss2_u_eff[u_ids][:, None, None] + sd2 * torch.exp(-dt / tau_u)
        u_post = u_star + torch.bmm(K_b, innov.unsqueeze(-1)).squeeze(-1)
        c_post = c_star + ss2_u_eff[u_ids] * innov.sum(dim=-1)

        u_draw.index_put_((r_idx[mask],), u_post[mask])
        c_draw[u_ids] = c_post

    # Exact conditional Gaussian split c_u = s_u + alpha_singleton for singleton-line units!
    s_draw = c_draw.clone()
    alpha_singleton = torch.zeros(cp.U, dtype=torch.float64, device=dev)
    if l2 > 0.0 and torch.any(cp.unit_is_singleton_line):
        ms = cp.unit_is_singleton_line
        v_u = ss2_u_raw[ms]
        v_tot = v_u + l2
        s_mu = (v_u / v_tot) * c_draw[ms]
        s_sd = torch.sqrt(torch.clamp(v_u * l2 / v_tot, min=0.0))
        s_sing = s_mu + s_sd * torch.randn(int(ms.sum().item()), dtype=torch.float64, device=dev)
        s_draw[ms] = s_sing
        alpha_singleton[ms] = c_draw[ms] - s_sing

    return alpha_line, alpha_singleton, s_draw, u_draw


# ---------------------------------------------------------------------------
# Slice Sampler & Symmetric Laplace-MH for gamma_H
# ---------------------------------------------------------------------------

def slice_sample_1d(
    x0: float,
    lp0: float,
    logp_fn,
    width: float,
    rng: np.random.Generator,
    *,
    lo: float = -20.0,
    hi: float = 20.0,
    max_steps: int = 8,
) -> tuple[float, float]:
    """Neal (2003) stepping-out + shrinkage 1D slice sampler (exact invariant transition)."""
    logy = lp0 - float(rng.exponential(1.0))
    u = float(rng.uniform(0.0, 1.0))
    L = max(lo, x0 - u * width)
    R = min(hi, L + width)
    J = int(rng.integers(0, max_steps))
    K = max_steps - 1 - J

    while J > 0 and L > lo and logp_fn(L) > logy:
        L = max(lo, L - width)
        J -= 1
    while K > 0 and R < hi and logp_fn(R) > logy:
        R = min(hi, R + width)
        K -= 1

    for _ in range(40):
        x1 = float(rng.uniform(L, R))
        lp1 = logp_fn(x1)
        if lp1 >= logy:
            return x1, lp1
        if x1 < x0:
            L = x1
        else:
            R = x1
    return x0, lp0


def slice_along_directions(
    x0: np.ndarray,
    lp0: float,
    logp_fn,
    dirs: np.ndarray,       # (K, K) columns are slice directions (with step length baked in!)
    lo: np.ndarray,         # (K,) box lower bounds
    hi: np.ndarray,         # (K,) box upper bounds
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Exact box-bounded directional slice sampling along each column of `dirs` (100% invariant!)."""
    x = np.asarray(x0, dtype=np.float64).copy()
    lp = float(lp0)
    K = len(x)
    for j in range(dirs.shape[1]):
        v = dirs[:, j]
        # Exact intersection of box [lo, hi] with line x + t * v
        t_min, t_max = -1e9, 1e9
        for k in range(K):
            vk = float(v[k])
            if vk > 1e-12:
                t_min = max(t_min, (float(lo[k]) - float(x[k])) / vk)
                t_max = min(t_max, (float(hi[k]) - float(x[k])) / vk)
            elif vk < -1e-12:
                t_min = max(t_min, (float(hi[k]) - float(x[k])) / vk)
                t_max = min(t_max, (float(lo[k]) - float(x[k])) / vk)
        if t_max <= t_min + 1e-12:
            continue
        t_cur = 0.0
        # Clamp numerical drift at box edge safely
        t_min = min(t_min, 0.0)
        t_max = max(t_max, 0.0)
        t_new, lp = slice_sample_1d(
            t_cur, lp, lambda t: logp_fn(x + t * v), width=1.0, rng=rng, lo=t_min, hi=t_max
        )
        if t_new != 0.0:
            x = np.clip(x + t_new * v, lo, hi)
    return x, lp


def conditional_dirs(dirs: np.ndarray, H: np.ndarray, scale: float = 3.5) -> np.ndarray | None:
    """Compute curvature-adapted slice directions `scale * dirs @ V / sqrt(w)` from negative Hessian `-H`.

    Exact equivalent of `rentfrontier.drift.conditional_dirs` — diagonalizes every variance ridge
    in the collapsed conditional scale density! Returns None if `-H` is not SPD.
    """
    if not np.all(np.isfinite(H)):
        return None
    neg_H = -0.5 * (H + H.T)
    w, V = np.linalg.eigh(neg_H)
    if float(w.min()) <= 1e-8:
        return None
    # Clamp extreme condition ratios safely so directions stay well-scaled
    w_cl = np.maximum(w, 1e-4)
    root = V / np.sqrt(w_cl)[None, :]
    out = scale * (dirs @ root)
    # Cap max column L2 norm to 1.5 in log-scale coordinates
    norms = np.linalg.norm(out, axis=0, keepdims=True)
    out = np.where(norms > 1.5, out * (1.5 / np.maximum(norms, 1e-12)), out)
    return out


def _fd_hessian(logp_fn, x0: np.ndarray, dirs: np.ndarray, lo: np.ndarray, hi: np.ndarray, h: float = 0.05) -> np.ndarray:
    """Finite-difference Hessian of `logp_fn(x0 + dirs @ a)` at `a = 0`."""
    K = dirs.shape[1]
    # Shrink h if near box boundary
    h_eff = h
    for _ in range(5):
        ok = True
        for i in range(K):
            p1 = x0 + h_eff * dirs[:, i]
            p2 = x0 - h_eff * dirs[:, i]
            if np.any(p1 <= lo + 1e-6) or np.any(p1 >= hi - 1e-6) or np.any(p2 <= lo + 1e-6) or np.any(p2 >= hi - 1e-6):
                ok = False
                break
        if ok:
            break
        h_eff *= 0.5
    f0 = float(logp_fn(x0))
    up = np.empty(K, dtype=np.float64)
    dn = np.empty(K, dtype=np.float64)
    for i in range(K):
        up[i] = float(logp_fn(np.clip(x0 + h_eff * dirs[:, i], lo, hi)))
        dn[i] = float(logp_fn(np.clip(x0 - h_eff * dirs[:, i], lo, hi)))
    H = np.zeros((K, K), dtype=np.float64)
    inv_h2 = 1.0 / (h_eff * h_eff)
    for i in range(K):
        H[i, i] = (up[i] - 2.0 * f0 + dn[i]) * inv_h2
    for i in range(K):
        for j in range(i + 1, K):
            fpp = float(logp_fn(np.clip(x0 + h_eff * (dirs[:, i] + dirs[:, j]), lo, hi)))
            fmm = float(logp_fn(np.clip(x0 - h_eff * (dirs[:, i] + dirs[:, j]), lo, hi)))
            hij = 0.5 * (fpp + fmm - up[i] - dn[i] - up[j] - dn[j] + 2.0 * f0) * inv_h2
            H[i, j] = hij
            H[j, i] = hij
    return H


def _student_t_gamma_logp_grad_hess(
    H: torch.Tensor,
    r2: torch.Tensor,
    gamma: torch.Tensor,
    nu_obs: float,
    gamma_prec: torch.Tensor,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Exact marginalized Student-t log-posterior, gradient, and expected Fisher / exact Hessian for gamma_H."""
    eta = torch.clamp(H @ gamma, -6.0, 4.0)
    inv_sig2 = torch.exp(-2.0 * eta)
    q = (r2 * inv_sig2) / nu_obs
    denom = 1.0 + q
    # log p(r | gamma) = sum_i [ -eta_i - 0.5*(nu+1) * log(1 + r_i^2 / (nu * sig_i^2)) ] - 0.5 * gamma^T P gamma
    lp = -torch.sum(eta) - 0.5 * (nu_obs + 1.0) * torch.sum(torch.log(denom)) - 0.5 * float(gamma @ (gamma_prec @ gamma))

    # d lp / d eta_i = -1 + (nu+1) * q / (1 + q)
    g_eta = -1.0 + (nu_obs + 1.0) * (q / denom)
    grad = H.T @ g_eta - gamma_prec @ gamma

    # Exact negative Hessian wrt eta_i: -d^2 lp / d eta_i^2 = 2 * (nu+1) * q / (1 + q)^2 >= 0 (ALWAYS SPD!)
    # Wait: verify! d/d(eta) [q/(1+q)] = -2q / (1+q)^2, so d^2 lp / d eta^2 = -2*(nu+1)*q/(1+q)^2 <= 0!
    # The exact Student-t log-likelihood is STRICTLY CONCAVE in log(sigma_i) = eta_i for every r_i != 0!!
    w_hess = 2.0 * (nu_obs + 1.0) * (q / (denom * denom))
    neg_hess = H.T @ (H * w_hess.unsqueeze(1)) + gamma_prec
    return float(lp), grad, 0.5 * (neg_hess + neg_hess.T)


def update_gamma_H_exact_mh(
    cp: CompiledPanel,
    r: torch.Tensor,
    gamma_cur: torch.Tensor,
    nu_obs: float,
    rng: np.random.Generator,
    step_scale: float = 1.0,
) -> tuple[torch.Tensor, bool]:
    """EXACT Metropolis-Hastings update for gamma_H with symmetric local Gaussian-Newton proposal!

    Evaluates BOTH forward q(gamma* | gamma) AND reverse q(gamma | gamma*) explicitly using
    one Newton step from each state — 100% satisfies detailed balance (unlike Gemini's broken
    asymmetric independence MH!).
    """
    r2 = r * r
    lp_cur, g_cur, P_cur = _student_t_gamma_logp_grad_hess(cp.H, r2, gamma_cur, nu_obs, cp.gamma_prec)
    L_cur = torch.linalg.cholesky(P_cur)
    # One damped Newton step gives local proposal mean mu_cur
    delta_cur = torch.cholesky_solve(g_cur.unsqueeze(-1), L_cur).squeeze(-1)
    mu_cur = gamma_cur + step_scale * delta_cur
    # Proposal precision = P_cur / step_scale^2 (scaled covariance = step_scale^2 * P_cur^{-1})
    z = torch.tensor(rng.standard_normal(cp.H_dim), dtype=torch.float64, device=cp.device)
    gamma_prop = mu_cur + step_scale * torch.linalg.solve_triangular(L_cur.T, z.unsqueeze(-1), upper=True).squeeze(-1)

    # Reverse proposal from gamma_prop!
    lp_prop, g_prop, P_prop = _student_t_gamma_logp_grad_hess(cp.H, r2, gamma_prop, nu_obs, cp.gamma_prec)
    try:
        L_prop = torch.linalg.cholesky(P_prop)
    except RuntimeError:
        return gamma_cur, False
    delta_prop = torch.cholesky_solve(g_prop.unsqueeze(-1), L_prop).squeeze(-1)
    mu_prop = gamma_prop + step_scale * delta_prop

    # Log proposal densities log q(prop | cur) and log q(cur | prop)
    d_fwd = (gamma_prop - mu_cur) / step_scale
    d_rev = (gamma_cur - mu_prop) / step_scale
    # q(y | x) ~ N(mu(x), step_scale^2 P(x)^{-1}) -> log q = 0.5 log|P(x)| - 0.5 ||L(x)^T d||^2 + const
    logdet_cur = 2.0 * float(torch.sum(torch.log(torch.diagonal(L_cur))))
    logdet_prop = 2.0 * float(torch.sum(torch.log(torch.diagonal(L_prop))))
    lq_fwd = 0.5 * logdet_cur - 0.5 * float(torch.sum((L_cur.T @ d_fwd) ** 2))
    lq_rev = 0.5 * logdet_prop - 0.5 * float(torch.sum((L_prop.T @ d_rev) ** 2))

    log_acc = (lp_prop + lq_rev) - (lp_cur + lq_fwd)
    if math.log(max(float(rng.uniform()), 1e-300)) < log_acc:
        return gamma_prop, True
    return gamma_cur, False


# ---------------------------------------------------------------------------
# Full 4-Level Dynamic PCG Sampler State & Runner
# ---------------------------------------------------------------------------

@dataclass
class ChainState:
    beta: torch.Tensor              # (P,)
    lambdas: np.ndarray             # (n_groups,)
    gamma_H: torch.Tensor           # (H_dim,)
    sigma_s: float
    sigma_d: float
    tau_u: float
    tau_line: float
    tau_b_zone: torch.Tensor        # (n_zones,)
    sigma_ar: float
    rho_ar: float
    lam_obs: torch.Tensor           # (N,)
    kappa_u: torch.Tensor           # (U,)
    kappa_b: torch.Tensor           # (B,)
    eta_b: torch.Tensor             # (B,)
    a_cell: torch.Tensor            # (total_cells,)
    alpha_line: torch.Tensor        # (L,) shared architectural lines
    alpha_singleton: torch.Tensor   # (U,) exact conditional draw for 1-unit folded lines
    s_u: torch.Tensor               # (U,)
    u_vec: torch.Tensor             # (N,)
    dirs_u: np.ndarray | None = None  # adapted slice directions for (g0, log ss, log sd, log tu, log tl)
    dirs_b: np.ndarray | None = None  # adapted slice directions for (log tb_z..., log sar, logit rho)


def _active_u_spec(spec: ModelSpec) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Joint collapsed scale coordinates: (g0, [log_ss, log_sd, log_tu], [log_tl], [log_sar, logit_rho]).

    Coupling (g0, unit OU, line) WITH (sigma_ar, rho_ar) inside ONE curvature-adapted directional
    slice block eliminates the observation-vs-building-AR variance ridge completely!
    """
    names = ["g0"]
    lo = [-5.5]
    hi = [0.5]
    widths = [0.12]
    if spec.sample_unit_ou:
        names.extend(["log_ss", "log_sd", "log_tu"])
        lo.extend([-6.5, -6.5, -2.5])
        hi.extend([-0.2, -0.2, 4.0])
        widths.extend([0.25, 0.30, 0.45])
    if spec.sample_line:
        names.append("log_tl")
        lo.append(-7.0)
        hi.append(-0.3)
        widths.append(0.25)
    if spec.sample_ar:
        names.extend(["log_sar", "logit_rho"])
        lo.extend([-6.5, -3.0])
        hi.extend([-0.2, 6.0])
        widths.extend([0.18, 0.35])
    return names, np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64), np.diag(widths)


def _active_b_spec(cp: CompiledPanel, spec: ModelSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = [-5.5] * cp.n_zones
    hi = [0.5] * cp.n_zones
    widths = [0.15] * cp.n_zones
    if spec.sample_ar:
        lo.extend([-6.5, -3.0])
        hi.extend([-0.2, 6.0])
        widths.extend([0.15, 0.35])
    return np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64), np.diag(widths)


def init_chain_state(cp: CompiledPanel, spec: ModelSpec, seed: int) -> ChainState:
    """Overdispersed chain initialization (fixed prior precisions NEVER randomized!)."""
    rng = np.random.default_rng(seed)
    dev = cp.device
    lambdas = np.array([pg["init_lambda"] for pg in cp.prior_groups], dtype=np.float64)

    gamma_H = torch.zeros(cp.H_dim, dtype=torch.float64, device=dev)
    gamma_H[0] = math.log(0.055) + float(rng.normal(0.0, 0.15))

    sigma_s = float(0.055 * math.exp(rng.normal(0.0, 0.25))) if spec.sample_unit_ou else 0.05
    sigma_d = float(0.030 * math.exp(rng.normal(0.0, 0.25))) if spec.sample_unit_ou else 0.0
    tau_u = float(2.5 * math.exp(rng.normal(0.0, 0.30))) if spec.sample_unit_ou else 3.0
    tau_line = float(0.035 * math.exp(rng.normal(0.0, 0.25))) if spec.sample_line else 0.0
    tau_b_zone = torch.tensor(
        0.13 * np.exp(rng.normal(0.0, 0.25, size=cp.n_zones)), dtype=torch.float64, device=dev
    )
    sigma_ar = float(0.065 * math.exp(rng.normal(0.0, 0.25))) if spec.sample_ar else 0.0
    rho_ar = float(1.0 / (1.0 + math.exp(-(2.6 + rng.normal(0.0, 0.35))))) if spec.sample_ar else 0.90

    beta_init = torch.zeros(cp.P, dtype=torch.float64, device=dev)
    beta_init[0] = float(cp.y.mean()) + float(rng.normal(0.0, 0.05))
    _, _, _, dirs_u0 = _active_u_spec(spec)
    _, _, dirs_b0 = _active_b_spec(cp, spec)

    return ChainState(
        beta=beta_init,
        lambdas=lambdas,
        gamma_H=gamma_H,
        sigma_s=sigma_s,
        sigma_d=sigma_d,
        tau_u=tau_u,
        tau_line=tau_line,
        tau_b_zone=tau_b_zone,
        sigma_ar=sigma_ar,
        rho_ar=rho_ar,
        lam_obs=torch.ones(cp.N, dtype=torch.float64, device=dev),
        kappa_u=torch.ones(cp.U, dtype=torch.float64, device=dev),
        kappa_b=torch.ones(cp.B, dtype=torch.float64, device=dev),
        eta_b=torch.zeros(cp.B, dtype=torch.float64, device=dev),
        a_cell=torch.zeros(cp.total_cells, dtype=torch.float64, device=dev),
        alpha_line=torch.zeros(cp.L, dtype=torch.float64, device=dev),
        alpha_singleton=torch.zeros(cp.U, dtype=torch.float64, device=dev),
        s_u=torch.zeros(cp.U, dtype=torch.float64, device=dev),
        u_vec=torch.zeros(cp.N, dtype=torch.float64, device=dev),
        dirs_u=dirs_u0,
        dirs_b=dirs_b0,
    )


def _assemble_prior_precision(cp: CompiledPanel, lambdas: np.ndarray) -> torch.Tensor:
    P_prior = torch.zeros((cp.P, cp.P), dtype=torch.float64, device=cp.device)
    for gi, pg in enumerate(cp.prior_groups):
        s, e = pg["start"], pg["end"]
        P_prior[s:e, s:e] = lambdas[gi] * pg["P_template"]
    return P_prior


def _halfnormal_logp(val: float, scale: float) -> float:
    return -0.5 * (val / scale) ** 2 + math.log(max(val, 1e-300))  # includes Jacobian d(val)/d(log val) = val!


def pcg_sweep(
    cp: CompiledPanel,
    st: ChainState,
    spec: ModelSpec,
    rng: np.random.Generator,
    *,
    Z_slow_f64: torch.Tensor | None = None,
    chunk_rows: int = 262144,
    fixed_scales: bool = False,
    adapt_curvature: bool = False,
) -> dict[str, Any]:
    """Execute ONE strictly invariant 4-level Partially Collapsed Gibbs sweep.

    NOTE: `adapt_curvature=True` may ONLY be called during warmup (NEVER post-warmup!).
    """
    dev = cp.device
    sig_obs = torch.exp(torch.clamp(cp.H @ st.gamma_H, -6.0, 4.0))
    d_obs = st.lam_obs / (sig_obs * sig_obs)

    # ------------------------------------------------------------------
    # STEP 1: Collapsed global beta draw | a_cell (integrating out eta_b, alpha_l, s_u, d_u)
    # ------------------------------------------------------------------
    uw = build_unit_W(cp, d_obs, st.kappa_u, st.sigma_s, st.sigma_d, st.tau_u, st.tau_line)
    y_minus_ar = cp.y - st.a_cell[cp.row_cell]
    ZtOZ, ZtOy = collapsed_3level_normal_eqs(
        cp, uw, st.tau_line, st.tau_b_zone, st.kappa_b, y_minus_ar, chunk_rows=chunk_rows
    )
    P_prior = _assemble_prior_precision(cp, st.lambdas)
    Q_beta = ZtOZ + P_prior
    try:
        L_beta = torch.linalg.cholesky(Q_beta)
    except RuntimeError:
        Q_beta = Q_beta + 1e-9 * torch.eye(cp.P, dtype=torch.float64, device=dev)
        L_beta = torch.linalg.cholesky(Q_beta)
    mean_b = torch.cholesky_solve(ZtOy.unsqueeze(-1), L_beta).squeeze(-1)
    z_b = torch.tensor(rng.standard_normal(cp.P), dtype=torch.float64, device=dev)
    st.beta = mean_b + torch.linalg.solve_triangular(L_beta.T, z_b.unsqueeze(-1), upper=True).squeeze(-1)

    # Compute fixed-effect residual e = y - Z beta
    Z_beta = torch.zeros(cp.N, dtype=torch.float64, device=dev)
    for st_r in range(0, cp.N, chunk_rows):
        en_r = min(st_r + chunk_rows, cp.N)
        Z_beta[st_r:en_r] = cp.Z[st_r:en_r].to(torch.float64) @ st.beta
    e_base = cp.y - Z_beta

    # ------------------------------------------------------------------
    # STEP 2: Collapsed slow-column redraw | integrating out ALL FOUR latent levels!
    # ------------------------------------------------------------------
    if len(cp.slow_idx) > 0 and spec.sample_ar:
        lc0 = compute_line_and_cell_sums(cp, uw, e_base, st.tau_line)
        bm0 = building_level_ar_marginal_and_sample(
            cp, lc0, st.tau_b_zone, st.kappa_b, st.sigma_ar, st.rho_ar,
            draw_sample=False, return_factors=True,
        )
        Zs = Z_slow_f64 if Z_slow_f64 is not None else cp.Z[:, cp.slow_idx].to(torch.float64)
        beta_s_old = st.beta[cp.slow_idx]
        e_other = e_base + Zs @ beta_s_old
        Qs, rhss = collapsed_4level_slow_normal_eqs(
            cp, uw, lc0, bm0["factors"], Zs, e_other, st.tau_line
        )
        s_idx = cp.slow_idx
        P_ss = P_prior[s_idx][:, s_idx]
        p_full_b = P_prior[s_idx] @ st.beta - P_ss @ beta_s_old
        Q_s_tot = Qs + P_ss
        L_s = torch.linalg.cholesky(Q_s_tot)
        mu_s = torch.cholesky_solve((rhss - p_full_b).unsqueeze(-1), L_s).squeeze(-1)
        z_s = torch.tensor(rng.standard_normal(len(s_idx)), dtype=torch.float64, device=dev)
        beta_s_new = mu_s + torch.linalg.solve_triangular(L_s.T, z_s.unsqueeze(-1), upper=True).squeeze(-1)
        delta_s = beta_s_new - beta_s_old
        st.beta[s_idx] = beta_s_new
        e_base = e_base - Zs @ delta_s

    # ------------------------------------------------------------------
    # STEP 3: Exact 4-Level Collapsed Directional Scale Slice Updates (ALL latents integrated out!)
    # ------------------------------------------------------------------
    if not fixed_scales:
        # 3a. Jointly collapsed (gamma_H[0], log_ss, log_sd, log_tu, log_tl, log_sar, logit_rho)
        #     along curvature-adapted directions — completely breaks the obs/unit/line vs building-AR ridge!
        u_names, lo_u, hi_u, dirs_u_def = _active_u_spec(spec)
        if st.dirs_u is None or st.dirs_u.shape != dirs_u_def.shape:
            st.dirs_u = dirs_u_def.copy()
        h_rest = st.gamma_H.clone()

        def _unpack_u(vec: np.ndarray) -> tuple[float, float, float, float, float, float, float, float]:
            k = 0
            g0 = float(vec[k]); k += 1
            if spec.sample_unit_ou:
                ss = math.exp(float(vec[k])); sd = math.exp(float(vec[k + 1])); tu = math.exp(float(vec[k + 2])); k += 3
            else:
                ss, sd, tu = st.sigma_s, st.sigma_d, st.tau_u
            if spec.sample_line:
                tl = math.exp(float(vec[k])); k += 1
            else:
                tl = st.tau_line
            if spec.sample_ar:
                s_ar = math.exp(float(vec[k]))
                lr = float(vec[k + 1])
                r_ar = 1.0 / (1.0 + math.exp(-lr))
            else:
                s_ar = st.sigma_ar
                r_ar = st.rho_ar
                lr = math.log(r_ar / max(1.0 - r_ar, 1e-12))
            return g0, ss, sd, tu, tl, s_ar, r_ar, lr

        # Cache (uw_t, lc_t) keyed by (g0, ss, sd, tu, tl) so AR-only probes skip rebuilding unit W!
        _w_cache: dict[tuple[float, float, float, float, float], tuple[Any, Any]] = {}

        def _eval_u_vec(vec: np.ndarray) -> float:
            g0, ss, sd, tu, tl, s_ar, r_ar, lr = _unpack_u(vec)
            key = (g0, ss, sd, tu, tl)
            cached = _w_cache.get(key)
            g_try = h_rest.clone()
            g_try[0] = g0
            if cached is None:
                d_try = st.lam_obs / torch.exp(2.0 * torch.clamp(cp.H @ g_try, -6.0, 4.0))
                uw_t = build_unit_W(cp, d_try, st.kappa_u, ss, sd, tu, tl)
                lc_t = compute_line_and_cell_sums(cp, uw_t, e_base, tl)
                if len(_w_cache) >= 2:
                    _w_cache.clear()
                _w_cache[key] = (uw_t, lc_t)
            else:
                uw_t, lc_t = cached
            bm_t = building_level_ar_marginal_and_sample(
                cp, lc_t, st.tau_b_zone, st.kappa_b, s_ar, r_ar, draw_sample=False
            )
            lp = float(bm_t["ll_total"]) - 0.5 * float(g_try @ (cp.gamma_prec @ g_try))
            if spec.sample_unit_ou:
                lp += _halfnormal_logp(ss, spec.prior_sigma_s)
                lp += _halfnormal_logp(sd, spec.prior_sigma_d)
                lp += -0.5 * ((math.log(tu) - spec.prior_log_tau_u[0]) / spec.prior_log_tau_u[1]) ** 2
            if spec.sample_line:
                lp += _halfnormal_logp(tl, spec.prior_tau_line)
            if spec.sample_ar:
                lp += _halfnormal_logp(s_ar, spec.prior_sigma_ar)
                lp += -0.5 * ((lr - spec.prior_logit_rho[0]) / spec.prior_logit_rho[1]) ** 2
            return lp

        x_u = [float(st.gamma_H[0])]
        if spec.sample_unit_ou:
            x_u.extend([math.log(st.sigma_s), math.log(st.sigma_d), math.log(st.tau_u)])
        if spec.sample_line:
            x_u.append(math.log(st.tau_line))
        if spec.sample_ar:
            x_u.append(math.log(st.sigma_ar))
            x_u.append(math.log(st.rho_ar / max(1.0 - st.rho_ar, 1e-12)))
        x_u_arr = np.clip(np.array(x_u, dtype=np.float64), lo_u, hi_u)

        if adapt_curvature:
            H_u = _fd_hessian(_eval_u_vec, x_u_arr, st.dirs_u, lo_u, hi_u, h=0.05)
            d_new = conditional_dirs(st.dirs_u, H_u)
            if d_new is not None:
                st.dirs_u = d_new

        cur_ulp = _eval_u_vec(x_u_arr)
        x_u_arr, _ = slice_along_directions(x_u_arr, cur_ulp, _eval_u_vec, st.dirs_u, lo_u, hi_u, rng)
        g0_new, st.sigma_s, st.sigma_d, st.tau_u, st.tau_line, st.sigma_ar, st.rho_ar, _ = _unpack_u(x_u_arr)
        st.gamma_H[0] = g0_new
        sig_obs = torch.exp(torch.clamp(cp.H @ st.gamma_H, -6.0, 4.0))
        d_obs = st.lam_obs / (sig_obs * sig_obs)
        _w_cache.clear()

    # Rebuild W and collapsed building-cell sums ONCE at updated unit/line scales!
    uw = build_unit_W(cp, d_obs, st.kappa_u, st.sigma_s, st.sigma_d, st.tau_u, st.tau_line)
    lc = compute_line_and_cell_sums(cp, uw, e_base, st.tau_line)

    if not fixed_scales:
        # 3b. Collapsed (log tau_{b,z}..., log sigma_ar, logit rho_ar) along curvature directions!
        lo_b, hi_b, dirs_b_def = _active_b_spec(cp, spec)
        if st.dirs_b is None or st.dirs_b.shape != dirs_b_def.shape:
            st.dirs_b = dirs_b_def.copy()

        def _unpack_b(vec: np.ndarray) -> tuple[torch.Tensor, float, float]:
            tb = torch.tensor(np.exp(vec[: cp.n_zones]), dtype=torch.float64, device=dev)
            if spec.sample_ar:
                s_ar = math.exp(float(vec[cp.n_zones]))
                lr = float(vec[cp.n_zones + 1])
                r_ar = 1.0 / (1.0 + math.exp(-lr))
            else:
                s_ar, r_ar = st.sigma_ar, st.rho_ar
            return tb, s_ar, r_ar

        def _eval_b_vec(vec: np.ndarray) -> float:
            tb_z, s_ar, r_ar = _unpack_b(vec)
            bm_t = building_level_ar_marginal_and_sample(cp, lc, tb_z, st.kappa_b, s_ar, r_ar, draw_sample=False)
            lp = float(bm_t["ll_bldg"])
            for z_i in range(cp.n_zones):
                lp += _halfnormal_logp(float(tb_z[z_i]), spec.prior_tau_b)
            if spec.sample_ar:
                lp += _halfnormal_logp(s_ar, spec.prior_sigma_ar)
                logit_r = float(vec[cp.n_zones + 1])
                lp += -0.5 * ((logit_r - spec.prior_logit_rho[0]) / spec.prior_logit_rho[1]) ** 2
            return lp

        x_b = [math.log(float(st.tau_b_zone[z_i])) for z_i in range(cp.n_zones)]
        if spec.sample_ar:
            x_b.append(math.log(st.sigma_ar))
            x_b.append(math.log(st.rho_ar / max(1.0 - st.rho_ar, 1e-12)))
        x_b_arr = np.clip(np.array(x_b, dtype=np.float64), lo_b, hi_b)

        if adapt_curvature:
            H_b = _fd_hessian(_eval_b_vec, x_b_arr, st.dirs_b, lo_b, hi_b, h=0.05)
            d_new_b = conditional_dirs(st.dirs_b, H_b)
            if d_new_b is not None:
                st.dirs_b = d_new_b

        cur_blp = _eval_b_vec(x_b_arr)
        x_b_arr, _ = slice_along_directions(x_b_arr, cur_blp, _eval_b_vec, st.dirs_b, lo_b, hi_b, rng)
        st.tau_b_zone, st.sigma_ar, st.rho_ar = _unpack_b(x_b_arr)

    # ------------------------------------------------------------------
    # STEP 4: EXACT JOINT BACK-SAMPLING OF ALL FOUR LATENT BLOCKS AT UPDATED SCALES!
    # ------------------------------------------------------------------
    bm = building_level_ar_marginal_and_sample(
        cp, lc, st.tau_b_zone, st.kappa_b, st.sigma_ar, st.rho_ar, draw_sample=True
    )
    st.eta_b = bm["eta"]
    st.a_cell = bm["a_cell"]
    st.alpha_line, st.alpha_singleton, st.s_u, st.u_vec = draw_lines_and_units_exact(
        cp, uw, lc, e_base, st.eta_b, st.a_cell, st.tau_line
    )

    # ------------------------------------------------------------------
    # STEP 5: EXACT CONDITIONAL UPDATES + EXACT STUDENT-T ORBIT RESCALING!
    # ------------------------------------------------------------------
    # 5a. Student-t auxiliary mixing scales + exact `drift.py` orbit rescaling (sigma -> g*sigma, kappa -> g^2*kappa)
    if spec.nu_u < 1e4 and spec.sample_unit_ou:
        shape_u = 0.5 * (spec.nu_u + 1.0)
        rate_u = 0.5 * (spec.nu_u + (st.s_u ** 2) / (st.sigma_s ** 2))
        st.kappa_u = torch.distributions.Gamma(
            torch.full_like(rate_u, shape_u), rate_u
        ).sample()
        if not fixed_scales:
            a_orb = 0.5 * (1.0 + spec.nu_u * cp.U)
            b_orb = (st.sigma_s ** 2) / (2.0 * spec.prior_sigma_s ** 2) + 0.5 * spec.nu_u * float(st.kappa_u.sum())
            g2 = float(rng.gamma(shape=a_orb, scale=1.0 / max(b_orb, 1e-12)))
            ss_cand = st.sigma_s * math.sqrt(g2)
            if math.exp(-6.5) <= ss_cand <= math.exp(-0.2):
                st.sigma_s = ss_cand
                st.kappa_u.mul_(g2)

    if spec.nu_b < 1e4:
        shape_b = 0.5 * (spec.nu_b + 1.0)
        tb_b = st.tau_b_zone[cp.bldg_zone]
        rate_b = 0.5 * (spec.nu_b + (st.eta_b ** 2) / (tb_b ** 2))
        st.kappa_b = torch.distributions.Gamma(
            torch.full_like(rate_b, shape_b), rate_b
        ).sample()
        if not fixed_scales:
            for z_i in range(cp.n_zones):
                zm = cp.bldg_zone == z_i
                Bz = int(zm.sum().item())
                if Bz == 0:
                    continue
                tb_cur_z = float(st.tau_b_zone[z_i])
                a_orb = 0.5 * (1.0 + spec.nu_b * Bz)
                b_orb = (tb_cur_z ** 2) / (2.0 * spec.prior_tau_b ** 2) + 0.5 * spec.nu_b * float(st.kappa_b[zm].sum())
                g2 = float(rng.gamma(shape=a_orb, scale=1.0 / max(b_orb, 1e-12)))
                tb_cand = tb_cur_z * math.sqrt(g2)
                if math.exp(-5.5) <= tb_cand <= math.exp(0.5):
                    st.tau_b_zone[z_i] = tb_cand
                    st.kappa_b[zm] = st.kappa_b[zm] * g2

    # 5b. Marginalized Student-t update for gamma_H (exact symmetric Laplace-MH!) + immediate redraw of lam_obs!
    alpha_row = torch.zeros(cp.N, dtype=torch.float64, device=dev)
    if cp.L > 0 and len(cp.sh_rows) > 0:
        alpha_row[cp.sh_rows] = st.alpha_line[cp.sh_line_id]
    r_obs = e_base - st.eta_b[cp.bldg_id] - st.a_cell[cp.row_cell] - alpha_row - st.u_vec
    st.gamma_H, g_acc1 = update_gamma_H_exact_mh(cp, r_obs, st.gamma_H, spec.nu_obs, rng)
    st.gamma_H, g_acc2 = update_gamma_H_exact_mh(cp, r_obs, st.gamma_H, spec.nu_obs, rng)
    g_acc = g_acc1 or g_acc2

    sig_new = torch.exp(torch.clamp(cp.H @ st.gamma_H, -6.0, 4.0))
    shape_o = 0.5 * (spec.nu_obs + 1.0)
    rate_o = 0.5 * (spec.nu_obs + (r_obs ** 2) / (sig_new ** 2))
    st.lam_obs = torch.distributions.Gamma(
        torch.full_like(rate_o, shape_o), rate_o
    ).sample()

    # 5c. Exact full-rank conjugate Gamma updates for learned hierarchical shrinkage precisions (NO clipping!)
    for gi, pg in enumerate(cp.prior_groups):
        if not pg["learn_lambda"]:
            continue
        b_g = st.beta[pg["start"] : pg["end"]]
        quad_g = float(b_g @ (pg["P_template"] @ b_g))
        a_post = pg["prior_a"] + 0.5 * pg["rank"]
        b_post = pg["prior_b"] + 0.5 * quad_g
        st.lambdas[gi] = float(rng.gamma(shape=a_post, scale=1.0 / max(b_post, 1e-12)))

    return {"gamma_acc": int(g_acc), "ll_total": float(bm["ll_total"])}


# ---------------------------------------------------------------------------
# Exact Out-Of-Sample Conditional Predictive Moments per Posterior Draw
# ---------------------------------------------------------------------------

def exact_oos_conditional_moments_for_draw(
    cp: CompiledPanel,
    st: ChainState,
    spec: ModelSpec,
    Z_test: np.ndarray,
    H_test: np.ndarray,
    t_test: np.ndarray,
    bldg_test: np.ndarray,   # -1 if unseen building, else in [0..B-1]
    zone_test: np.ndarray,   # in [0..n_zones-1]
    line_test: np.ndarray,   # -1 if unseen line, else in [0..L-1]
    unit_test: np.ndarray,   # -1 if unseen unit, else in [0..U-1]
    step_test: np.ndarray,   # month_idx of test ad
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact conditional predictive `(loc, cond_var, sigma_obs)` for one posterior draw `st`.

    Handles ALL 4 regimes seamlessly with exact AR(1) interpolation/extrapolation, exact OU
    conditioning on training unit rows, and fresh prior Student-t mixing draws for unseen
    buildings/units so heavy tails are preserved without Gaussian approximation!
    """
    M = len(t_test)
    beta_np = st.beta.detach().cpu().numpy()
    gamma_np = st.gamma_H.detach().cpu().numpy()
    eta_np = st.eta_b.detach().cpu().numpy()
    a_cell_np = st.a_cell.detach().cpu().numpy()
    alpha_np = st.alpha_line.detach().cpu().numpy()
    tb_np = st.tau_b_zone.detach().cpu().numpy()
    ku_np = st.kappa_u.detach().cpu().numpy()
    d_obs_np = (st.lam_obs / torch.exp(2.0 * torch.clamp(cp.H @ st.gamma_H, -6.0, 4.0))).detach().cpu().numpy()

    # Fixed effect & observation scale
    loc = Z_test.astype(np.float64) @ beta_np
    cond_var = np.zeros(M, dtype=np.float64)
    sigma_obs = np.exp(np.clip(H_test.astype(np.float64) @ gamma_np, -6.0, 4.0))

    ss2 = st.sigma_s ** 2
    sd2 = st.sigma_d ** 2
    tau_u = st.tau_u
    l2 = st.tau_line ** 2
    sar2 = st.sigma_ar ** 2
    rho = st.rho_ar

    # 1. Building static level + exact monthly AR(1) conditional distribution
    seen_b = bldg_test >= 0
    if np.any(~seen_b):
        # Fresh Student-t_nub mixing weight per unseen building (grouped by building ID? Each unseen row gets draw)
        n_unseen_b = int(np.sum(~seen_b))
        kap_new_b = rng.gamma(0.5 * spec.nu_b, 2.0 / spec.nu_b, size=n_unseen_b) if spec.nu_b < 1e4 else np.ones(n_unseen_b)
        tb_u = tb_np[zone_test[~seen_b]]
        cond_var[~seen_b] += (tb_u ** 2) / kap_new_b + sar2

    if np.any(seen_b):
        idx_sb = np.flatnonzero(seen_b)
        b_sb = bldg_test[idx_sb]
        s_sb = step_test[idx_sb]
        loc[idx_sb] += eta_np[b_sb]

        if sar2 > 1e-18:
            ptr = cp.bldg_steps_ptr
            vals = cp.bldg_steps_val
            cells = cp.bldg_steps_cell
            ar_mu = np.zeros(len(idx_sb), dtype=np.float64)
            ar_var = np.zeros(len(idx_sb), dtype=np.float64)
            for k_i, (bi, m_star) in enumerate(zip(b_sb, s_sb)):
                p0, p1 = int(ptr[bi]), int(ptr[bi + 1])
                steps_b = vals[p0:p1]
                pos = int(np.searchsorted(steps_b, m_star))
                if pos < len(steps_b) and steps_b[pos] == m_star:
                    ar_mu[k_i] = a_cell_np[cells[p0 + pos]]
                    ar_var[k_i] = 0.0
                elif pos == 0:
                    d_gap = int(steps_b[0] - m_star)
                    r = rho ** d_gap
                    ar_mu[k_i] = r * a_cell_np[cells[p0]]
                    ar_var[k_i] = sar2 * (1.0 - r * r)
                elif pos == len(steps_b):
                    d_gap = int(m_star - steps_b[-1])
                    r = rho ** d_gap
                    ar_mu[k_i] = r * a_cell_np[cells[p1 - 1]]
                    ar_var[k_i] = sar2 * (1.0 - r * r)
                else:
                    d1 = int(m_star - steps_b[pos - 1])
                    d2 = int(steps_b[pos] - m_star)
                    r1 = rho ** d1
                    r2 = rho ** d2
                    r = r1 * r2
                    denom = max(1.0 - r * r, 1e-14)
                    aL = a_cell_np[cells[p0 + pos - 1]]
                    aR = a_cell_np[cells[p0 + pos]]
                    ar_mu[k_i] = (r1 * (1.0 - r2 * r2) * aL + r2 * (1.0 - r1 * r1) * aR) / denom
                    ar_var[k_i] = sar2 * (1.0 - r1 * r1) * (1.0 - r2 * r2) / denom
            loc[idx_sb] += ar_mu
            cond_var[idx_sb] += ar_var

    # 2. Architectural line contribution (supports BOTH shared lines >= 0 AND exact 1-unit folded lines!)
    # Input `line_test` may carry RAW input line IDs (`orig_line_to_shared` / `orig_line_to_singleton_unit`)
    # OR already-mapped `-1` for unseen lines.
    alpha_sing_np = st.alpha_singleton.detach().cpu().numpy()
    unit_is_sing_np = cp.unit_is_singleton_line.detach().cpu().numpy()

    mapped_sh_line = np.full(M, -1, dtype=np.int64)
    mapped_sing_u = np.full(M, -1, dtype=np.int64)
    for k_i in range(M):
        raw_l = int(line_test[k_i])
        if raw_l >= 0:
            if raw_l in cp.orig_line_to_shared:
                mapped_sh_line[k_i] = cp.orig_line_to_shared[raw_l]
            elif raw_l in cp.orig_line_to_singleton_unit:
                mapped_sing_u[k_i] = cp.orig_line_to_singleton_unit[raw_l]

    seen_u = unit_test >= 0
    seen_sh_l = mapped_sh_line >= 0
    # Unseen unit whose line matches a 1-unit training line -> gets exact posterior draw `alpha_singleton[u_sole]`!
    new_u_in_sing_l = (~seen_u) & (~seen_sh_l) & (mapped_sing_u >= 0)
    # Seen singleton-line unit -> its line effect is folded directly into `ss2_i = ss2/ku + l2` below!
    seen_sing_u = seen_u & (~seen_sh_l)

    if np.any(seen_sh_l):
        loc[seen_sh_l] += alpha_np[mapped_sh_line[seen_sh_l]]
    if np.any(new_u_in_sing_l):
        loc[new_u_in_sing_l] += alpha_sing_np[mapped_sing_u[new_u_in_sing_l]]
    unseen_l = (~seen_sh_l) & (~new_u_in_sing_l) & (~seen_sing_u)
    if np.any(unseen_l) and l2 > 0.0:
        cond_var[unseen_l] += l2

    # 3. Unit lasting level + continuous-time OU drift conditioning
    if np.any(~seen_u):
        n_unseen_u = int(np.sum(~seen_u))
        kap_new_u = rng.gamma(0.5 * spec.nu_u, 2.0 / spec.nu_u, size=n_unseen_u) if spec.nu_u < 1e4 else np.ones(n_unseen_u)
        cond_var[~seen_u] += ss2 / kap_new_u + sd2

    if np.any(seen_u):
        with torch.no_grad():
            Z_beta_tr = cp.Z.to(torch.float64) @ st.beta if cp.N <= 500_000 else _matvec_chunked(cp.Z, st.beta)
            alpha_row_tr = torch.zeros(cp.N, dtype=torch.float64, device=cp.device)
            if cp.L > 0 and len(cp.sh_rows) > 0:
                alpha_row_tr[cp.sh_rows] = st.alpha_line[cp.sh_line_id]
            e_cond_tr = (cp.y - Z_beta_tr - st.eta_b[cp.bldg_id] - st.a_cell[cp.row_cell] - alpha_row_tr).cpu().numpy()
        t_tr_np = cp.t_yr.cpu().numpy()
        u_ptr = cp.unit_rows_ptr
        u_ridx = cp.unit_rows_idx

        idx_su = np.flatnonzero(seen_u)
        for k_i in idx_su:
            ui = int(unit_test[k_i])
            r0, r1 = int(u_ptr[ui]), int(u_ptr[ui + 1])
            rows_u = u_ridx[r0:r1]
            t_u = t_tr_np[rows_u]
            e_u = e_cond_tr[rows_u]
            d_u = d_obs_np[rows_u]
            # Exact variance: singleton-line unit folds l2 into its constant lasting kernel!
            ss2_i = (ss2 / ku_np[ui]) + (l2 if unit_is_sing_np[ui] else 0.0)
            k0 = ss2_i + sd2
            k_star = ss2_i + sd2 * np.exp(-np.abs(t_test[k_i] - t_u) / tau_u)
            if len(rows_u) == 1:
                w_u = d_u[0] / (1.0 + d_u[0] * k0)
                loc[k_i] += k_star[0] * w_u * e_u[0]
                cond_var[k_i] += max(k0 - (k_star[0] ** 2) * w_u, 0.0)
            else:
                K_uu = ss2_i + sd2 * np.exp(-np.abs(t_u[:, None] - t_u[None, :]) / tau_u)
                C_uu = K_uu + np.diag(1.0 / d_u)
                L_uu = np.linalg.cholesky(C_uu)
                v_e = np.linalg.solve(L_uu, e_u)
                v_k = np.linalg.solve(L_uu, k_star)
                loc[k_i] += float(np.dot(v_k, v_e))
                cond_var[k_i] += max(k0 - float(np.dot(v_k, v_k)), 0.0)

    return loc, cond_var, sigma_obs


def _matvec_chunked(Z: torch.Tensor, v: torch.Tensor, chunk: int = 262144) -> torch.Tensor:
    out = torch.zeros(Z.shape[0], dtype=torch.float64, device=Z.device)
    for st in range(0, Z.shape[0], chunk):
        en = min(st + chunk, Z.shape[0])
        out[st:en] = Z[st:en].to(torch.float64) @ v
    return out
