"""Unit & mathematical verification tests for the Spatiotemporal Location Premium module (ST0..ST4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from models.spatiotemporal_gp.spatiotemporal import (
    PURE_GP_VARIANTS,
    VALID_ST_VARIANTS,
    _eval_unified_barrier_spatial,
    classify_landmass,
    fit_barrier_spatiotemporal_kriging,
    fit_spatiotemporal_artifact,
    helmert_zero_sum_basis,
    make_rw1_temporal_spec,
    make_stationary_temporal_gp_spec,
    predict_barrier_static_kriging,
    predict_micro_st_kriging,
    rotate_mn_grid,
    simulate_rw1_st_diffusion_2026,
    transform_spatiotemporal_design,
)


def test_rw1_zero_sum_and_whitening_exactness() -> None:
    """Verify exact zero-sum orthogonality and exact equivalence between whitened I prior and Kronecker RW1 precision."""
    knots = np.array(
        [2014.0, 2016.0, 2018.0, 2019.5, 2020.0, 2020.5, 2021.0, 2022.0, 2024.0, 2026.0]
    )
    spec = make_rw1_temporal_spec(
        knots, break_window=(2020.0, 2021.5), break_weight=0.20
    )

    # 1. Orthonormal zero-sum Helmert basis
    Q = helmert_zero_sum_basis(len(knots))
    assert np.max(np.abs(Q.T @ Q - np.eye(len(knots) - 1))) < 1e-13
    assert np.max(np.abs(Q.sum(axis=0))) < 1e-13

    # 2. Exact algebraic quadratic form identity: w = M_reconstruct @ u => sum(w) == 0 and w^T P_RW1 w == ||u||^2
    rng = np.random.default_rng(7)
    u = rng.normal(size=(25, spec.dim))
    w = spec.reconstruct_knots(u)
    assert np.max(np.abs(w.sum(axis=1))) < 1e-12
    for i in range(len(u)):
        quad_rw1 = float(w[i] @ (spec.P_rw1_full @ w[i]))
        quad_u = float(u[i] @ u[i])
        assert abs(quad_rw1 - quad_u) < 1e-11, (
            f"Quadratic form mismatch: {quad_rw1} vs {quad_u}"
        )

    # 3. Exact RW1 martingale carry-forward past knots[-1]
    b_end = spec.eval_whitened_basis(np.array([2026.0]))
    b_fut = spec.eval_whitened_basis(np.array([2026.5, 2026.95]))
    assert np.max(np.abs(b_fut - b_end)) < 1e-6


def test_landmass_barrier_and_rotation() -> None:
    """Verify Manhattan, Brooklyn/Queens, and Roosevelt Island are cleanly separated and rotation is orthogonal."""
    boro = np.array(["MN", "MN", "BK", "QN", "MN"])
    hood = np.array(
        [
            "Upper East Side",
            "Roosevelt Island",
            "Williamsburg",
            "Astoria",
            "West Village",
        ]
    )
    lm = classify_landmass(boro, hood)
    assert list(lm) == [0, 2, 1, 1, 0]

    xy = np.array([[1.5, -2.3], [-0.4, 3.1], [4.2, 0.8]])
    rot = rotate_mn_grid(xy, 1.0, 1.0)
    assert np.allclose(np.sum(rot**2, axis=1), np.sum(xy**2, axis=1), atol=1e-12)


def _make_synthetic_panel(
    n_bldgs: int = 160, n_rows: int = 2400, seed: int = 99
) -> pd.DataFrame:
    """Create a realistic miniature NYC panel with MN, BK, QN, and Roosevelt Island for smoke/math tests."""
    rng = np.random.default_rng(seed)
    b_boros = np.array(["MN"] * 70 + ["BK"] * 50 + ["QN"] * 35 + ["MN"] * 5)
    b_hoods = []
    for i, b in enumerate(b_boros):
        if i >= 155:
            b_hoods.append("Roosevelt Island")
        elif b == "MN":
            b_hoods.append(f"MN_Hood_{i % 6}")
        elif b == "BK":
            b_hoods.append(f"BK_Hood_{i % 5}")
        else:
            b_hoods.append(f"QN_Hood_{i % 4}")
    b_hoods = np.array(b_hoods)
    hood_uniq = sorted(set(b_hoods))
    hood_to_id = {h: i for i, h in enumerate(hood_uniq)}

    b_x = np.where(
        b_boros == "MN", rng.normal(0.0, 1.5, n_bldgs), rng.normal(5.0, 3.0, n_bldgs)
    )
    b_y = np.where(
        b_boros == "MN", rng.normal(2.0, 3.0, n_bldgs), rng.normal(-2.0, 3.5, n_bldgs)
    )
    b_x[155:] = 2.0
    b_y[155:] = 1.5

    b_idx = rng.integers(0, n_bldgs, size=n_rows)
    u_local = rng.integers(0, 6, size=n_rows)
    u_idx = b_idx * 10 + u_local
    l_idx = b_idx * 4 + (u_local % 3)

    days = rng.integers(0, 12 * 365 + 340, size=n_rows)  # 2014..2026
    on_day = pd.Timestamp("2014-01-01") + pd.to_timedelta(days, unit="D")
    period = on_day.to_period("M").to_timestamp()
    year = on_day.year.to_numpy()
    month_idx = (year - 2014) * 12 + (on_day.month.to_numpy() - 1)
    doy = on_day.dayofyear.to_numpy()

    boro = b_boros[b_idx]
    hood = b_hoods[b_idx]
    h_idx = np.array([hood_to_id[h] for h in hood], dtype=np.int32)
    x_km = b_x[b_idx]
    y_km = b_y[b_idx]

    beds = rng.choice([0, 1, 2, 3, 4], size=n_rows, p=[0.18, 0.37, 0.30, 0.12, 0.03])
    fb = np.where(beds >= 2, rng.choice([1, 2], size=n_rows, p=[0.6, 0.4]), 1)
    hb = rng.binomial(1, 0.08, size=n_rows)
    has_sq = rng.binomial(1, 0.45, size=n_rows)
    log_sq = np.where(
        has_sq == 1, 6.4 + 0.25 * beds + rng.normal(0, 0.15, n_rows), np.nan
    )
    elev = (b_idx % 2 == 0).astype(np.float32)

    df = pd.DataFrame(
        {
            "bldg_idx": b_idx.astype(np.int64),
            "line_idx": l_idx.astype(np.int64),
            "unit_idx": u_idx.astype(np.int64),
            "hood_idx": h_idx.astype(np.int64),
            "boro": boro,
            "neighbourhood": hood,
            "x_km": x_km.astype(np.float32),
            "y_km": y_km.astype(np.float32),
            "on_day": on_day,
            "period": period,
            "year": year.astype(np.int32),
            "month_idx": month_idx.astype(np.int32),
            "day_since_2014": days.astype(np.float32),
            "doy": doy.astype(np.int32),
            "bedrooms": beds.astype(np.int32),
            "full_baths": fb.astype(np.int32),
            "half_baths": hb.astype(np.int32),
            "has_sqft": has_sq.astype(np.int8),
            "log_sqft": log_sq.astype(np.float32),
            "floor_num": rng.integers(1, 12, size=n_rows).astype(np.float32),
            "total_floors": np.where(elev > 0.5, 14.0, 5.0).astype(np.float32),
            "pluto_units_res": np.where(elev > 0.5, 60.0, 10.0).astype(np.float32),
            "year_built": rng.choice(
                [1920.0, 1965.0, 2008.0, 2019.0], size=n_rows
            ).astype(np.float32),
            "last_alter_year": np.where(
                rng.random(n_rows) < 0.2, 2015.0, np.nan
            ).astype(np.float32),
            "pluto_bldg_class_prefix": np.where(elev > 0.5, "D", "C"),
            "avg_floor_height_ft": rng.normal(11.0, 1.0, n_rows).astype(np.float32),
            "res_area_per_unit": rng.normal(850.0, 150.0, n_rows)
            .clip(300, 3000)
            .astype(np.float32),
            "source_type": rng.choice(
                ["PARTNER", "FEED", "OWNER"], size=n_rows, p=[0.65, 0.25, 0.10]
            ),
            "pre_fare_nofee_combined_share": rng.uniform(0.1, 0.9, n_rows).astype(
                np.float32
            ),
            "pre_fare_feed_share": rng.uniform(0.0, 0.6, n_rows).astype(np.float32),
            "pre_fare_n": rng.integers(0, 20, size=n_rows).astype(np.int32),
            "bldg_elevator": elev,
            "bldg_doorman_full": (elev * (b_idx % 4 == 0)).astype(np.float32),
            "bldg_gym": (elev * (b_idx % 3 == 0)).astype(np.float32),
            "statutory_rs_eligible": rng.binomial(1, 0.4, n_rows).astype(np.float32),
            "bldg_rs_text_share": rng.uniform(0, 0.3, n_rows).astype(np.float32),
            "bldg_income_restricted_share": rng.uniform(0, 0.05, n_rows).astype(
                np.float32
            ),
            "in_unit_laundry": rng.binomial(1, 0.25, n_rows).astype(np.float32),
            "dishwasher": rng.binomial(1, 0.5, n_rows).astype(np.float32),
            "central_ac": rng.binomial(1, 0.3, n_rows).astype(np.float32),
            "balcony": rng.binomial(1, 0.15, n_rows).astype(np.float32),
            "terrace": rng.binomial(1, 0.08, n_rows).astype(np.float32),
            "penthouse": rng.binomial(1, 0.02, n_rows).astype(np.float32),
            "desc_furnished": rng.binomial(1, 0.05, n_rows).astype(np.float32),
            "desc_short_term": rng.binomial(1, 0.03, n_rows).astype(np.float32),
            "has_shared_arch_line": np.ones(n_rows, dtype=np.int8),
            "log_latest_net": (
                8.0 + 0.2 * beds + 0.15 * (boro == "MN") + rng.normal(0, 0.1, n_rows)
            ).astype(np.float64),
        }
    )
    return df


def test_all_five_st_variants_build_barrier_and_diffusion() -> None:
    """End-to-end verification of ST0..ST4 on train + OOT-2026 test, barrier isolation, diffusion & kriging."""
    df = _make_synthetic_panel()
    tr_mask = (df["year"] <= 2025).to_numpy()
    te_mask = ~tr_mask
    assert tr_mask.sum() > 500 and te_mask.sum() > 30

    df_tr = df.loc[tr_mask].reset_index(drop=True)
    df_te = df.loc[te_mask].reset_index(drop=True)

    for variant in VALID_ST_VARIANTS:
        art = fit_spatiotemporal_artifact(df, tr_mask, variant=variant, seed=123)
        assert art.max_time_knot == 2026.0, (
            f"{variant} should cap max_time_knot at 2026.0 for OOT-2026"
        )
        Z_tr, H_tr = transform_spatiotemporal_design(df_tr, art, is_training=True)
        Z_te, H_te = transform_spatiotemporal_design(df_te, art, is_training=False)

        assert Z_tr.shape[1] == Z_te.shape[1] == len(art.col_names)
        assert H_tr.shape[1] == H_te.shape[1] == len(art.h_col_names)
        assert np.isfinite(Z_tr).all() and np.isfinite(Z_te).all()
        assert np.isfinite(H_tr).all() and np.isfinite(H_te).all()

        # Verify strict East River barrier isolation on ST1..ST4!
        if variant != "ST0_legacy_3era":
            lm_tr = classify_landmass(
                df_tr["boro"].to_numpy(), df_tr["neighbourhood"].to_numpy()
            )
            for gi, nm in enumerate(art.col_names):
                if (
                    nm.startswith("sp_mn_")
                    or nm.startswith("st_sep_mn")
                    or nm.startswith("st_fast_mn")
                    or nm.startswith("st_slow_mn")
                    or nm.startswith("st_seas_mn")
                ):
                    assert np.all(Z_tr[lm_tr != 0, gi] == 0.0), (
                        f"MN column {nm} leaked outside Manhattan!"
                    )
                elif (
                    nm.startswith("sp_bkqn_")
                    or nm.startswith("st_sep_bkqn")
                    or nm.startswith("st_fast_bkqn")
                    or nm.startswith("st_slow_bkqn")
                    or nm.startswith("st_seas_bkqn")
                ):
                    assert np.all(Z_tr[lm_tr != 1, gi] == 0.0), (
                        f"BK/QN column {nm} leaked outside BK/QN!"
                    )

        # Verify OOT-2026 RW1 forward diffusion variance grows cleanly with dt
        n_pg = len(art.prior_groups)
        fake_hyp = np.full((60, 8 + n_pg), 100.0, dtype=np.float64)
        diff_draws = simulate_rw1_st_diffusion_2026(
            df_te, art, fake_hyp, np.arange(60), seed=42
        )
        assert diff_draws.shape == (len(df_te), 60)
        assert np.isfinite(diff_draws).all()
        if variant in ("ST0_legacy_3era", "ST1_barrier_aniso_static"):
            assert np.all(diff_draws == 0.0)
        else:
            assert float(np.std(diff_draws)) > 1e-4

    # Verify barrier-aware anisotropic static + micro-ST kriging on synthetic data
    b_uniq = df_tr["bldg_idx"].unique()
    rng = np.random.default_rng(55)
    ab_m = rng.normal(0, 0.08, len(b_uniq))
    ab_s = np.full(len(b_uniq), 0.02)
    dyn_res = rng.normal(0, 0.05, len(df_tr))
    krig = fit_barrier_spatiotemporal_kriging(
        df_tr,
        b_uniq,
        ab_m,
        ab_s,
        mode="barrier_aniso_spatiotemporal",
        dyn_resid_tr=dyn_res,
        seed=11,
    )
    q_xy = df_te[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    q_lm = classify_landmass(
        df_te["boro"].to_numpy(), df_te["neighbourhood"].to_numpy()
    )
    q_yr = 2014.0 + df_te["day_since_2014"].to_numpy(dtype=np.float64) / 365.25
    pm, vr = predict_barrier_static_kriging(krig, q_xy, q_lm)
    mst = predict_micro_st_kriging(
        krig.micro_st,
        df_te["bldg_idx"].to_numpy(),
        q_xy,
        q_lm,
        q_yr,
        causal_time_cutoff=2026.0,
    )
    assert np.isfinite(pm).all() and np.isfinite(vr).all() and np.isfinite(mst).all()
    assert np.all((vr >= 0.14) & (vr <= 1.01))


def test_stationary_temporal_gp_and_pure_gp_orthogonality() -> None:
    """Verify exact Schur-complement conditional variance, zero-mean centering, and zero discrete dummies in GP1..GP3."""
    rng = np.random.default_rng(1234)
    knots = np.array(
        [2014.0, 2016.0, 2018.0, 2019.5, 2020.0, 2020.5, 2021.0, 2022.0, 2024.0, 2026.0]
    )
    tr_years = rng.uniform(2014.0, 2025.99, size=4000)

    for kernel, tau in (("matern12", 0.85), ("matern32", 0.70)):
        spec = make_stationary_temporal_gp_spec(
            knots, tr_years, kernel=kernel, lengthscale=tau, covid_stretch=2.0
        )
        # 1. Exact zero training-time mean in float64
        B_tr = spec.eval_raw_whitened(tr_years) @ spec.q_time
        assert np.max(np.abs(B_tr.mean(axis=0))) < 1e-12
        # 2. Exact Schur-complement conditional SD at boundary knot & future dates
        t_fut = np.array([2026.0, 2026.25, 2026.5, 2026.75, 2027.0])
        sd_fut = spec.cond_innovation_sd(t_fut)
        assert sd_fut[0] < 1e-3, (
            f"Expected ~0 conditional SD at boundary knot, got {sd_fut[0]}"
        )
        assert np.all(np.diff(sd_fut) > 0), (
            f"Conditional SD must grow monotonically past t_end: {sd_fut}"
        )
        assert np.all(sd_fut <= 1.0 + 1e-7)
        if kernel == "matern12":
            exact_ou = np.sqrt(1.0 - np.exp(-2.0 * (t_fut - 2026.0) / tau))
            assert np.max(np.abs(sd_fut - exact_ou)) < 1e-3

    # End-to-end check on GP1, GP2, GP3: zero discrete hood/boro splines + exact citywide zero spatial mean!
    df = _make_synthetic_panel(n_bldgs=160, n_rows=2600, seed=77)
    tr_mask = (df["year"] <= 2025).to_numpy()
    df_tr = df.loc[tr_mask].reset_index(drop=True)
    tr_xy = np.column_stack(
        [
            df_tr["x_km"].to_numpy(dtype=np.float32),
            df_tr["y_km"].to_numpy(dtype=np.float32),
        ]
    )
    tr_lm = classify_landmass(
        df_tr["boro"].to_numpy(), df_tr["neighbourhood"].to_numpy()
    )

    dims = []
    forbidden = {
        "loc_neighborhood_re",
        "loc_boro_main",
        "loc_boro_time",
        "loc_seasonality_boro",
        "st_hood_time_rw1",
    }
    for v in PURE_GP_VARIANTS:
        art = fit_spatiotemporal_artifact(df, tr_mask, variant=v, seed=42)
        Z_tr, _ = transform_spatiotemporal_design(df_tr, art, is_training=True)
        dims.append(Z_tr.shape[1])
        present_groups = set(art.col_groups.values())
        assert forbidden.isdisjoint(present_groups), (
            f"{v} leaked forbidden non-GP groups: {forbidden & present_groups}"
        )
        for gp_k in ("gp_fast", "gp_slow", "gp_seas"):
            phi_s = _eval_unified_barrier_spatial(tr_xy, tr_lm, art.st_gp_specs[gp_k])
            assert np.max(np.abs(phi_s.mean(axis=0, dtype=np.float64))) < 1e-5, (
                f"{v} {gp_k} not citywide zero-mean!"
            )
    assert len(set(dims)) == 1, (
        f"GP1, GP2, GP3 must have identical parameter count P, got {dims}"
    )
