"""Reusable Pearlian Level-2 do(X) & Level-3 Unit Counterfactual Query API + CLI.

Supports Iteration-2 (`M2_full_scm_net`), Iteration-3 Frontier (`M3_frontier_3level`),
and Iteration-4 SVC+Anisotropic (`M4a_svc_aniso_3level`) posterior draw archives, including
CATE-context interventions (Borough x Elevator x Size x Post-WFH), M4a local neighborhood
Spatially-Varying Coefficient (SVC) lookups, and downstream search-matching overpricing impacts.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from scm_nyc.config import MODEL_OUT_DIR

# Automatic CATE interaction wiring for Iteration-3 Frontier model
CATE_WIRING: dict[str, list[tuple[str, str]]] = {
    "tv_in_unit_laundry__within_bldg": [
        ("cate_wd__x_bk", "bk"), ("cate_wd__x_qn", "qn"),
        ("cate_wd__x_elev", "elev"), ("cate_wd__x_bed2p", "bed2p"), ("cate_wd__x_postwfh", "postwfh"),
    ],
    "tv_dishwasher__within_bldg": [("cate_dw__x_bk", "bk"), ("cate_dw__x_qn", "qn"), ("cate_dw__x_postwfh", "postwfh")],
    "unit_balcony": [("cate_balcony__x_bk", "bk"), ("cate_balcony__x_qn", "qn"), ("cate_balcony__x_postwfh", "postwfh")],
    "unit_terrace": [("cate_terrace__x_bk", "bk"), ("cate_terrace__x_qn", "qn"), ("cate_terrace__x_postwfh", "postwfh")],
    "unit_full_bath_2": [("cate_bath2__x_bk", "bk"), ("cate_bath2__x_qn", "qn"), ("cate_bath2__x_elev", "elev"), ("cate_bath2__x_postwfh", "postwfh")],
    "unit_log_sqft_resid_wb": [("cate_sqft__x_bk", "bk"), ("cate_sqft__x_qn", "qn"), ("cate_sqft__x_elev", "elev"), ("cate_sqft__x_bed2p", "bed2p"), ("cate_sqft__x_postwfh", "postwfh")],
    "bldg_doorman_full": [("cate_doorman__x_bk", "bk"), ("cate_doorman__x_qn", "qn"), ("cate_doorman__x_postwfh", "postwfh")],
    "bldg_elevator": [("cate_elevator__x_bk", "bk"), ("cate_elevator__x_qn", "qn")],
    "bldg_gym": [("cate_gym__x_bk", "bk"), ("cate_gym__x_qn", "qn"), ("cate_gym__x_postwfh", "postwfh")],
    "urban_major_park_front_50m": [("cate_park50m__x_bk", "bk"), ("cate_park50m__x_qn", "qn"), ("cate_park50m__x_postwfh", "postwfh")],
    "urban_gtfs_mid_20_40m": [("cate_gtfs_mid__x_bk", "bk"), ("cate_gtfs_mid__x_qn", "qn"), ("cate_gtfs_mid__x_postwfh", "postwfh")],
    "fare_act_x_fee_exposure": [("cate_fare__x_bk", "bk"), ("cate_fare__x_qn", "qn"), ("cate_fare__x_elev", "elev"), ("cate_fare__x_bed2p", "bed2p")],
    "floor_wu_5": [("cate_fl_wu5__x_bed2p", "bed2p"), ("cate_fl_wu5__x_bk", "bk")],
    "floor_el_16_25": [("cate_fl_el16_25__x_bk", "bk")],
    "floor_el_26_35": [("cate_fl_el26_35__x_bk", "bk"), ("cate_fl_el26_35__x_postwfh", "postwfh")],
    "unit_exp_south": [("cate_south__x_elev", "elev"), ("cate_south__x_postwfh", "postwfh")],
}

SHORT_ALIASES: dict[str, str] = {
    "in_unit_laundry_within": "tv_in_unit_laundry__within_unit",
    "in_unit_laundry_wb": "tv_in_unit_laundry__within_bldg",
    "dishwasher_within": "tv_dishwasher__within_unit",
    "gut_renovated_within": "tv_gut_renovated__within_unit",
    "furnished_within": "tv_desc_furnished__within_unit",
    "doorman": "bldg_doorman_full",
    "elevator": "bldg_elevator",
    "gym": "bldg_gym",
    "balcony": "unit_balcony",
    "terrace": "unit_terrace",
    "south_exposure": "unit_exp_south",
    "front_unit": "unit_is_front",
    "park_frontage": "urban_major_park_front_50m",
    "historic_district": "urban_historic_district",
    "fare_act": "fare_act_x_fee_exposure",
}


class NYCRentSCM:
    """Interactive Pearlian Structural Causal Model query engine for NYC apartment rents."""

    def __init__(self, draws_npz: Path, summary_json: Path) -> None:
        z = np.load(draws_npz, allow_pickle=True)
        key = "col_names" if "col_names" in z.files else "names"
        self.names: list[str] = [str(x) for x in z[key].tolist()]
        self.draws: np.ndarray = z["draws"].astype(np.float64)
        self.idx: dict[str, int] = {nm: i for i, nm in enumerate(self.names)}
        with open(summary_json) as f:
            self.summary: dict[str, Any] = json.load(f)

    @classmethod
    def load_default(cls, version: str = "auto") -> "NYCRentSCM":
        v4_npz = MODEL_OUT_DIR / "causal_draws_M4_svc_aniso_3level.npz"
        v4_json = MODEL_OUT_DIR / "scm_M4_svc_aniso_3level.json"
        v3_npz = MODEL_OUT_DIR / "causal_draws_M3_frontier_3level.npz"
        v3_json = MODEL_OUT_DIR / "scm_M3_frontier_3level.json"
        if version == "v4" and v4_npz.exists() and v4_json.exists():
            return cls(v4_npz, v4_json)
        # Default "auto" uses M3 for coordinate-free CATE queries because M4a splits
        # 11 slopes across an uncentered 2D SVC GP basis (queried via lookup_local_svc).
        if version in ("auto", "v3") and v3_npz.exists() and v3_json.exists():
            return cls(v3_npz, v3_json)
        return cls(MODEL_OUT_DIR / "causal_draws_M2_full_scm_net.npz", MODEL_OUT_DIR / "scm_M2_full_scm_net.json")

    @staticmethod
    def lookup_local_svc(neighborhood: str) -> dict[str, Any] | None:
        """Look up M5a (or M4a) local 2D Spatially-Varying Coefficient slopes + posterior SDs for an NYC neighborhood."""
        v5_json = MODEL_OUT_DIR / "scm_M5_pluto_svc16_3level.json"
        v4_json = MODEL_OUT_DIR / "scm_M4_svc_aniso_3level.json"
        src = v5_json if v5_json.exists() else v4_json
        if not src.exists():
            return None
        with open(src) as f:
            mj = json.load(f)
        cells = mj.get("svc_spatial_maps", {}).get("cells", [])
        q = neighborhood.strip().lower()
        matches = [c for c in cells if q in str(c.get("hood", "")).lower()]
        if not matches:
            return None
        w = np.array([max(1, c["n_bldgs"]) for c in matches], dtype=np.float64)
        w /= w.sum()
        res: dict[str, Any] = {
            "source_model": mj.get("model", src.stem),
            "neighborhood_query": neighborhood,
            "matched_hoods": sorted({f"{c['hood']} ({c['boro']})" for c in matches}),
            "n_cells": len(matches),
            "n_bldgs": int(sum(c["n_bldgs"] for c in matches)),
            "svc_doorman_pct": round(float(np.sum(w * [c["svc_doorman_pct"] for c in matches])), 2),
            "svc_bed2_vs_1br_pct": round(float(np.sum(w * [c["svc_bed2_pct"] for c in matches])), 2),
            "svc_log_sqft_elasticity": round(float(np.sum(w * [c["svc_sqft_elast"] for c in matches])), 3),
            "svc_newdev_vs_prewar_pct": round(float(np.sum(w * [c["svc_newdev_vs_prewar_pct"] for c in matches])), 2),
        }
        if "svc_laundry_wb_pct" in matches[0]:
            res["svc_in_unit_wd_wb_pct"] = round(float(np.sum(w * [c["svc_laundry_wb_pct"] for c in matches])), 2)
            res["svc_in_unit_wd_sd_pp"] = round(float(np.sum(w * [c["svc_laundry_wb_sd"] for c in matches])), 2)
            res["svc_high_floor10p_pct"] = round(float(np.sum(w * [c["svc_high_floor_pct"] for c in matches])), 2)
            res["svc_high_floor10p_sd_pp"] = round(float(np.sum(w * [c["svc_high_floor_sd"] for c in matches])), 2)
        return res

    def _resolve_weights(
        self,
        delta_treatments: dict[str, float],
        *,
        boro: str = "MN",
        elevator: bool = False,
        bedrooms: int = 1,
        post_wfh: bool = True,
        apply_cates: bool = True,
    ) -> dict[str, float]:
        ctx = {
            "bk": 1.0 if boro.upper() == "BK" else 0.0,
            "qn": 1.0 if boro.upper() == "QN" else 0.0,
            "elev": 1.0 if elevator else 0.0,
            "bed2p": 1.0 if bedrooms >= 2 else 0.0,
            "postwfh": 1.0 if post_wfh else 0.0,
        }
        resolved: dict[str, float] = {}
        for raw_k, val in delta_treatments.items():
            k = SHORT_ALIASES.get(raw_k, raw_k)
            if k not in self.idx:
                raise KeyError(f"Unknown structural parameter '{raw_k}' (resolved '{k}').")
            resolved[k] = resolved.get(k, 0.0) + float(val)
            if apply_cates and k in CATE_WIRING:
                for cate_k, ctx_flag in CATE_WIRING[k]:
                    if cate_k in self.idx and ctx[ctx_flag] != 0.0:
                        resolved[cate_k] = resolved.get(cate_k, 0.0) + float(val) * ctx[ctx_flag]
        return resolved

    def do_intervention(
        self,
        delta_treatments: dict[str, float],
        *,
        baseline_rent_usd: float = 4000.0,
        boro: str = "MN",
        elevator: bool = False,
        bedrooms: int = 1,
        post_wfh: bool = True,
        apply_cates: bool = True,
    ) -> dict[str, Any]:
        """Pearl Level-2 Intervention: posterior distribution of do(X -> X + delta) in specified context."""
        weights = self._resolve_weights(
            delta_treatments, boro=boro, elevator=elevator, bedrooms=bedrooms, post_wfh=post_wfh, apply_cates=apply_cates
        )
        log_eff = np.zeros(self.draws.shape[0], dtype=np.float64)
        for k, w in weights.items():
            log_eff += w * self.draws[:, self.idx[k]]
        pct = (np.exp(log_eff) - 1.0) * 100.0
        usd = baseline_rent_usd * (np.exp(log_eff) - 1.0)
        return {
            "model": self.summary.get("model", "M2_full_scm_net"),
            "context": {"boro": boro.upper(), "elevator": elevator, "bedrooms": bedrooms, "post_wfh": post_wfh},
            "resolved_terms": weights,
            "baseline_rent_usd": baseline_rent_usd,
            "log_effect_mean": float(log_eff.mean()),
            "log_effect_sd": float(log_eff.std()),
            "log_effect_ci95": [float(np.quantile(log_eff, 0.025)), float(np.quantile(log_eff, 0.975))],
            "pct_change_mean": float(pct.mean()),
            "pct_change_ci95": [float(np.quantile(pct, 0.025)), float(np.quantile(pct, 0.975))],
            "monthly_usd_change_mean": float(usd.mean()),
            "monthly_usd_change_ci95": [float(np.quantile(usd, 0.025)), float(np.quantile(usd, 0.975))],
            "prob_positive": float(np.mean(log_eff > 0.0)),
        }

    def unit_counterfactual(
        self,
        observed_rent_usd: float,
        delta_treatments: dict[str, float],
        **ctx_kwargs: Any,
    ) -> dict[str, Any]:
        """Pearl Level-3 Counterfactual: Abduction-Action-Prediction R_{do(X')}(u_i)."""
        res = self.do_intervention(delta_treatments, baseline_rent_usd=observed_rent_usd, **ctx_kwargs)
        log_eff = sum(w * self.draws[:, self.idx[k]] for k, w in res["resolved_terms"].items())
        cf_rent = observed_rent_usd * np.exp(log_eff)
        res["observed_rent_usd"] = observed_rent_usd
        res["counterfactual_rent_usd_mean"] = float(cf_rent.mean())
        res["counterfactual_rent_usd_ci95"] = [
            float(np.quantile(cf_rent, 0.025)),
            float(np.quantile(cf_rent, 0.975)),
        ]
        return res


def main() -> None:
    p = argparse.ArgumentParser(description="Query the NYC Apartment Rent Structural Causal Model (Pearl L2/L3).")
    p.add_argument("--version", choices=["auto", "v2", "v3", "v4"], default="auto")
    p.add_argument("--base-rent", type=float, default=4000.0)
    p.add_argument("--boro", choices=["MN", "BK", "QN"], default="MN")
    p.add_argument("--elevator", type=int, default=0)
    p.add_argument("--bedrooms", type=int, default=1)
    p.add_argument("--post-wfh", type=int, default=1)
    p.add_argument("--hood", type=str, default=None, help="Optional NYC neighborhood for M4a local 2D SVC lookup")
    p.add_argument("--no-cates", action="store_true")
    p.add_argument("--do", action="append", default=[], help="Intervention key=val (repeatable)")
    p.add_argument("--overprice", type=float, default=None, help="Optional initial markup delta_0 (e.g. 0.08 = +8%)")
    args = p.parse_args()

    scm = NYCRentSCM.load_default(version=args.version)
    deltas: dict[str, float] = {}
    for item in args.do:
        k, v = item.split("=", 1)
        deltas[k.strip()] = float(v.strip())
    if not deltas:
        deltas = {"in_unit_laundry_within": 1.0}

    res = scm.unit_counterfactual(
        args.base_rent,
        deltas,
        boro=args.boro,
        elevator=bool(args.elevator),
        bedrooms=args.bedrooms,
        post_wfh=bool(args.post_wfh),
        apply_cates=not args.no_cates,
    )
    if args.hood:
        svc_loc = NYCRentSCM.lookup_local_svc(args.hood)
        if svc_loc is not None:
            res["m4a_local_svc_slopes"] = svc_loc
    if args.overprice is not None:
        # Approximate within-unit FE causal search impact from structural search-matching equilibrium
        d10 = args.overprice / 0.10
        res["search_overpricing_impact"] = {
            "initial_markup_pct": round(100.0 * args.overprice, 1),
            "expected_extra_dom_days": round(8.9 * d10, 1),
            "expected_price_cut_risk_delta_pp": round(17.1 * d10, 1),
            "expected_concession_risk_delta_pp": round(9.3 * d10, 1),
            "expected_delisting_risk_delta_pp": round(2.0 * d10, 1),
            "expected_realized_net_pass_through_pct": round(5.7 * d10, 2),
        }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
