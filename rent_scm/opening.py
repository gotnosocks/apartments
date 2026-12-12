"""Propagate an intervention at the opening of an ad, without conditioning on future survival."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import load
from .joint import Revision
from .lifecycle import Lifecycle, inputs, shocks
from .prepare import WORK


def describe(y: dict) -> dict:
    def amount(v):
        values = v[np.isfinite(v)]
        if not len(values):
            return None
        return dict(
            mean=float(values.mean()),
            p10_p50_p90=np.quantile(values, [0.1, 0.5, 0.9]).tolist(),
        )

    active = y["entered"]
    return dict(
        opening=amount(y["opening"]),
        first_night_active=float(active.mean()),
        first_night_if_active=amount(y["first"]),
        stopped_gross_if_active=amount(y["stopped"]),
        exited_by_week_four_if_active=float(y["entered_and_exited"][active].mean())
        if active.any()
        else None,
        last_gross=amount(y["gross"]),
        discounted=float(y["discounted"].mean()),
        last_net=amount(y["net"]),
        unchanged=float((np.abs(y["net"] / y["opening"] - 1) < 1.0e-7).mean()),
    )


def simulate(
    work: Path,
    listing: int,
    information: str,
    shift: float,
    sensitivity: float,
    draws: int = 10000,
    seed: int = 803,
    batch: Path | None = None,
    known_price: float | None = None,
) -> dict:
    if (
        information not in ("before", "opening", "history")
        or not 100 <= draws <= 100000
    ):
        raise ValueError("Use a supported information time and 100 to 100,000 draws")
    if known_price is not None and information != "opening":
        raise ValueError("A known opening requires --information opening")
    if batch and (
        information == "history" or (information == "opening" and known_price is None)
    ):
        raise ValueError(
            "Use before, or opening with --known-price, for a prospective batch"
        )
    source = batch or work / "entry" / "predictions.parquet"
    data = pd.read_parquet(source, filters=[("listing_id", "=", listing)])
    if len(data) != 1:
        raise ValueError(
            "Supply one listing ID from the complete July–October replay or a new batch"
        )
    law = Lifecycle.load(work)
    rng = np.random.default_rng(seed)
    evidence = information == "history"
    if information == "before":
        flat = Revision.from_row(
            data,
            load(work / "blend" / "calibration.json"),
            load(work / "blend" / "joint.json"),
        )
        opening = np.exp(flat.sample(rng, draws)[0])
    else:
        price = float(data.rent.iloc[0] if known_price is None else known_price)
        if not np.isfinite(price) or price <= 0:
            raise ValueError("Opening price must be positive")
        opening = np.full(draws, price)
    u = shocks(draws, rng)
    if evidence:
        law.condition(data.iloc[np.zeros(draws, int)].reset_index(drop=True), u)
    x = inputs(data, draws)
    a = law.run(x, opening, u)
    b = law.run(x, opening, u, shift, sensitivity)
    if evidence:
        np.testing.assert_allclose(a["net"], a["net"][0], rtol=1.0e-8)
    change = b["net"] - a["net"]
    row = data.iloc[0]
    key = f"{row.boro}-{min(3, int(row.beds))}-{int(pd.notna(row.gap))}"
    bounds = load(work / "entry" / "support.json").get(key, {}).get("range")
    inside = None
    if bounds:
        gap = np.log(opening) - row.expected
        alt = gap + np.log1p(shift)
        inside = float(
            (
                (np.minimum(gap, alt) >= bounds[0])
                & (np.maximum(gap, alt) <= bounds[1])
            ).mean()
        )
    dev = load(work / "entry" / "chain_dev.json")
    arm = "blind" if information == "before" else "conditional"
    result = dict(
        listing_id=int(listing),
        information=information,
        draws=draws,
        shift=shift,
        sensitivity=sensitivity,
        fraction_in_opening_support=inside,
        dynamic_passed_development_gate=None if evidence else dev[arm]["selected"],
        baseline=describe(a),
        scenario=describe(b),
        paired_net_change_mean=float(change.mean()),
        paired_net_change_p10_p50_p90=np.quantile(change, [0.1, 0.5, 0.9]).tolist(),
        change_in_first_night_membership=float(np.mean(a["entered"] != b["entered"])),
        interpretation="Same listing opportunity and shared ranks. The imposed change enters at opening. Sensitivity sets the assumed behavioral response, which is not identified. The last net ask is a recorded offer. The history option reconstructs the documented capped movements. Support is for the initial ask only.",
    )
    if information == "before":
        from .forecast import quantiles

        d = quantiles(data.copy(), work / "blend")
        result["factual_forecast"] = dict(
            method="Calibrated two-price model before observing the opening",
            **{
                k: float(d[k].iloc[0])
                for k in (
                    "rent_p10",
                    "rent_p50",
                    "rent_p90",
                    "net_p10",
                    "net_p50",
                    "net_p90",
                    "p_stay",
                )
            },
        )
    if information == "opening":
        from .mixture import HERE, forecast, moves
        from .stay import given_opening

        raw, recalibrated = given_opening(data, opening[:1], law)
        result["unchanged_given_opening"] = dict(
            path_probability=float(raw[0]),
            calibrated_probability=float(recalibrated[0]),
            interpretation="Factual probability of a final recorded net ask equal to the opening. The calibrated forecast is separate from both simulated worlds.",
        )
        selected = load(HERE / "mixture_dev.json")["improved_both"]
        logs, info = moves(
            data, opening[:1], raw, law, rng, k=min(1024, max(48, draws // 10))
        )
        predicted = forecast(opening[:1], logs, recalibrated if selected else raw)
        result["factual_forecast"] = dict(
            method="Dynamic path with recalibrated stay probability"
            if selected
            else "Dynamic path with original stay probability",
            observed_opening=float(opening[0]),
            changed_draws=info["retained"],
            **{
                k: round(float(v[0]), 2)
                if k.startswith("net_") or k == "mean_net"
                else float(v[0])
                for k, v in predicted.items()
            },
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--listing", type=int, required=True)
    ap.add_argument(
        "--information", choices=["before", "opening", "history"], required=True
    )
    ap.add_argument("--shift", type=float, required=True)
    ap.add_argument("--sensitivity", type=float, required=True)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--batch", type=Path)
    ap.add_argument(
        "--known-price",
        type=float,
        help="Condition on this observed opening instead of the archived opening",
    )
    args = ap.parse_args()
    try:
        r = simulate(
            args.work,
            args.listing,
            args.information,
            args.shift,
            args.sensitivity,
            args.draws,
            batch=args.batch,
            known_price=args.known_price,
        )
    except (ValueError, FileNotFoundError) as exc:
        ap.error(str(exc))
    print(json.dumps(r, indent=2, allow_nan=False))
