"""Combine independent location estimates conditional on the amount of building history."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .compare import scores
from .distribution import apply, calibration, metrics
from .evaluate import dump, fingerprint, load
from .joint import fit_joint
from .prepare import WORK
from .train import DEV_START, TARGETS, TEST_END, TEST_START


def mix(a: pd.DataFrame, b: pd.DataFrame, share: float) -> pd.DataFrame:
    if not 0 <= share <= 1:
        raise ValueError("Weight outside [0,1]")
    if (
        len(a) == 0
        or not a.index.equals(b.index)
        or any(
            not a[k].equals(b[k])
            for k in ("listing_id", "day", "bid", "property_n3650")
        )
    ):
        raise ValueError("Must compare the same ordered observations and histories")
    w = np.where(a.property_n3650 == 0, 1.0, share)
    c = a.copy()
    for target in TARGETS:
        mu, scale = target + "_mu", target + "_scale"
        c[mu] = (1 - w) * a[mu] + w * b[mu]
        c[scale] = np.sqrt(
            (1 - w) * a[scale] ** 2
            + w * b[scale] ** 2
            + w * (1 - w) * (a[mu] - b[mu]) ** 2
        )
    c["p_change"] = (1 - w) * a.p_change + w * b.p_change
    return c


def frame(folder: Path, fit: bool) -> pd.DataFrame:
    df = pd.read_parquet(
        folder / ("development.parquet" if fit else "predictions.parquet")
    )
    df["captured"] = pd.to_datetime(df.captured)
    if fit:
        for t in TARGETS:
            df[t + "_mu"] = df.pop(t + "_1800")
    return df.sort_values(["day", "listing_id"]).reset_index(drop=True)


def choose(work: Path) -> dict:
    out = work / "blend"
    if out.exists():
        raise FileExistsError(out)
    a = frame(work / "state", True)
    b = frame(work / "complete_peers", True)
    base = load(work / "state" / "calibration.json")
    extra = load(work / "complete_peers" / "calibration.json")
    result = {}
    cals = {}
    for key, weight in (("original", None), ("gate", 0.0), ("blend", 0.5)):
        d = a if weight is None else mix(a, b, weight)
        result[key] = {}
        cals[key] = {}
        for target in TARGETS:
            cal = calibration(d, target) if key == "blend" else base[target].copy()
            if weight is not None:
                cal.update(
                    {k: v for k, v in extra[target].items() if k.endswith("_cold")}
                )
            cals[key][target] = cal
            valid = (d.day >= DEV_START) & (d.day < TEST_START)
            if target == "net":
                valid &= d.end_day + pd.Timedelta(days=7) < TEST_START
            pred = apply(d[valid], target, cal)
            result[key][target] = {
                "history": metrics(pred[d.property_n3650.loc[valid] > 0]),
                "all": metrics(pred),
            }
    selected = max(
        ("gate", "blend"), key=lambda k: result[k]["net"]["history"]["log_score"]
    )
    weight = 0.5 if selected == "blend" else 0.0
    d = mix(a, b, weight)
    out.mkdir()
    dump(out / "fit.json", {"variant": "blend", "weight": weight})
    dump(out / "calibration.json", cals[selected])
    dump(out / "joint.json", fit_joint(d, cals[selected]))
    result.update(
        selected=selected,
        hashes={k: fingerprint(work / k) for k in ("state", "complete_peers", "blend")},
    )
    dump(work / "blend_fit.json", result)
    return result


def evaluate(work: Path) -> dict:
    selected = load(work / "blend_fit.json")
    for model, lock in selected["hashes"].items():
        if fingerprint(work / model) != lock:
            raise ValueError("Weights changed after development")
    out = work / "blend"
    a = frame(work / "state", False)
    b = frame(work / "complete_peers", False)
    d = mix(a, b, load(out / "fit.json")["weight"])
    d.to_parquet(out / "predictions.parquet", index=False)
    results = {}
    for stage, mask in (("test", d.day < TEST_END), ("december", d.day >= TEST_END)):
        sel = d.loc[mask].sort_values("listing_id").reset_index(drop=True)
        ref = a.loc[mask].sort_values("listing_id").reset_index(drop=True)
        results[stage] = scores(sel, ref, out, work / "state", stage, False)
    dump(work / "blend_test.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        print(evaluate(args.work)["december"]["rent"]["all"])
    else:
        print(choose(args.work)["selected"])
