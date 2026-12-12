"""Partial pooling of the no-building-history residual distribution on development data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .compare import labelled
from .distribution import P, apply, group, metrics
from .evaluate import dump, fingerprint, load
from .prepare import WORK
from .train import CAL_START, TARGETS, TEST_START


def adjust(d: pd.DataFrame, target: str, cal: dict, active: bool = True) -> dict:
    """Separate median and spread. Shrink the noisier displacement more strongly."""
    if len(d) < 50 or d.property_n3650.ne(0).any():
        raise ValueError("Need cold development examples")
    keys = group(d)
    standardized = (
        (np.log(d[target]) - d[target + "_mu"]) / d[target + "_scale"]
    ).to_numpy()
    index = np.searchsorted(P, [0.1, 0.5, 0.9])
    transformed = np.empty(len(d))
    for label in np.unique(keys):
        q = np.array(cal[label]["q"])
        lo, center, hi = q[index]
        here = keys == label
        transformed[here] = (standardized[here] - center) / (hi - lo)
    left, mid, right = np.quantile(transformed, [0.1, 0.5, 0.9])
    shift = 0.5 * mid if active else 0.0
    width = 0.25 + 0.75 * (right - left) if active else 1.0
    result = cal.copy()
    for key, v in cal.items():
        if not key.endswith("_new"):
            continue
        q = np.array(v["q"])
        a, c, b = q[index]
        new = c + shift * (b - a) + width * (q - c)
        result[key[:-3] + "cold"] = dict(
            q=new.tolist(), n=len(d), width=float(width), shift=float(shift)
        )
    return result


def calibrate(d: pd.DataFrame, target: str, cal: dict) -> tuple[dict, dict]:
    """Choose on out-of-fold predictions by building, then pool all available cases."""
    if target == "net":
        d = d[d.end_day + pd.Timedelta(days=7) < TEST_START]
    keys = d.bid.unique().copy()
    np.random.default_rng(3807).shuffle(keys)
    naive = apply(d, target, cal)
    folds = []
    for chunk in np.array_split(keys, 5):
        hit = d.bid.isin(chunk)
        temporary = adjust(d[~hit], target, cal)
        folds.append(apply(d[hit], target, temporary))
    candidate = pd.concat(folds).loc[d.index]
    a, b = metrics(naive), metrics(candidate)
    selected = bool(
        b["log_score"] > a["log_score"]
        and abs(b["cover80"] - 0.8) < abs(a["cover80"] - 0.8)
        and b["mdape"] <= a["mdape"] + 0.002
    )
    fitted = adjust(d, target, cal, selected)
    effect = fitted["manhattan_cold"]
    return fitted, dict(
        before=a,
        after=b,
        selected=selected,
        width=effect["width"],
        shift=effect["shift"],
    )


def correction(
    work: Path, arm: str, complete: bool = False, freeze: bool = False
) -> dict:
    name = ("complete_" if complete else "challenge_") + arm
    folder = work / name
    original = load(folder / "calibration.json")
    if "manhattan_cold" in original["net"]:
        raise ValueError("Correction already committed")
    if complete:
        f = pd.read_parquet(folder / "development.parquet")
        f = f[
            (f.day >= CAL_START) & (f.day < TEST_START) & f.property_n3650.eq(0)
        ].copy()
        for t in TARGETS:
            f[t + "_mu"] = f[t + "_1800"]
    else:
        f = labelled(folder / "development.parquet", "fit", True)
    new, result = {}, {}
    for t in TARGETS:
        new[t], result[t] = calibrate(f, t, original[t])
    dump(work / (name + "_correction.json"), result)
    if freeze:
        # Keep the development validation and original calibration for the paired
        # pre/post comparison. Check both prediction hashes when scoring later.
        dev = load(work / (name + "_fit.json"))
        if dev["hashes"] != fingerprint(folder):
            raise ValueError("Original weights changed")
        dump(folder / "ordinary.json", original)
        dump(folder / "calibration.json", new)
        dump(work / (name + "_frozen.json"), fingerprint(folder))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["interior", "peers", "parcel"])
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    result = correction(args.work, args.arm, args.complete, args.freeze)
    for t, v in result.items():
        print(
            t,
            v["selected"],
            {k: v["after"][k] for k in ("mdape", "log_score", "cover80")},
        )
