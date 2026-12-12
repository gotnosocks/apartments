"""One pre-specified conditional spread calibration, with unchanged forecast medians."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .blend import frame, mix
from .distribution import apply, group, metrics, quantile
from .evaluate import dump, fingerprint, load
from .prepare import WORK
from .train import CAL_START, DEV_START, TARGETS, TEST_END, TEST_START


def coordinates(
    d: pd.DataFrame, target: str, cal: dict
) -> tuple[np.ndarray, np.ndarray]:
    labels = group(d, cal)
    q = np.array(
        [
            [quantile(np.asarray(v["q"]), p) for p in (0.1, 0.5, 0.9)]
            for v in cal.values()
        ]
    )
    knots = q[pd.Index(list(cal)).get_indexer(labels)]
    width = d[target + "_scale"].to_numpy() * (knots[:, 2] - knots[:, 0])
    if np.any(~np.isfinite(width) | (width <= 0)) or not set(labels).issubset(cal):
        raise ValueError(
            "Need finite positive interval widths with known calibration groups"
        )
    return knots, np.log(width)


def train(d: pd.DataFrame, target: str, cal: dict) -> dict:
    fit = (d.day >= CAL_START) & (d.day < DEV_START) & (d.property_n3650 > 0)
    if target == "net":
        fit &= d.end_day + pd.Timedelta(days=7) < TEST_START
    a = d.loc[fit]
    if len(a) < 500:
        raise ValueError("Insufficient released prices in the calibration window")
    knots, x = coordinates(a, target, cal)
    center = float(np.median(x))
    x -= center
    err = (np.log(a[target].to_numpy()) - a[target + "_mu"].to_numpy()) / a[
        target + "_scale"
    ].to_numpy() - knots[:, 1]
    side = np.where(err < 0, knots[:, 1] - knots[:, 0], knots[:, 2] - knots[:, 1])
    y = np.log(np.maximum(np.abs(err) / side, 1.0e-9))

    def loss(b: float) -> float:
        u = y - b * x
        u -= np.quantile(u, 0.8)
        return float(np.mean(np.maximum(0.8 * u, -0.2 * u)))

    optimum = minimize_scalar(
        loss, bounds=(-0.30, 0.30), method="bounded", options=dict(xatol=1e-7)
    )
    if not optimum.success:
        raise ValueError("No scale optimum")
    b = float(optimum.x)
    return dict(
        n=len(a), center=center, slope=b, intercept=float(np.quantile(y - b * x, 0.8))
    )


def transform(d: pd.DataFrame, target: str, cal: dict, spec: dict) -> pd.DataFrame:
    """Does not need prices, closure labels, or the other forecast margin."""
    c = d.copy()
    q, x = coordinates(c, target, cal)
    factor = np.exp(spec["intercept"] + spec["slope"] * (x - spec["center"])).clip(
        0.75, 1.35
    )
    factor[d.property_n3650.to_numpy() == 0] = 1
    s = c[target + "_scale"].to_numpy(dtype=float)
    c[target + "_mu"] = c[target + "_mu"] + s * (1 - factor) * q[:, 1]
    c[target + "_scale"] = s * factor
    return c


def add_intervals(d: pd.DataFrame, model: Path, results: Path) -> pd.DataFrame:
    """Append marginal 80% bands. Keep the frozen medians and joint law intact."""
    if fingerprint(model) != load(results / "blend_fit.json")["hashes"]["blend"]:
        raise ValueError("These interval adjustments require the frozen combination")
    cal = load(model / "calibration.json")
    coefficients = load(results / "precision.json")
    out = d.copy()
    for t in TARGETS:
        recipe = coefficients[t]
        if not recipe["selected"]:
            continue
        changed = transform(d, t, cal[t], recipe["spec"])
        knots, _ = coordinates(changed, t, cal[t])
        for j, level in [(0, 10), (2, 90)]:
            out[f"{t}_adjusted_p{level}"] = np.exp(
                changed[t + "_mu"] + changed[t + "_scale"] * knots[:, j]
            )
    return out


def diagnostic(d: pd.DataFrame, target: str, cal: dict, spec: dict) -> dict:
    adj = transform(d, target, cal, spec)
    _, width = coordinates(d, target, cal)
    parts = np.array_split(np.argsort(width, kind="stable"), 5)
    a, b = apply(d, target, cal), apply(adj, target, cal)
    np.testing.assert_allclose(a.mid, b.mid, rtol=2e-12)
    result = {}
    for key, p in (("original", a), ("proposed", b)):
        table = metrics(p)
        bins = [metrics(p.iloc[i])["cover80"] for i in parts]
        table.update(
            by_width=bins,
            mean_absolute_calibration_error=float(np.abs(np.array(bins) - 0.8).mean()),
        )
        result[key] = table
    result["gain_nats"] = (
        result["proposed"]["log_score"] - result["original"]["log_score"]
    )
    result["calibration_gain"] = (
        result["original"]["mean_absolute_calibration_error"]
        - result["proposed"]["mean_absolute_calibration_error"]
    )
    return result


def fit(work: Path) -> dict:
    locked = load(work / "blend_fit.json")
    for name, expected in locked["hashes"].items():
        if fingerprint(work / name) != expected:
            raise ValueError("Use the frozen pricing combination")
    d = mix(
        frame(work / "state", True),
        frame(work / "complete_peers", True),
        load(work / "blend" / "fit.json")["weight"],
    )
    cal = load(work / "blend" / "calibration.json")
    result = {}
    for t in TARGETS:
        spec = train(d, t, cal[t])
        valid = (d.day >= DEV_START) & (d.day < TEST_START) & (d.property_n3650 > 0)
        if t == "net":
            valid &= d.end_day + pd.Timedelta(days=7) < TEST_START
        check = diagnostic(d[valid], t, cal[t], spec)
        keep = check["gain_nats"] > 0 and check["calibration_gain"] > 0
        result[t] = dict(spec=spec, selected=keep, development=check)
    dump(work / "precision.json", result)
    return result


def evaluate(work: Path) -> dict:
    cal = load(work / "blend" / "calibration.json")
    result = load(work / "precision.json")
    d = frame(work / "blend", False)
    for t in TARGETS:
        for name, valid in (
            ("earlier_test", d.day < TEST_END),
            ("december", d.day >= TEST_END),
        ):
            if name == "december" and t == "net":
                continue
            result[t][name] = diagnostic(
                d.loc[valid & (d.property_n3650 > 0)], t, cal[t], result[t]["spec"]
            )
    dump(work / "precision_audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    out = (evaluate if args.test else fit)(args.work)
    for t, obj in out.items():
        for name, value in obj.items():
            if isinstance(value, dict) and "gain_nats" in value:
                print(
                    t,
                    obj["selected"],
                    name,
                    value["gain_nats"],
                    value["calibration_gain"],
                    value["proposed"]["by_width"],
                )
