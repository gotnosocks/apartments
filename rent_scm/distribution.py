"""Calibrate conditional quantiles and evaluate proper log scores in log monthly dollars."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .train import CAL_START, DEV_START, TARGETS, TEST_START

P = np.array(
    [
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
        0.975,
        0.99,
        0.995,
    ]
)
INTERVALS = (50, 80, 90, 95)


def quantile(q: np.ndarray, p: np.ndarray | float) -> np.ndarray:
    """Linear quantiles with matched-density exponential tails."""
    p = np.asarray(p)
    if not np.all((p > 0) & (p < 1)):
        raise ValueError("Probability outside (0,1)")
    left = (q[1] - q[0]) * P[0] / (P[1] - P[0])
    right = (q[-1] - q[-2]) * (1 - P[-1]) / (P[-1] - P[-2])
    return np.where(
        p < P[0],
        q[0] + left * np.log(p / P[0]),
        np.where(
            p > P[-1], q[-1] - right * np.log((1 - p) / (1 - P[-1])), np.interp(p, P, q)
        ),
    )


def logpdf(q: np.ndarray, z: np.ndarray) -> np.ndarray:
    i = np.searchsorted(q, z).clip(1, len(q) - 1)
    density = (P[i] - P[i - 1]) / (q[i] - q[i - 1])
    return (
        np.log(density)
        + np.minimum(z - q[0], 0) * density / P[0]
        - np.maximum(z - q[-1], 0) * density / (1 - P[-1])
    )


def group(d: pd.DataFrame, cal: dict | None = None) -> np.ndarray:
    suffix = np.where(d.gap.isna(), "new", "repeat")
    if cal is not None and "manhattan_cold" in cal:
        suffix = np.where(d.property_n3650 == 0, "cold", suffix)
    return (d.boro.astype(str) + "_" + suffix).to_numpy()


def calibration(frame: pd.DataFrame, target: str) -> dict:
    """April calibration, admitting net outcomes only after their off-market lag."""
    mask = (frame.day >= CAL_START) & (frame.day < DEV_START)
    if target == "net":
        mask &= frame.end_day + pd.Timedelta(days=7) < TEST_START
    d = frame.loc[mask]
    error = ((np.log(d[target]) - d[target + "_mu"]) / d[target + "_scale"]).to_numpy()
    labels = group(d)
    global_q = np.quantile(error, P)
    result = {}
    for k in sorted(set(labels)):
        here = labels == k
        # Pool more at the tails, where order statistics are noisier.
        support = here.sum() * np.minimum(P, 1 - P)
        w = support / (support + 35)
        q = global_q + w * (np.quantile(error[here], P) - global_q)
        if not np.all(np.diff(q) > 0):
            raise ValueError("Crossing residual quantiles")
        result[k] = {"q": q.tolist(), "n": int(here.sum())}
    return result


def apply(d: pd.DataFrame, target: str, cal: dict) -> pd.DataFrame:
    labels = group(d, cal)
    out = pd.DataFrame(index=d.index)
    mu = d[target + "_mu"]
    scale = d[target + "_scale"]
    z = (np.log(d[target]) - mu) / scale
    scores = np.zeros(len(d))
    for k in set(labels):
        hit = labels == k
        q = np.array(cal[k]["q"])
        scores[hit] = logpdf(q, z[hit].to_numpy()) - np.log(scale[hit])
    out["log_score"] = scores
    for name, p in [("mid", 0.5)] + [
        (prefix + str(level), 0.5 + sgn * level / 200)
        for level in INTERVALS
        for prefix, sgn in (("lo", -1), ("hi", 1))
    ]:
        mapping = {k: float(quantile(np.array(obj["q"]), p)) for k, obj in cal.items()}
        out[name] = np.exp(mu + scale * pd.Series(labels, index=d.index).map(mapping))
    out["actual"] = d[target]
    return out


def metrics(pred: pd.DataFrame) -> dict:
    err = pred.mid / pred.actual - 1
    result = {
        "n": len(pred),
        "mdape": float(err.abs().median()),
        "bias": float(err.median()),
        "mae": float((pred.mid - pred.actual).abs().mean()),
        "p90_ape": float(err.abs().quantile(0.90)),
        "log_score": float(pred.log_score.mean()),
        "elpd": float(pred.log_score.sum()),
        "log_rmse": float(np.sqrt((np.log(pred.mid / pred.actual) ** 2).mean())),
        "width80": float((pred.hi80 - pred.lo80).median()),
        "below80": float((pred.actual < pred.lo80).mean()),
        "above80": float((pred.actual > pred.hi80).mean()),
    }
    for level in INTERVALS:
        result["cover" + str(level)] = float(
            pred.actual.between(pred[f"lo{level}"], pred[f"hi{level}"]).mean()
        )
    return result


def baselines(d: pd.DataFrame, target: str) -> dict:
    """Use the same fallback for missing local histories in both simple benchmarks."""
    local = d.local_log.fillna(d.anchor)
    result = {}
    for name, mu in [
        ("area_beds", local),
        ("reference_market", d.anchor),
        (
            "repeat_or_local",
            (d.prior_net_adjusted if target == "net" else d.previous).fillna(local),
        ),
    ]:
        err = np.exp(mu) / d[target] - 1
        result[name] = {
            "n": len(d),
            "mdape": float(err.abs().median()),
            "bias": float(err.median()),
            "mae": float((np.exp(mu) - d[target]).abs().mean()),
        }
    return result


def breakdown(d: pd.DataFrame, pred: pd.DataFrame) -> dict:
    recent = (pd.to_datetime(d.captured) - d.day).dt.days
    masks = {
        "all": np.ones(len(d), bool),
        "repeat": d.gap.notna(),
        "new": d.gap.isna(),
        "unseen_building": d.property_n3650 == 0,
        "older": d.day < "2026-10-01",
        "prompt": recent.between(0, 7),
        "studio": d.beds == 0,
        "1bed": d.beds == 1,
        "2bed": d.beds == 2,
        "3plus": d.beds >= 3,
    }
    masks.update({b: d.boro == b for b in sorted(d.boro.unique())})
    masks.update(
        {f"m{m:02d}": d.day.dt.month == m for m in sorted(d.day.dt.month.unique())}
    )
    return {name: metrics(pred.loc[mask]) for name, mask in masks.items() if mask.sum()}


def develop(folder: Path) -> dict:
    d = pd.read_parquet(folder / "development.parquet")
    d["end_day"] = pd.to_datetime(d.end_day)
    result = {}
    cal = {}
    for target in TARGETS:
        # Use only labels available before the test. Long-lived ads are underrepresented here.
        valid = (d.day >= DEV_START) & (d.day < TEST_START)
        if target == "net":
            valid &= d.end_day + pd.Timedelta(days=7) < TEST_START
        result[target] = {}
        for count in sorted(
            int(k.split("_")[-1])
            for k in d
            if k.startswith(target + "_") and k.split("_")[-1].isdigit()
        ):
            d[target + "_mu"] = d[f"{target}_{count}"]
            cal[target] = calibration(d, target)
            pred = apply(d[valid], target, cal[target])
            result[target][str(count)] = breakdown(d[valid], pred)
            print(
                target,
                count,
                {k: round(v, 4) for k, v in result[target][str(count)]["all"].items()},
            )
        result[target]["baselines"] = baselines(d[valid], target)
    (folder / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")
    (folder / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    develop(parser.parse_args().folder)
