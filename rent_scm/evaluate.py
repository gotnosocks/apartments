"""Seal development choices, check coverage, and compare frozen fits on the same future ads."""

import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .distribution import apply, baselines, breakdown, develop
from .joint import diagnostics, fit_joint
from .prepare import WORK
from .train import DEV_START, TARGETS, TEST_END, TEST_START


def dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def fingerprint(folder: Path) -> dict:
    files = sorted(
        [*folder.glob("*.txt"), folder / "fit.json", folder / "calibration.json"]
    )
    if (folder / "joint.json").exists():
        files.append(folder / "joint.json")
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def freeze(work: Path) -> dict:
    """Use the disjoint validation months to examine fit length, preserving the final checkpoints."""
    result = {}
    for variant in ("minimal", "full", "state"):
        folder = work / variant
        val = develop(folder)
        fit = load(folder / "fit.json")
        result[variant] = {
            k: {
                count: details["all"] for count, details in v.items() if count.isdigit()
            }
            for k, v in val.items()
        }
        result[variant]["unseen"] = val["net"][str(fit["net"]["rounds"])][
            "unseen_building"
        ]
        if variant == "state":
            dev = pd.read_parquet(folder / "development.parquet")
            for t in TARGETS:
                dev[t + "_mu"] = dev[t + "_" + str(fit[t]["rounds"])]
            cal = load(folder / "calibration.json")
            joint = fit_joint(dev, cal)
            dump(folder / "joint.json", joint)
            keep = (dev.day >= DEV_START) & (
                dev.end_day + pd.Timedelta(days=7) < TEST_START
            )
            result[variant]["joint"] = diagnostics(dev[keep], cal, joint)
        result[variant]["hashes"] = fingerprint(folder)
    dump(work / "validation.json", result)
    return result


def bootstrap(d: pd.DataFrame, pred: pd.DataFrame, comparison: pd.DataFrame) -> dict:
    """Paired building-block bootstrap conditional on these months, not new time shocks."""
    rng = np.random.default_rng(823)
    index = pd.factorize(d.bid)[0]
    n = index.max() + 1
    x = (pred.mid / pred.actual - 1).abs().to_numpy()
    y = (comparison.mid / comparison.actual - 1).abs().to_numpy()
    ix, iy = np.argsort(x), np.argsort(y)
    hit = pred.actual.between(pred.lo80, pred.hi80).to_numpy()
    score = (pred.log_score - comparison.log_score).to_numpy()
    samples = []
    for _ in range(499):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[index]
        med = x[ix[np.searchsorted(np.cumsum(w[ix]), w.sum() / 2)]]
        comp = y[iy[np.searchsorted(np.cumsum(w[iy]), w.sum() / 2)]]
        samples.append(
            [med, med - comp, np.average(hit, weights=w), np.average(score, weights=w)]
        )
    return {
        key: np.quantile(z, [0.025, 0.975]).tolist()
        for key, z in zip(
            ["mdape", "mdape_minus_full", "cover80", "log_score_minus_full"],
            np.array(samples).T,
            strict=True,
        )
    }


def error_audit(work: Path, d: pd.DataFrame, pred: pd.DataFrame) -> dict:
    db = duckdb.connect(config={"threads": 3})
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    score = d[["listing_id"]].copy()
    score["error"] = np.log(pred.mid / pred.actual)
    db.register("score", score)
    flags = [
        "regulated",
        "basement",
        "duplex",
        "loft",
        "sublet",
        "flex",
        "penthouse",
        "described",
        "reno",
    ]
    details = db.sql(f"""select {",".join(flags)},ntile(100) over(order by error,listing_id) as tail
        from p join score using(listing_id)""").df()
    return {
        k: {flag: float(g[flag].mean()) for flag in flags}
        for k, g in [
            ("under", details[details["tail"] == 1]),
            ("over", details[details["tail"] == 100]),
            ("all", details),
        ]
    }


def evaluate(work: Path) -> dict:
    validation = load(work / "validation.json")
    result = {}
    reference = None
    full = {}
    for variant in ("minimal", "full", "state"):
        folder = work / variant
        if fingerprint(folder) != validation[variant]["hashes"]:
            raise ValueError(f"Model files changed since calibration for {variant}")
        d = pd.read_parquet(folder / "predictions.parquet")
        d = d[d.day.between(TEST_START, TEST_END, inclusive="left")].reset_index(
            drop=True
        )
        if not d.listing_id.is_unique:
            raise ValueError("Duplicated test observations")
        if reference is None:
            reference = d[["listing_id", "rent", "net"]]
        pd.testing.assert_frame_equal(reference, d[["listing_id", "rent", "net"]])
        cal = load(folder / "calibration.json")
        result[variant] = {}
        for target in TARGETS:
            pred = apply(d, target, cal[target])
            result[variant][target] = breakdown(d, pred)
            if variant == "full":
                full[target] = pred
            if variant == "state":
                result[variant][target]["ci"] = bootstrap(d, pred, full[target])
                result[variant][target]["baselines"] = baselines(d, target)
                if target == "net":
                    result["tails"] = error_audit(work, d, pred)
            print(variant, target, result[variant][target]["all"], flush=True)
        if variant == "state":
            result["joint"] = diagnostics(d, cal, load(folder / "joint.json"))
            result["test"] = {
                "units": int(d.uid.nunique()),
                "ads": len(d),
                "buildings": int(d.bid.nunique()),
                "first": str(d.day.min().date()),
                "last": str(d.day.max().date()),
                "off_missing": int(d.end_day.isna().sum()),
                "net_changed": int((d.net != d.rent).sum()),
                "net_below_gross": int((d.net < d.gross).sum()),
            }
    db = duckdb.connect()
    db.read_parquet(str(work / "panel.parquet")).create_view("p")
    expected = db.execute(
        "select count(*) from p where day>=? and day<?", [TEST_START, TEST_END]
    ).fetchone()[0]
    if expected != len(reference):
        raise ValueError("Test set omitted rows")
    dump(work / "test.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("stage", choices=["freeze", "test"])
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.work)
    else:
        evaluate(args.work)
