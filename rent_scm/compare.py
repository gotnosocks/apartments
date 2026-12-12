"""Paired scoring for the building removal, original information and short fresh-date tests."""

import argparse
import hashlib
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .challenge import ARMS
from .distribution import apply, calibration, metrics
from .evaluate import bootstrap, dump, fingerprint, load
from .joint import diagnostics, fit_joint
from .prepare import WORK
from .train import DEV_START, TARGETS, TEST_END, TEST_START


def labelled(path: Path, stage: str, masked: bool) -> pd.DataFrame:
    """Independently check lack of prior property observations on challenge rows."""
    frame = pd.read_parquet(path)
    frame["day"] = pd.to_datetime(frame.day)
    frame["end_day"] = pd.to_datetime(frame.end_day)
    frame["captured"] = pd.to_datetime(frame.captured)
    if stage == "fit":
        for target in TARGETS:
            frame[target + "_mu"] = frame[target + "_1800"]
        frame = frame[(frame.day >= DEV_START) & (frame.day < TEST_START)]
    elif stage == "test":
        frame = frame[(frame.day >= TEST_START) & (frame.day < TEST_END)]
    elif stage == "december":
        frame = frame[frame.day >= TEST_END]
    else:
        raise ValueError(stage)
    if masked:
        db = duckdb.connect(config={"threads": 1, "memory_limit": "256MB"})
        db.register("scored", frame[["listing_id", "bid"]])
        fold = 8 if stage == "fit" else 9
        ids = db.sql(
            f"select listing_id from scored where hash(bid::bigint)%10={fold}"
        ).df()
        frame = frame[frame.listing_id.isin(ids.listing_id)]
        if (
            frame.property_n3650.ne(0).any()
            or frame.gap.notna().any()
            or frame.groupby("bid").day.nunique().max() != 1
        ):
            raise ValueError("An evaluated building reached its own history")
    if frame.empty or frame.listing_id.duplicated().any():
        raise ValueError("Expected nonempty samples with unique ids")
    return frame.sort_values("listing_id").reset_index(drop=True)


def calibrate(folder: Path) -> None:
    """Use only the fit partition. The missing buildings enter after the April calibration."""
    dev = pd.read_parquet(folder / "development.parquet")
    for t in TARGETS:
        dev[t + "_mu"] = dev[t + "_1800"]
    cal = {t: calibration(dev, t) for t in TARGETS}
    dump(folder / "calibration.json", cal)
    dump(folder / "joint.json", fit_joint(dev, cal))


def scores(
    d: pd.DataFrame,
    ref: pd.DataFrame,
    folder: Path,
    base: Path,
    stage: str,
    masked: bool,
) -> dict:
    for field in ["listing_id", "bid", "day", "net", "rent", "end_day"]:
        if not d[field].equals(ref[field]):
            raise ValueError(f"Mismatched rows or labels in {field}")
    result = {
        "n": len(d),
        "buildings": int(d.bid.nunique()),
        "first": str(d.day.min().date()),
        "last": str(d.day.max().date()),
        "id_sha256": hashlib.sha256(
            d.listing_id.to_numpy(dtype="<i8").tobytes()
        ).hexdigest(),
        "hashes": fingerprint(folder),
    }
    cal, reference = [load(g / "calibration.json") for g in (folder, base)]
    for t in ("rent",) if stage == "december" else TARGETS:
        sel = np.ones(len(d), dtype=bool)
        if stage == "fit" and t == "net":
            sel = (d.end_day + pd.Timedelta(days=7) < TEST_START).to_numpy()
        rows, control = d.loc[sel], ref.loc[sel]
        pred = apply(rows, t, cal[t])
        comp = apply(control, t, reference[t])
        dif = pred.log_score - comp.log_score
        improvement = bootstrap(rows, pred, comp) if folder != base else {}
        table = {
            "all": metrics(pred),
            "base": metrics(comp),
            "mean_gain": float(dif.mean()),
            "elpd_gain": float(dif.sum()),
            "paired_ci": {
                k.replace("_minus_full", "_minus_base"): v
                for k, v in improvement.items()
            },
        }
        for area in ("manhattan", "brooklyn", "queens"):
            table[area] = metrics(pred.loc[rows.boro == area])
        if not masked:
            for tag, check in [
                ("unseen", rows.property_n3650 == 0),
                (
                    "known_building_new_unit",
                    (rows.property_n3650 > 0) & rows.gap.isna(),
                ),
                ("repeat", rows.gap.notna()),
                ("recent_capture", rows.captured <= rows.day + pd.Timedelta(days=3)),
            ]:
                if check.sum() > 10:
                    table[tag] = {
                        "arm": metrics(pred.loc[check]),
                        "base": metrics(comp.loc[check]),
                        "mean_gain": float(dif.loc[check].mean()),
                    }
        result[t] = table
        if t == "net":
            result["joint"] = diagnostics(rows, cal, load(folder / "joint.json"))
    return result


def compare(work: Path, arm: str, stage: str, complete: bool = False) -> dict:
    prefix = "complete_" if complete else "challenge_"
    base = work / ("state" if complete else "challenge_state")
    folder = work / (prefix + arm)
    if stage == "fit":
        if (folder / "ordinary.json").exists():
            raise ValueError("This model is already frozen")
        calibrate(folder)
    else:
        expected = load(work / f"{prefix}{arm}_fit.json")["hashes"]
        correction = work / f"{prefix}{arm}_frozen.json"
        if correction.is_file():
            expected = load(correction)
        if fingerprint(folder) != expected:
            raise ValueError("Weights changed after development")
    name = "development.parquet" if stage == "fit" else "predictions.parquet"
    frame = labelled(
        folder / ("december.parquet" if stage == "december" else name),
        stage,
        not complete,
    )
    reference = labelled(base / name, stage, not complete)
    result = scores(frame, reference, folder, base, stage, not complete)
    if (folder / "ordinary.json").exists():
        held = frame[frame.property_n3650 == 0]
        if len(held):
            ordinary = load(folder / "ordinary.json")
            result["cold_without_correction"] = {
                k: metrics(apply(held, k, ordinary[k])) for k in TARGETS if k in result
            }
    dump(work / f"{prefix}{arm}_{stage}.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "test", "december"])
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    result = compare(args.work, args.arm, args.stage, args.complete)
    for t in TARGETS:
        if t in result:
            print(t, result[t]["all"], result[t]["mean_gain"])
