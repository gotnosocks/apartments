"""Fit the previously selected specification on an older archive, then measure later edits."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from .challenge import stream
from .cold import correction
from .compare import calibrate
from .distribution import apply, metrics
from .evaluate import bootstrap, dump, fingerprint, load
from .prepare import WORK
from .train import TEST_START, fit_model, replay
from .vintage import DAY0


def fit_vintage(panel: Path, out: Path) -> None:
    """Inner training uses no observations on or after July 1, even as lagged history."""
    with TemporaryDirectory() as temp:
        root = Path(temp)
        early = root / "training.parquet"
        db = duckdb.connect(config={"threads": 3, "memory_limit": "2000MB"})
        db.read_parquet(str(panel)).create_view("combined")
        db.sql("select * from combined where day<?", params=[TEST_START]).write_parquet(
            str(early)
        )
        db.close()
        fitted = root / "complete_peers"
        fit_model(early, fitted, "peers")
        calibrate(fitted)
        dump(root / "complete_peers_fit.json", {"hashes": fingerprint(fitted)})
        adj = correction(root, "peers", complete=True, freeze=True)
        locked = fingerprint(fitted)
        dump(out / "edition_fit.json", dict(calibration=adj, weights=locked))
        replay(panel, fitted, DAY0).to_parquet(out / "predictions.parquet", index=False)
        for name in locked:
            (fitted / name).rename(out / name)


def launch(work: Path, cloud: bool) -> None:
    vintage = work / "vintage"
    folder = vintage / "fit"
    if folder.exists():
        raise FileExistsError(folder)
    with TemporaryDirectory(dir=work) as tmp:
        data = Path(tmp) / "stream.parquet"
        print(stream(vintage, data, "peers", "december", True), flush=True)
        if cloud:
            from .remote import submit

            submit(work, folder, data, "vintage", None)
        else:
            folder.mkdir()
            fit_vintage(data, folder)
    f = pd.read_parquet(folder / "predictions.parquet")
    out = {
        "n": len(f),
        "start": str(f.day.min().date()),
        "stop": str(f.day.max().date()),
        "ids_sha256": hashlib.sha256(
            f.listing_id.to_numpy(dtype="<i8").tobytes()
        ).hexdigest(),
        "weights": fingerprint(folder),
    }
    o = apply(f, "rent", load(folder / "calibration.json")["rent"])
    out["opening"] = metrics(o)
    out["by_day"] = {
        str(day.date()): metrics(o.loc[g.index]) for day, g in f.groupby("day")
    }
    out["by_borough"] = {name: metrics(o.loc[g.index]) for name, g in f.groupby("boro")}
    out["captured_by_next_day"] = int(
        (f.captured <= f.day + pd.Timedelta(days=1)).sum()
    )
    dump(work / "edition.json", out)
    print(out["opening"])


def audit(work: Path) -> dict:
    """Compare on common days and use the older opening amount for both forecasts."""
    folder = work / "vintage" / "fit"
    earlier = pd.read_parquet(folder / "predictions.parquet").set_index("listing_id")
    current = work / "complete_peers"
    later = pd.read_parquet(current / "december.parquet").set_index("listing_id")
    later = later[later.day.between(DAY0, "2026-12-11")]
    common = earlier.index.intersection(later.index)
    e = earlier.loc[common]
    f = later.loc[common].copy()
    result = dict(
        earlier=len(earlier),
        later=len(later),
        common=len(common),
        opening_changed=int((e.rent != f.rent).sum()),
        date_changed=int((e.day != f.day).sum()),
        building_changed=int((e.bid != f.bid).sum()),
    )
    f["rent"] = e.rent
    a = apply(e, "rent", load(folder / "calibration.json")["rent"])
    b = apply(f, "rent", load(current / "calibration.json")["rent"])
    result.update(
        vintage=metrics(a),
        retrospective=metrics(b),
        median_absolute_relative_revision=float(np.median(np.abs(b.mid / a.mid - 1))),
        p95_absolute_relative_revision=float(
            np.quantile(np.abs(b.mid / a.mid - 1), 0.95)
        ),
        paired_intervals={
            k.replace("_minus_full", "_minus_retrospective"): v
            for k, v in bootstrap(e, a, b).items()
        },
    )
    dump(work / "edition_audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--modal", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        print(audit(args.work))
    else:
        launch(args.work, args.modal)
