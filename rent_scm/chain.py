"""Fit the opening-to-first-night branch and evaluate complete trajectories on every opening."""

import argparse
import gc
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from .behavior import calibration_support, weights
from .blend import frame, mix
from .chain_score import evaluate
from .endpoint import frozen
from .entry import Entry, train_entry
from .evaluate import dump, fingerprint, load
from .lifecycle import Lifecycle
from .paths import DEV_READY, PATH_CUTOFF, PATH_FIT_END, PATH_START, PATH_TEST_END
from .prepare import WORK
from .state import state_features
from .terminal import Observation
from .train import THREADS, design, load_panel, predict
from .transition import STATIC, Kernel

HERE = Path(__file__).with_name("results")
PRICE = ["rent_mu", "rent_scale", "net_mu", "net_scale", "p_change"]


def hashes(folder: Path) -> dict:
    return {
        **frozen(folder),
        **{
            key: hashlib.sha256((folder / key).read_bytes()).hexdigest()
            for key in ("active.txt", "support.json")
        },
    }


def source(work: Path, dest: Path, test: bool) -> None:
    """Only join the five model outputs to the historical panel at evaluation dates."""
    if test:
        predictions = frame(work / "blend", False)
        predictions = predictions[predictions.day < PATH_TEST_END]
    else:
        predictions = mix(
            frame(work / "state", True),
            frame(work / "complete_peers", True),
            load(work / "blend" / "fit.json")["weight"],
        )
        predictions = predictions[
            predictions.day.between("2026-05-01", DEV_READY, inclusive="left")
        ]
    if invalid_predictions(predictions):
        raise ValueError("Invalid frozen forecasts")
    stage = "test" if test else "fit"
    with duckdb.connect(
        config={
            "memory_limit": "850MB",
            "threads": 2,
            "preserve_insertion_order": False,
            "temp_directory": str(dest.parent / "tmp"),
        }
    ) as db:
        db.read_parquet(str(work / f"path_{stage}.parquet")).create_view("p")
        db.register("pred", predictions[["listing_id", *PRICE]])
        db.execute(
            """copy (select * from p left join pred using(listing_id)) to ?
                      (format parquet,compression zstd)""",
            [str(dest)],
        )


def invalid_predictions(f: pd.DataFrame) -> bool:
    return (
        f.empty or not f.listing_id.is_unique or not np.isfinite(f[PRICE]).all().all()
    )


def context(panel: Path, folder: Path, test: bool) -> pd.DataFrame:
    """Score the pre-2023 reference on every ad, including those with no usable p0."""
    f = load_panel(panel)
    if test:
        keep = f.day.between(PATH_CUTOFF, PATH_TEST_END, inclusive="left")
        score = keep
        limit = PATH_TEST_END
    else:
        # The path extractor intentionally skips December 2025 and ends May 26.
        keep = f.day.between(
            PATH_START, PATH_FIT_END, inclusive="left"
        ) | f.day.between("2026-01-01", DEV_READY, inclusive="left")
        score = f.day.between("2026-05-01", DEV_READY, inclusive="left")
        limit = PATH_CUTOFF
    if (
        (f.day >= limit).any()
        or not score.equals(f.rent_mu.notna())
        or invalid_predictions(f.loc[score])
    ):
        raise ValueError("Unexpected calendar or score assignment")
    x = design(f, folder, True, False)
    x.update(state_features(f, x))
    model = lgb.Booster(model_file=folder / "pressure.txt")
    x["expected"] = predict(model, x, keep.to_numpy()) + x["anchor"]
    keys = [
        "listing_id",
        "day",
        "bid",
        "boro",
        "rent",
        "gross",
        "net",
        "end_day",
        "p0",
        *[f"p{h}" for h in (7, 14, 21, 28)],
        *[f"exit{h}" for h in (7, 14, 21, 28)],
        *PRICE,
    ]
    data = f.loc[keep, keys].reset_index(drop=True)
    static = pd.DataFrame({key: x[key][keep.to_numpy()] for key in STATIC})
    return pd.concat([data, static], axis=1)


def stage(panel: Path, model: Path, out: Path, test: bool) -> None:
    f = context(panel, model, test)
    gc.collect()
    directory = model / "entry" if test else out
    if not test:
        train = f[f.day < PATH_FIT_END].reset_index(drop=True)
        cal = f[
            f.day.between("2026-01-01", "2026-04-01", inclusive="left")
        ].reset_index(drop=True)
        train_entry(train, cal, out)
        dump(out / "support.json", calibration_support(train.assign(p0=train.rent)))
        f = f[f.day >= "2026-05-01"].reset_index(drop=True)
        del train, cal
        gc.collect()
    law = Lifecycle(
        Entry(directory, THREADS),
        Kernel(model / "response", THREADS),
        Observation(model / "endpoint", THREADS),
    )
    summary = evaluate(
        f,
        law,
        load(model / "calibration.json"),
        load(model / "joint.json"),
        load(directory / "support.json"),
        test,
    )
    if test:
        f.to_parquet(out / "predictions.parquet", index=False)
    dump(out / ("chain_test.json" if test else "chain_dev.json"), summary)


def launch(work: Path, test: bool, cloud: bool) -> dict:
    locked = load(HERE / "blend_fit.json")["hashes"]
    for key, expected in locked.items():
        if fingerprint(work / key) != expected:
            raise ValueError("Opening model changed")
    if weights(work / "trajectory") != load(HERE / "trajectory_frozen.json") or frozen(
        work / "endpoint"
    ) != load(HERE / "endpoint_frozen.json"):
        raise ValueError("Weekly or final model changed")
    out = work / "entry"
    if (not test and out.exists()) or (test and (out / "predictions.parquet").exists()):
        raise FileExistsError("Use a fresh experiment directory")
    if test and hashes(out) != load(HERE / "chain_frozen.json"):
        raise ValueError("First-day mechanisms changed")
    mode = "chain_test" if test else "chain_dev"
    with TemporaryDirectory(dir=work) as folder:
        root = Path(folder)
        path = root / "stream.parquet"
        source(work, path, test)
        model = root / "model"
        model.mkdir()
        for filename in ("pressure.txt", "reference.txt"):
            shutil.copy(work / "trajectory" / filename, model)
        shutil.copytree(work / "trajectory" / "response", model / "response")
        for filename in ("calibration.json", "joint.json"):
            shutil.copy(work / "blend" / filename, model)
        for name, keys in [
            ("endpoint", frozen(work / "endpoint")),
            ("entry", hashes(out) if test else {}),
        ]:
            if keys:
                (model / name).mkdir()
                for item in keys:
                    shutil.copy(work / name / item, model / name / item)
        if cloud:
            from .remote import pack, submit

            submit(work, out, path, mode, pack(model, weights=True))
        else:
            out.mkdir(exist_ok=True)
            stage(path, model, out, test)
    if not test:
        dump(out / "frozen.json", hashes(out))
    return load(out / (mode + ".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "test"])
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--modal", action="store_true")
    args = parser.parse_args()
    result = launch(args.work, args.mode == "test", args.modal)
    for key in ("conditional", "blind"):
        print(key, result[key]["selected"], result[key]["improvements"]["static"])
