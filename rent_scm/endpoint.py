"""Fit, validate and query the observation law linked to the frozen four-week model."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .behavior import population, weights
from .evaluate import dump, load
from .paths import PATH_CUTOFF, PATH_FIT_END, PATH_TEST_END
from .prepare import WORK
from .projection import (
    abduct,
    conditional_check,
    evaluate,
    forward,
    initial,
    innovations,
)
from .terminal import STEPS, Observation, fit
from .train import THREADS
from .trajectory import support
from .transition import Kernel


def frozen(folder: Path) -> dict:
    return {
        member: hashlib.sha256((folder / member).read_bytes()).hexdigest()
        for member in ["observation.json", *[k + ".txt" for k in STEPS]]
    }


def labels(source: Path, f: pd.DataFrame) -> pd.DataFrame:
    y = pd.read_parquet(source, columns=["listing_id", "net", "gross", "end_day"])
    a = f.merge(y, on="listing_id", how="left", validate="1:1")
    a["end_day"] = pd.to_datetime(a.end_day)
    if a[["net", "gross"]].isna().any().any() or not a.listing_id.equals(f.listing_id):
        raise ValueError("Every path needs a matching recorded endpoint")
    return a


def fit_stage(source: Path, model: Path, out: Path) -> None:
    f = labels(source, population(source, model, False, historical=True))
    release = f.end_day + pd.Timedelta(days=7)
    train = f[(f.day < PATH_FIT_END) & (release < "2026-01-01")].reset_index(drop=True)
    cal = f[
        (f.day >= "2026-01-01") & (f.day < "2026-04-01") & (release < "2026-05-01")
    ].reset_index(drop=True)
    dev = f[
        (f.day >= "2026-05-01") & (f.day < PATH_CUTOFF) & (release < PATH_CUTOFF)
    ].reset_index(drop=True)
    print("Released path labels", len(train), len(cal), len(dev), flush=True)
    fit(train, cal, out)
    weekly = Kernel(model / "response", THREADS)
    end = Observation(out, THREADS)
    result = evaluate(dev, weekly, end, load(model / "support.json"), test=False)
    result["selected"] = all(
        result["net"][key] < result["stopped"][key]
        for key in ("crps_mean", "stay_fair_brier")
    )
    dump(out / "endpoint_dev.json", result)
    dev.to_parquet(out / "development.parquet", index=False)


def test_stage(source: Path, model: Path, out: Path) -> None:
    f = pd.read_parquet(source)
    if not f.day.between(PATH_CUTOFF, PATH_TEST_END, inclusive="left").all():
        raise ValueError("Unexpected dates in endpoint replay")
    weekly = Kernel(model / "response", THREADS)
    end = Observation(model / "endpoint", THREADS)
    check = conditional_check(f, weekly, end)
    result = evaluate(f, weekly, end, load(model / "support.json"), test=True)
    result["abduction"] = check
    dump(out / "endpoint_test.json", result)
    f[["listing_id", "net", "gross", "end_day"]].to_parquet(
        out / "predictions.parquet", index=False
    )


def launch(work: Path, cloud: bool, test: bool) -> dict:
    model = work / "trajectory"
    folder = work / "endpoint"
    if weights(model) != load(model / "frozen.json"):
        raise ValueError("The first-night model must be frozen")
    if (not test and folder.exists()) or (
        test and (folder / "predictions.parquet").exists()
    ):
        raise FileExistsError("Use a fresh experiment directory")
    if test and frozen(folder) != load(folder / "frozen.json"):
        raise ValueError("Endpoint weights changed")
    with TemporaryDirectory(dir=work) as tmp:
        source = work / "path_fit.parquet"
        if test:
            source = Path(tmp) / "paths.parquet"
            f = labels(
                work / "path_test.parquet",
                pd.read_parquet(model / "predictions.parquet"),
            )
            f.to_parquet(source, index=False)
            # Assemble only the weights needed at inference, without training outcomes.
            root = Path(tmp) / "model"
            (root / "endpoint").mkdir(parents=True)
            shutil.copytree(model / "response", root / "response")
            shutil.copy(model / "support.json", root)
            for key in frozen(folder):
                shutil.copy(folder / key, root / "endpoint")
            model = root
        mode = "endpoint_test" if test else "endpoint_dev"
        if cloud:
            from .remote import pack, submit

            submit(work, folder, source, mode, pack(model, weights=True))
        else:
            folder.mkdir(exist_ok=True)
            (test_stage if test else fit_stage)(source, model, folder)
    if not test:
        dump(folder / "frozen.json", frozen(folder))
    return load(folder / (mode + ".json"))


def simulate(
    work: Path,
    listing: int,
    shift: float,
    sensitivity: float,
    condition: bool = False,
    draws: int = 10000,
    seed: int = 197,
) -> dict:
    if not 100 <= draws <= 100000:
        raise ValueError("Use 100 through 100,000 draws")
    folder = work / "endpoint"
    model = work / "trajectory"
    f = pd.read_parquet(
        model / "predictions.parquet", filters=[("listing_id", "=", listing)]
    )
    if len(f) != 1:
        raise ValueError("Use an eligible ad in the July–October 2026 replay")
    if not load(folder / "endpoint_dev.json")["selected"]:
        raise ValueError("The development check did not pass")
    weekly = Kernel(model / "response")
    end = Observation(folder)
    x = initial(f, draws)
    noise = innovations(draws, np.random.default_rng(seed))
    if condition:
        factual = labels(folder / "predictions.parquet", f)
        abduct(
            factual.iloc[np.zeros(draws, int)].reset_index(drop=True),
            weekly,
            end,
            noise,
        )
    a = forward(x, weekly, end, noise)
    b = forward(x, weekly, end, noise, shift, sensitivity)
    if condition:
        np.testing.assert_allclose(a["net"], a["net"][0], rtol=1e-7)
    obj = dict(
        listing_id=listing,
        draws=draws,
        observed=condition,
        shift=shift,
        sensitivity=sensitivity,
        in_initial_support=bool(
            support(f, load(model / "support.json"), (0.0, shift))[0]
        ),
        interpretation="Same first-night listing opportunity and shocks. Exits stop weekly price changes. The final fields can include reposts, corrections and concessions. Each weekly movement, remaining gross log adjustment and log discount is bounded by log(1.25). No signed rent or identified elasticity.",
        outcomes={},
    )
    for k in ("first", "stopped", "gross", "net", "discounted", "last_exit"):
        obj["outcomes"][k] = dict(
            baseline_mean=float(a[k].mean()), scenario_mean=float(b[k].mean())
        )
    obj["paired_net_change_p10_p50_p90"] = np.quantile(
        b["net"] - a["net"], [0.1, 0.5, 0.9]
    ).tolist()
    obj["mean_net_change_fixed_discount_fraction"] = float(
        (b["gross"] * np.exp(-a["discount"]) - a["net"]).mean()
    )
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("fit", "test"):
        commands.add_parser(name).add_argument("--modal", action="store_true")
    q = commands.add_parser("simulate")
    q.add_argument("--listing", type=int, required=True)
    q.add_argument("--shift", type=float, required=True)
    q.add_argument("--sensitivity", type=float, required=True)
    q.add_argument("--draws", type=int, default=10000)
    q.add_argument("--observed", action="store_true")
    args = parser.parse_args()
    if args.mode == "simulate":
        try:
            result = simulate(
                args.work,
                args.listing,
                args.shift,
                args.sensitivity,
                args.observed,
                args.draws,
            )
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        result = launch(args.work, args.modal, args.mode == "test")
        print(result["net"], result["improvements"]["stopped"])
