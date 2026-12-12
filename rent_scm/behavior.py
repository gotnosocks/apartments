"""Train and test the gross-offer trajectory model using disjoint time periods."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .evaluate import dump
from .history import dates, days, number
from .paths import DEV_READY, PATH_CUTOFF, PATH_FIT_END, PATH_START, PATH_TEST_END
from .prepare import WORK
from .state import state_features
from .train import THREADS, design, load_panel, predict, tree
from .trajectory import rollout
from .transition import (
    BINS,
    STATIC,
    STEPS,
    Kernel,
    knots,
    logits,
    rescale,
    select_step,
    transitions,
)


def population(
    panel: Path, folder: Path, fit: bool, historical: bool = False
) -> pd.DataFrame:
    """Obtain out-of-time pressure, never a residual against the ad's own fitted value."""
    f = load_panel(panel)
    day = dates(f, "day")
    eligible = f.p0.notna().to_numpy()
    if fit or historical:
        if (
            day.max() >= days(PATH_CUTOFF)
            or not (
                ((day >= days(PATH_START)) & (day < days(DEV_READY)))[eligible]
            ).all()
        ):
            raise ValueError("A reserved date entered the training panel")
    elif not (
        ((day >= days(PATH_CUTOFF)) & (day < days(PATH_TEST_END)))[eligible]
    ).all():
        raise ValueError("Unexpected trajectory test dates")
    x = design(f, folder, True, fit)
    x.update(state_features(f, x))
    base = folder / "pressure.txt"
    if fit:
        train = (day >= days("2019-01-01")) & (day < days(PATH_START))
        model = tree(
            x,
            np.log(number(f, "rent")) - x["anchor"],
            train,
            base,
            950,
            dict(alpha=0.10),
        )
    else:
        model = lgb.Booster(model_file=base)
    x["expected"] = predict(model, x, eligible) + x["anchor"]
    path_keys = [
        "listing_id",
        "bid",
        "day",
        "boro",
        "p0",
        "p7",
        "p14",
        "p21",
        "p28",
        "exit7",
        "exit14",
        "exit21",
        "exit28",
    ]
    a = f.loc[eligible, path_keys].reset_index(drop=True)
    context = pd.DataFrame({key: x[key][eligible] for key in STATIC}, copy=False)
    return pd.concat([a, context], axis=1)


def train_steps(
    history: pd.DataFrame,
    targets: pd.DataFrame,
    h_cal: pd.DataFrame,
    y_cal: pd.DataFrame,
    out: Path,
    pressure: bool,
) -> None:
    """An ablation changes only the availability of the current price signal."""
    out.mkdir(exist_ok=True)
    spec = {"pressure": pressure, "curves": knots(targets), "scales": {}, "n": {}}
    for step in STEPS:
        a, y = select_step(history, targets, step)
        new, z = select_step(h_cal, y_cal, step)
        other = dict(
            objective="binary",
            num_leaves=36,
            min_data_in_leaf=180,
            learning_rate=0.067,
            lambda_l2=6.0,
            feature_fraction=0.88,
        )
        if step == "size":
            other.update(objective="multiclass", num_class=len(BINS) - 1, num_leaves=26)
        model = tree(
            {c: a[c].to_numpy() for c in a},
            y,
            np.ones(len(y), bool),
            out / f"{step}.txt",
            100 if step == "size" else 230,
            other,
        )
        spec["scales"][step] = rescale(logits(model, new, THREADS), z)
        spec["n"][step] = [len(y), len(z)]
        del a, y, model
    dump(out / "transitions.json", spec)


def row_metrics(
    f: pd.DataFrame, h: pd.DataFrame, y: pd.DataFrame, model: Kernel
) -> tuple[dict, np.ndarray]:
    """Evaluate all six competing outcomes jointly, including the probability of no change."""
    probs = model.joint(h)
    which = (3 * y.exit + 1 + y.move * (2 * y.up - 1)).to_numpy(dtype=int)
    ll = np.log(probs[np.arange(len(which)), which])
    up = probs[:, [2, 5]].sum(axis=1)
    down = probs[:, [0, 3]].sum(axis=1)
    leave = probs[:, 3:].sum(axis=1)
    idx = y.id.to_numpy()
    table = {
        "rows": len(y),
        "n": len(f),
        "weeks": {},
        "log_score": float(ll.mean()),
        "elpd": float(ll.sum()),
        "joint_brier": float(np.mean(((np.eye(6)[which] - probs) ** 2).sum(axis=1))),
    }
    conditional, bin_y = select_step(h, y, "size")
    dist = model.prob("size", conditional)
    table["size_log_score"] = float(np.log(dist[np.arange(len(bin_y)), bin_y]).mean())
    for j in range(4):
        select = h.week.to_numpy() == j
        one = {"n": int(select.sum())}
        for name, actual, p in [
            ("exit", y.exit, leave),
            ("increase", y.up, up),
            ("cut", y.move - y.up, down),
        ]:
            a = actual.to_numpy()[select]
            b = p[select]
            one[name] = dict(
                observed=float(a.mean()),
                predicted=float(b.mean()),
                brier=float(((a - b) ** 2).mean()),
            )
        table["weeks"][j + 1] = one
    # Keep identifiers only on this in-memory vector for paired clustering.
    return table, np.bincount(idx, weights=ll, minlength=len(f))


def evaluate(f: pd.DataFrame, folder: Path) -> dict:
    h, y = transitions(f)
    output = {
        "rows": len(f),
        "buildings": int(f.bid.nunique()),
        "by_boro": f.boro.value_counts().to_dict(),
    }
    values = {}
    for tag in ("restricted", "response"):
        inputs = h.drop(columns=["pressure"]) if tag == "restricted" else h
        output[tag], values[tag] = row_metrics(
            f, inputs, y, Kernel(folder / tag, THREADS)
        )
    clusters = pd.factorize(f.bid)[0]
    diff = values["response"] - values["restricted"]
    exposure = np.bincount(y.id.to_numpy(), minlength=len(f))
    mean = diff.sum() / len(y)
    z = np.bincount(clusters, weights=diff - mean * exposure)
    se = np.sqrt((z @ z) * len(z) / (len(z) - 1)) / len(y)
    output["paired_gain_nats_per_week"] = {
        "beta": float(mean),
        "lo": float(mean - 1.96 * se),
        "hi": float(mean + 1.96 * se),
    }
    output["by_borough_gain"] = {
        k: float(diff[ii].sum() / exposure[ii].sum())
        for k in output["by_boro"]
        for ii in [(f.boro == k).to_numpy()]
    }
    output["rollout"] = rollout(f, folder, THREADS)
    return output


def fit_behavior(panel: Path, out: Path) -> None:
    f = population(panel, out, True)
    gc.collect()
    train = f[f.day < PATH_FIT_END].reset_index(drop=True)
    cal = f[(f.day >= "2026-01-01") & (f.day < "2026-05-01")].reset_index(drop=True)
    dev = f[f.day >= "2026-05-01"].reset_index(drop=True)
    print("Risk sets", len(train), len(cal), len(dev), flush=True)
    h, y = transitions(train)
    k, z = transitions(cal)
    support = calibration_support(train)
    for tag, full in (("restricted", False), ("response", True)):
        train_steps(
            h if full else h.drop(columns=["pressure"]),
            y,
            k if full else k.drop(columns=["pressure"]),
            z,
            out / tag,
            full,
        )
    dump(out / "support.json", support)
    del h, y, k, z, train, f
    gc.collect()
    dev.to_parquet(out / "development.parquet", index=False)
    dump(out / "behavior_dev.json", evaluate(dev, out))


def calibration_support(f: pd.DataFrame) -> dict:
    """Empirical pressure support within borough × broad bedroom band × history."""
    data = f[["boro", "beds", "gap"]].copy()
    data["band"] = data.beds.clip(upper=3).astype(int)
    data["seen"] = data.gap.notna().astype(int)
    data["signal"] = np.log(f.p0) - f.expected
    return {
        f"{boro}-{bed}-{seen}": {
            "n": len(v),
            "range": np.quantile(v.signal, [0.025, 0.975]).tolist(),
        }
        for (boro, bed, seen), v in data.groupby(["boro", "band", "seen"])
    }


def replay_behavior(panel: Path, model: Path, out: Path) -> None:
    f = population(panel, model, False)
    gc.collect()
    f.to_parquet(out / "predictions.parquet", index=False)
    dump(out / "behavior_test.json", evaluate(f, model))


def weights(model: Path) -> dict:
    files = [
        *model.rglob("*.txt"),
        *model.glob("*/transitions.json"),
        model / "support.json",
    ]
    return {
        str(p.relative_to(model)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(files)
    }


def launch(work: Path, test: bool, cloud: bool) -> None:
    stage = "test" if test else "fit"
    folder = work / "trajectory"
    data = work / f"path_{stage}.parquet"
    if (test and (folder / "predictions.parquet").exists()) or (
        not test and folder.exists()
    ):
        raise FileExistsError("Refusing to overwrite an earlier run")
    if test and json.loads((folder / "frozen.json").read_text()) != weights(folder):
        raise ValueError("Dynamic weights changed after development")
    if cloud:
        from .remote import pack, submit

        submit(
            work, folder, data, "behavior", pack(folder, weights=True) if test else None
        )
    elif test:
        replay_behavior(data, folder, folder)
    else:
        folder.mkdir()
        fit_behavior(data, folder)
    if not test:
        dump(folder / "frozen.json", weights(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--modal", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    launch(args.work, args.test, args.modal)
