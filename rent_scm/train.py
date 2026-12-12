"""Fit conditional locations and scales of the log-price equations, or replay a saved fit."""

import argparse
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .history import closed, dates, days, history, number, physical
from .prepare import WORK
from .state import state_features

THREADS = 14
TRAIN_START = "2019-01-01"
TRAIN_END = "2026-01-01"
CAL_START = "2026-04-01"
DEV_START = "2026-05-01"
TEST_START = "2026-07-01"
TEST_END = "2026-12-01"
TARGETS = ("net", "rent")


def load_panel(path: Path) -> pd.DataFrame:
    f = pd.read_parquet(path)
    f["day"] = pd.to_datetime(f.day)
    f["end_day"] = pd.to_datetime(f.end_day)
    f.sort_values(["day", "listing_id"], inplace=True, ignore_index=True)
    return f


def matrix(x: dict[str, np.ndarray], mask: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {k: v[mask].astype(np.float32, copy=False) for k, v in x.items()}, copy=False
    )


def tree(
    x: dict[str, np.ndarray],
    y: np.ndarray,
    mask: np.ndarray,
    path: Path,
    rounds: int,
    options: dict,
    seed: int = 6,
) -> lgb.Booster:
    start = time.monotonic()
    params = dict(
        objective="huber",
        alpha=0.12,
        num_leaves=80,
        min_data_in_leaf=100,
        max_bin=127,
        learning_rate=0.06,
        feature_fraction=0.73,
        bagging_fraction=0.80,
        bagging_freq=1,
        lambda_l2=3.0,
        num_threads=THREADS,
        force_col_wise=True,
        verbosity=-1,
        deterministic=True,
        seed=seed,
    )
    params.update(options)
    n = int(mask.sum())
    print(f"Fitting {path.stem} with {n:,} examples and {len(x)} columns", flush=True)
    ds = lgb.Dataset(matrix(x, mask), label=y[mask])

    def log(env):
        if (env.iteration + 1) % 150 == 0:
            print(
                path.stem,
                env.iteration + 1,
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )

    model = lgb.train(params, ds, num_boost_round=rounds, callbacks=[log])
    model.save_model(path)
    print(path.stem, "done", round(time.monotonic() - start, 1), "s", flush=True)
    return model


def predict(
    model: lgb.Booster,
    x: dict[str, np.ndarray],
    mask: np.ndarray,
    rounds: int | None = None,
) -> np.ndarray:
    indices = np.flatnonzero(mask)
    out = np.full(len(mask), np.nan, np.float32)
    for begin in range(0, len(indices), 200000):
        ix = indices[begin : begin + 200000]
        out[ix] = model.predict(
            matrix(x, ix),
            validate_features=True,
            num_iteration=rounds,
            num_threads=THREADS,
        )
    return out


def design(
    f: pd.DataFrame, out: Path, detail: bool, fit: bool
) -> dict[str, np.ndarray]:
    when = dates(f, "day")
    x = physical(f, detail)
    path = out / "reference.txt"
    if fit:
        sel = (when >= days("2014-01-01")) & (closed(f) < days(TRAIN_START))
        model = tree(
            x,
            np.log(number(f, "net")),
            sel,
            path,
            440,
            dict(num_leaves=96, alpha=0.17, min_data_in_leaf=70),
        )
    else:
        model = lgb.Booster(model_file=path)
    base = predict(model, x, np.ones(len(f), bool))
    print("Forming history", flush=True)
    x.update(history(f, base, detail))
    return x


def extend(f: pd.DataFrame, x: dict, variant: str) -> None:
    """Hold the original reference and the measurement process fixed between arms."""
    if variant in ("minimal", "full"):
        return
    if variant not in ("state", "parcel", "interior", "peers"):
        raise ValueError("Unknown variant")
    x.update(state_features(f, x))
    if variant == "state":
        return
    for prefix in ("lot_",) if variant == "parcel" else ("lot_", "space_"):
        names = sorted(k for k in f if k.startswith(prefix))
        if not names:
            raise ValueError(f"Missing {prefix} attributes")
        x.update({k: number(f, k) for k in names})
    if variant == "peers":
        from .peers import comparables

        x.update(comparables(f, x))


def assemble(f: pd.DataFrame, x: dict, sel: np.ndarray) -> pd.DataFrame:
    d = f.loc[
        sel,
        [
            "listing_id",
            "day",
            "boro",
            "bid",
            "uid",
            "beds",
            "rent",
            "net",
            "gross",
            "end_day",
            "captured",
        ],
    ].copy()
    for k in (
        "anchor",
        "previous",
        "gap",
        "layout_n3650",
        "property_n3650",
        "local_log",
        "last_net",
        "prior_net_adjusted",
        "market",
    ):
        d[k] = x[k][sel]
    return d


def fit_model(panel: Path, out: Path, variant: str) -> None:
    """Train through 2025. Fit scales and calibrate with temporally disjoint residuals."""
    out.mkdir(parents=True, exist_ok=True)
    f = load_panel(panel)
    when = dates(f, "day")
    end = closed(f)
    detail = variant != "minimal"
    x = design(f, out, detail, True)
    extend(f, x, variant)
    # Development runs stop before the sealed period.
    if (when >= days(TEST_START)).any():
        raise ValueError("Training input contains test rows")
    sel = when >= days(TRAIN_END)
    records = assemble(f, x, sel)
    specs = {}
    for target in TARGETS:
        seen = end if target == "net" else when
        train = (when >= days(TRAIN_START)) & (seen < days(TRAIN_END))
        y = np.log(number(f, target)) - x["anchor"]
        rounds = 1800 if variant not in ("minimal", "full") else 750
        model = tree(x, y, train, out / f"{target}.txt", rounds, dict(alpha=0.10))
        for count in (
            (750, 1200, 1800) if variant not in ("minimal", "full") else (300, 500, 750)
        ):
            location = predict(model, x, sel, count) + x["anchor"]
            records[f"{target}_{count}"] = location[sel]
        specs[target] = {"rounds": rounds, "n": int(train.sum())}
        # Estimate log scale on fresh ads. Only settled net prices can train this model.
        scale_train = sel & (seen < days(CAL_START))
        errors = np.abs(np.log(number(f, target)) - location)
        scale_model = tree(
            x,
            np.log(errors + 0.008),
            scale_train,
            out / f"{target}_scale.txt",
            150,
            dict(
                objective="regression",
                num_leaves=20,
                min_data_in_leaf=140,
                learning_rate=0.045,
            ),
        )
        records[target + "_scale"] = np.exp(predict(scale_model, x, sel)[sel])
        specs[target]["scale_n"] = int(scale_train.sum())
        del model, scale_model
        gc.collect()
    if variant not in ("minimal", "full"):
        train = (when >= days(TRAIN_START)) & (end < days(TRAIN_END))
        changed = (number(f, "rent") != number(f, "net")).astype(float)
        model = tree(
            x,
            changed,
            train,
            out / "change.txt",
            400,
            dict(objective="binary", num_leaves=48),
        )
        records["p_change"] = predict(model, x, sel)[sel]
    records.to_parquet(out / "development.parquet", index=False)
    specs.update(
        {
            "variant": variant,
            "features": list(x),
            "reference_n": int(
                ((when >= days("2014-01-01")) & (end < days(TRAIN_START))).sum()
            ),
        }
    )
    (out / "fit.json").write_text(json.dumps(specs, indent=2) + "\n")


def replay(
    panel: Path,
    model_dir: Path,
    start: str,
    stop: str | None = None,
    *,
    pressure: Path | None = None,
) -> pd.DataFrame:
    """Score later ads with frozen weights. Recompute the information set on each event date."""
    specs = json.loads((model_dir / "fit.json").read_text())
    f = load_panel(panel)
    x = design(f, model_dir, specs["variant"] != "minimal", False)
    extend(f, x, specs["variant"])
    if list(x) != specs["features"]:
        raise ValueError("The feature definition differs from the fit")
    when = dates(f, "day")
    sel = when >= days(start)
    if stop:
        sel &= when < days(stop)
    records = assemble(f, x, sel)
    for target in TARGETS:
        model = lgb.Booster(model_file=model_dir / f"{target}.txt")
        scale = lgb.Booster(model_file=model_dir / f"{target}_scale.txt")
        records[target + "_mu"] = (
            predict(model, x, sel, specs[target]["rounds"]) + x["anchor"]
        )[sel]
        records[target + "_scale"] = np.exp(predict(scale, x, sel)[sel])
    if specs["variant"] not in ("minimal", "full"):
        model = lgb.Booster(model_file=model_dir / "change.txt")
        records["p_change"] = predict(model, x, sel)[sel]
    if pressure is not None:
        from .transition import STATIC

        if specs["variant"] != "state":
            raise ValueError("Weekly forecasts require the state measurement process")
        reference = lgb.Booster(model_file=pressure)
        x["expected"] = predict(reference, x, sel) + x["anchor"]
        for key in STATIC:
            if key not in records:
                records[key] = x[key][sel]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=WORK / "development.parquet")
    parser.add_argument("--out", type=Path, default=WORK / "full")
    parser.add_argument(
        "--variant", choices=["full", "minimal", "state"], default="full"
    )
    args = parser.parse_args()
    fit_model(args.panel, args.out, args.variant)
