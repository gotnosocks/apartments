"""Price a batch against saved prior-day states. This path never needs a training panel."""

import argparse
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .blend import mix
from .evaluate import load
from .forecast import INPUTS, quantiles
from .history import days, number, physical
from .peers import comparables
from .prepare import WORK
from .snapshot import CHANGES, NEARBY, RELATIVE, STATES, index_keys
from .transition import STATIC

HERE = Path(__file__).with_name("results")


def lookup(folder: Path, spec: dict, f: pd.DataFrame, base: np.ndarray) -> dict:
    """Look up one table at a time. Unknown keys get the model's original empty history."""
    if not pd.to_datetime(f.day).eq(spec["date"]).all():
        raise ValueError(f"Only the indexed day {spec['date']} is valid")
    x = {
        "reference": base,
        "day": np.full(len(f), days(spec["date"]), dtype=np.float32),
        "month": f.day.dt.month.to_numpy(dtype=np.float32),
        "weekday": f.day.dt.weekday.to_numpy(dtype=np.float32),
        "dom": f.day.dt.day.to_numpy(dtype=np.float32),
    }
    for level, keys in index_keys(f, spec["names"]).items():
        table = pd.read_parquet(folder / (level + ".parquet"), use_threads=False)
        if (
            len(table) != spec["sizes"][level]
            or not table.index_key.is_monotonic_increasing
        ):
            raise ValueError("Invalid saved key index")
        pos = np.searchsorted(table.index_key.to_numpy(), keys)
        pos = np.minimum(pos, len(table) - 1)
        seen = table.index_key.to_numpy()[pos] == keys
        for col in table:
            if col == "index_key":
                continue
            if col in STATES or re.search(r"_(?:closed|n)\d+$", col):
                default = 0.0
            else:
                default = spec["defaults"].get(col, np.nan)
            x[col] = np.where(seen, table[col].to_numpy()[pos], default)
        del table
    for name in RELATIVE:
        x[name] = x[name] - base
    market = x["market"] = np.nan_to_num(x["city_35"])
    x["anchor"] = market + base
    x["momentum"] = x["city_10"] - market
    x["season"] = market - x["city_365"]
    x["local_shift"] = x["area_35"] - market
    x["prior_net_adjusted"] = x["last_net"] + market - x["last_net_market"]
    for name, key in CHANGES.items():
        x[name] = x[key] - x.pop("prev_" + name)
    for prefix, noise in (("ask_", 0.068), ("adj_", 0.055)):
        total = np.zeros(len(f))
        variance = np.full(len(f), noise**2)
        for key in STATES:
            if key.startswith(prefix):
                total += x[key]
                variance += x.pop(key + "_variance")
        x[prefix + "sum"] = total
        x[prefix + "sd"] = np.sqrt(variance)
    return {k: v.astype(np.float32, copy=False) for k, v in x.items()}


def neighborhood(f: pd.DataFrame, x: dict, folder: Path, spec: dict) -> dict:
    ref = pd.read_parquet(folder / "neighbors.parquet", use_threads=False)
    if len(ref) != spec["neighbors"]["n"]:
        raise ValueError("Incomplete neighbor index")
    n = len(ref)
    feed = pd.concat([ref[["day", "bid"]], f[["day", "bid"]]], ignore_index=True)
    feed["end_day"] = pd.NaT
    # Only the pre-month release indicator is used by the peer equation.
    feed.loc[np.flatnonzero(ref.released.to_numpy()), "end_day"] = pd.Timestamp(
        "2010-01-01"
    )
    features = {k: np.concatenate([number(ref, k), x[k]]) for k in NEARBY}
    values = tuple(
        np.concatenate([number(ref, k), np.zeros(len(f), np.float32)])
        for k in ("premium", "net_premium", "edit")
    )
    ans = comparables(
        feed, features, centered=values, asof=spec["neighbors"]["month"], workers=2
    )
    return {k: v[n:] for k, v in ans.items()}


def predict_file(folder: Path, name: str, x: dict) -> np.ndarray:
    model = lgb.Booster(model_file=folder / (name + ".txt"))
    frame = pd.DataFrame({k: x[k] for k in model.feature_name()}, copy=False).astype(
        np.float32
    )
    return model.predict(frame, num_threads=2, validate_features=True).astype(
        np.float32
    )


def arm(f: pd.DataFrame, x: dict, folder: Path) -> pd.DataFrame:
    out = f[["listing_id", "day", "boro", "bid", "uid", "beds"]].copy()
    for k in ("gap", "property_n3650"):
        out[k] = x[k]
    for target in ("rent", "net"):
        out[target + "_mu"] = predict_file(folder, target, x) + x["anchor"]
        out[target + "_scale"] = np.exp(predict_file(folder, target + "_scale", x))
    out["p_change"] = predict_file(folder, "change", x)
    return out


def score(work: Path, folder: Path, ads: pd.DataFrame) -> pd.DataFrame:
    """Score only allowlisted inputs. Any contemporaneous outcomes are ignored."""
    spec = load(folder / "index.json")
    if ads.empty or not ads.listing_id.is_unique or ads.listing_id.isna().any():
        raise ValueError("A non-empty day with unique listing IDs is required")
    if not set(INPUTS).issubset(ads):
        raise ValueError(f"Missing columns {sorted(set(INPUTS) - set(ads))}")
    prior = pd.read_parquet(folder / "known.parquet", use_threads=False)
    if (
        len(prior) != spec["rows"]
        or prior.listing_id.isin(ads.listing_id.astype("int64")).any()
    ):
        raise ValueError("Incomplete history or listing ID already in the index")
    del prior
    f = ads.sort_values("listing_id", ignore_index=True)
    f["day"] = pd.to_datetime(f.day)
    x = physical(f, True)
    base = predict_file(work / "state", "reference", x)
    x.update(lookup(folder, spec, f, base))
    first = arm(f, x, work / "state")
    x["expected"] = predict_file(work / "trajectory", "pressure", x) + x["anchor"]
    for k in STATIC:
        if k not in first:
            first[k] = x[k]
    second = work / "complete_peers"
    lots = None
    for k in load(second / "fit.json")["features"]:
        if not k.startswith(("space_", "lot_")):
            continue
        if k in f:
            x[k] = number(f, k)
        elif k.startswith("lot_") and (folder / "lots.parquet").exists():
            if lots is None:
                lots = (
                    pd.read_parquet(folder / "lots.parquet")
                    .set_index("bid")
                    .reindex(f.bid)
                )
            x[k] = number(lots, k)
        else:
            x[k] = np.full(len(f), np.nan, np.float32)
    x.update(neighborhood(f, x, folder, spec))
    model = work / "blend"
    return quantiles(
        mix(first, arm(f, x, second), load(model / "fit.json")["weight"]), model
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--index", type=Path)
    ap.add_argument("--ads", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adjust-intervals", action="store_true")
    ap.add_argument("--program-alternative", action="store_true")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Use a new output path")
    result = score(
        args.work, args.index or args.work / "index", pd.read_parquet(args.ads)
    )
    if args.adjust_intervals:
        from .precision import add_intervals

        result = add_intervals(result, args.work / "blend", HERE)
    if args.program_alternative:
        from .program import alternative, indicators

        result = alternative(
            result,
            indicators(args.ads),
            load(args.work / "blend" / "calibration.json")["rent"],
            load(HERE / "program_fit.json")["rent"]["spec"],
        )
    result.to_parquet(args.out, index=False)
    print("Scored", len(result), "ads for", result.day.iloc[0].date(), "at", args.out)
