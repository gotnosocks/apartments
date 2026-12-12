"""Precompute the unmodified filter and rolling history at a fixed day boundary.

Append one zero-reference query per observed key combination. Each reads
the same pre-update state because all query dates are tied. Save unique
sufficient summaries for reassembling new, previously unknown combinations.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import dump
from .history import Past, closed, dates, days, history, lag, number
from .peers import WINDOW, amounts
from .state import state_features

LEVELS = {
    "city": "boro",
    "zone": "boro",
    "segment": "segment",
    "area": "area",
    "comps": "comps",
    "property": "bid",
    "layout": "layout",
    "stack": "stack",
    "unit": "uid",
    "hood": "area",
    "building": "bid",
    "bed": "layout",
    "apt": "uid",
}
STATES = {
    "ask_city": "boro",
    "ask_zone": "area",
    "ask_segment": "segment",
    "ask_block": "block",
    "ask_building": "bid",
    "ask_layout": "layout",
    "ask_line": "stack",
    "ask_apartment": "uid",
    "adj_city": "boro",
    "adj_area": "area",
    "adj_building": "bid",
    "adj_unit": "uid",
}
RELATIVE = [
    "previous_rebased",
    *[
        f"{k}_{term}"
        for k in ("property", "layout", "stack", "unit")
        for term in (("recent", "rebased") if k != "unit" else ("recent",))
    ],
    "building_net_rebased",
    "bed_net_rebased",
    "apt_net_rebased",
]
CHANGES = dict(
    peer_shift="property_365", layout_shift="layout_540", area_shift="area_180"
)
DERIVED = {
    "reference",
    "day",
    "month",
    "weekday",
    "dom",
    "anchor",
    "market",
    "momentum",
    "season",
    "local_shift",
    "prior_net_adjusted",
    *CHANGES,
}
NAMES = ("boro", "area", "line")
NEARBY = (
    "lon",
    "lat",
    "beds",
    "baths",
    "reference",
    "units",
    "built",
    "lot_unit_area",
    "RENTAL",
)


def index_keys(f: pd.DataFrame, names: dict) -> dict:
    """Integer keys persist across batches. Unseen lines and areas cannot collide."""
    boro, area, line = [pd.Index(names[key]).get_indexer(f[key]) for key in NAMES]
    bid = f.bid.to_numpy(dtype=np.int64)
    uid = f.uid.to_numpy(dtype=np.int64)
    beds = f.beds.to_numpy(dtype=np.int64)
    if (
        len(names["line"]) >= 100000
        or (boro < 0).any()
        or (beds < 0).any()
        or (beds > 5).any()
        or (bid <= 0).any()
        or (uid <= 0).any()
        or (bid >= 2**63 // 100000).any()
    ):
        raise ValueError("Check borough, key or bedroom support")
    lat, lon = number(f, "lat"), number(f, "lon")
    cells = np.floor((lat - 40) * 500).astype(np.float64) * 10000 + np.floor(
        (lon + 75) * 400
    )
    block = np.where(np.isfinite(cells), cells, -1 - bid).astype(np.int64)
    stack = np.where(f.line.eq("").to_numpy(), -uid - 1, bid * 100000 + line)
    return dict(
        boro=boro,
        area=area,
        segment=boro * 10 + beds,
        comps=area * 10 + beds,
        bid=bid,
        layout=bid * 10 + beds,
        stack=stack,
        uid=uid,
        block=block,
    )


def feature_key(k: str) -> str:
    if k.startswith("previous") or k in (
        "gap",
        "last_net",
        "last_net_market",
        "prior_year",
        "second_net",
    ):
        return "uid"
    if k == "local_log":
        return "comps"
    return LEVELS[k.split("_")[0]]


def save_groups(
    g: pd.DataFrame, hist: dict, prior: dict, previous: dict, folder: Path
) -> dict:
    if any(g[key].isna().any() for key in NAMES):
        raise ValueError("Missing area or line index keys")
    names = {key: pd.unique(g[key]).tolist() for key in NAMES}
    groups = index_keys(g, names)
    n = len(g)
    blocks = {key: {} for key in groups}
    for name, value in hist.items():
        if name not in DERIVED:
            blocks[feature_key(name)][name] = value[-n:]
    blocks["uid"].update({"prev_" + key: v for key, v in previous.items()})
    if set(prior) != set(STATES):
        raise ValueError("Missing filter components")
    defaults = {}
    for key, level in STATES.items():
        mean, var, default = prior[key]
        if len(mean) != n:
            raise ValueError("Expected only the padded forecast day")
        blocks[level][key] = mean
        blocks[level][key + "_variance"] = var
        defaults[key + "_variance"] = float(default)
    sizes = {}
    for level, key in groups.items():
        vals, ids = np.unique(key, return_index=True)
        y = pd.DataFrame(
            dict(index_key=vals, **{k: v[ids] for k, v in blocks[level].items()})
        )
        y.to_parquet(folder / (level + ".parquet"), index=False, compression="zstd")
        sizes[level] = len(y)
    return dict(names=names, defaults=defaults, sizes=sizes)


def rolling(
    f: pd.DataFrame, reference: np.ndarray, date: str, out: Path
) -> tuple[dict, dict]:
    if not (f.day < pd.Timestamp(date)).all() or not f.day.is_monotonic_increasing:
        raise ValueError("Use strictly prior history in chronological order")
    keys = ["uid", "bid", "beds", "area", "line", "lat", "lon", "boro"]
    columns = (
        keys
        + "day end_day rent net floor baths sqft rooms reno regulated dish laundry".split()
    )
    q = f[columns].drop_duplicates(keys).copy().reset_index(drop=True)
    q["rent"] = 1.0
    q["net"] = 1.0
    q["day"] = pd.Timestamp(date)
    q["end_day"] = pd.NaT
    all_rows = pd.concat([f[columns], q], ignore_index=True)
    base = np.concatenate([reference, np.zeros(len(q), dtype=np.float32)])
    h = history(all_rows, base)
    # A relisted apartment may have a different reported layout. Retain past
    # levels here and subtract from the current (possibly different) keys later.
    apt = Past.make(all_rows.uid.to_numpy(), closed(all_rows), dates(all_rows, "day"))
    last = apt.last()[-len(q) :]
    previous = {key: lag(h[name], last) for key, name in CHANGES.items()}
    del apt
    capture = {}
    states = state_features(all_rows, h, capture)
    spec = save_groups(q, h, capture, previous, out)
    return {key: val[: len(f)] for key, val in {**h, **states}.items()}, spec


def save_neighbors(f: pd.DataFrame, x: dict, date: str, out: Path) -> dict:
    month = days(date[:7] + "-01")
    t = dates(f, "day")
    idx = (t >= month - WINDOW) & (t < month)
    g = f.loc[idx, ["day", "bid"]].reset_index(drop=True)
    g["released"] = closed(f)[idx] < month
    for key in NEARBY:
        g[key] = x[key][idx] if key in x else number(f, key)[idx]
    opened, net, diff = amounts(f, x["anchor"])
    g["premium"] = opened[idx]
    g["net_premium"] = np.where(g.released, net[idx], 0.0)
    g["edit"] = np.where(g.released, diff[idx], 0.0)
    g.to_parquet(out / "neighbors.parquet", index=False, compression="zstd")
    return dict(month=month, n=len(g), usable_net=int(g.released.sum()))


def calibrators(f: pd.DataFrame, x: dict, model: Path, out: Path, threads: int) -> None:
    """Export past forecast contexts only. Never pass labels to the new listing."""
    import lightgbm as lgb

    from .transition import STATIC

    mask = (f.day >= "2026-03-01").to_numpy()
    if not mask.any():
        return
    pressure = lgb.Booster(model_file=model / "pressure.txt")
    frame = pd.DataFrame(
        {key: x[key][mask].astype(np.float32) for key in pressure.feature_name()}
    )
    expected = (
        pressure.predict(frame, validate_features=True, num_threads=threads).astype(
            np.float32
        )
        + x["anchor"][mask]
    )
    d = f.loc[mask, ["listing_id", "bid", "day", "boro"]].reset_index(drop=True)
    context = pd.DataFrame(
        {k: expected if k == "expected" else x[k][mask] for k in STATIC}
    )
    pd.concat([d, context], axis=1).to_parquet(
        out / "contexts.parquet", index=False, compression="zstd"
    )


def build(panel: Path, model: Path, out: Path, date: str) -> None:
    """Construct the index from prior observations, then replay without padding."""
    import gc

    from .forecast import INPUTS
    from .train import load_panel

    stream = load_panel(panel)
    today = stream.day.eq(date)
    if (stream.day > date).any() or not (
        stream.loc[today, ["rent", "net"]] == 1
    ).all().all():
        raise ValueError("Index source includes a later or labeled query")
    cols = [*INPUTS, "rent", "net", "end_day", "lot_unit_area"]
    prefix(stream.loc[~today, cols].reset_index(drop=True), model, out, date)
    gc.collect()
    sequential(stream, model, out)


def prefix(f: pd.DataFrame, model: Path, out: Path, date: str) -> None:
    import lightgbm as lgb

    from .history import physical
    from .train import THREADS, predict

    hidden = f.end_day.isna()
    if (
        not np.array_equal(f.rent[hidden], f.net[hidden])
        or (closed(f)[~hidden] >= days(date)).any()
    ):
        raise ValueError("Unreleased responses in source")
    physical_x = physical(f, True)
    ref = predict(
        lgb.Booster(model_file=model / "reference.txt"),
        physical_x,
        np.ones(len(f), bool),
    )
    print("Archiving prior summaries", len(f), flush=True)
    x, spec = rolling(f, ref, date, out)
    x.update(physical_x)
    spec.update(
        date=date,
        rows=len(f),
        max_uid=int(f.uid.max()),
        max_bid=int(f.bid.max()),
        neighbors=save_neighbors(f, x, date, out),
    )
    dump(out / "index.json", spec)
    calibrators(f, x, model, out, THREADS)


def sequential(f: pd.DataFrame, model: Path, out: Path) -> None:
    """Second independent chronological evaluation, including the masked index day."""
    from .blend import mix
    from .evaluate import load
    from .nowcast import arm, predict_file
    from .peers import comparables
    from .train import design
    from .transition import STATIC

    start = "2026-03-01"
    ids = f.day.ge(start).to_numpy()
    sample = f.loc[ids].reset_index(drop=True)
    x = design(f, model, True, False)
    x.update(state_features(f, x))
    recent = {k: v[ids] for k, v in x.items()}
    a = arm(sample, recent, model / "state")
    recent["expected"] = predict_file(model, "pressure", recent) + recent["anchor"]
    for key in STATIC:
        if key not in a:
            a[key] = recent[key]
    x["lot_unit_area"] = number(f, "lot_unit_area")
    for name, val in comparables(f, x, since=days(start)).items():
        recent[name] = val[ids]
    for name in sample:
        if name.startswith(("lot_", "space_")):
            recent[name] = number(sample, name)
    b = arm(sample, recent, model / "complete_peers")
    mix(a, b, load(model / "fit.json")["weight"]).to_parquet(
        out / "sequential.parquet", index=False, compression="zstd"
    )
