"""Allow discounts on sticky nominal offers and check the variance budget."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .contract import Contract
from .contract_fit import accounting, chosen, materialize, net_prediction
from .coupling_fit import assessment, calibrate
from .evaluate import dump, load
from .grid_fit import metrics
from .owner import digest
from .prepare import ROOT, WORK, verify
from .rule_fit import base, locked
from .sorting import check, fit_strength, selected
from .trajectory import paired_interval

HERE = Path(__file__).with_name("results")


def assess(f, cal, grid, rule, spec, params, ref=None):
    c = Contract.make(f, cal, grid, rule, spec)
    table = net_prediction(f, cal, c)
    scores = metrics(f, "net", table)
    summary = dict(
        net=scores,
        conditional=check(f, cal, c, params["sorting"]),
        prices=assessment(f, cal, grid, rule, spec, params),
        contracts=accounting(f, c),
        mean_scale_ratio=float(np.mean(c.scale / f.net_scale.to_numpy())),
    )
    if ref is not None:
        diff = (table.logpmf - ref.logpmf).to_numpy()
        for name, ix in (
            ("all", np.ones(len(f), bool)),
            ("copy", f.rent.eq(f.prev_gross)),
            ("discounted", f.gross.gt(f.net)),
            ("without", f.gross.eq(f.net)),
        ):
            summary["gain_" + name] = paired_interval(diff[ix], f.bid[ix])
    print(
        "score",
        scores["log_per_dollar"],
        "conditional",
        summary["conditional"]["sorted"]["score"],
        flush=True,
    )
    return summary, table


def passes(name, new, old):
    current = new["conditional"]["sorted"]["score"]
    earlier = old["conditional"]["sorted"]["score"]
    return bool(
        (current > earlier if name == "copy" else current >= earlier - 0.001)
        and new["net"]["log_per_dollar"] > old["net"]["log_per_dollar"]
        and new["net"]["mdape"] <= old["net"]["mdape"] + 0.001
    )


def fit(work: Path, root: Path):
    f = materialize(work, root, False)
    released = f[f.end_day + pd.Timedelta(days=7) < "2026-07-01"]
    d = released[released.day < "2026-05-01"].reset_index(drop=True)
    dev = released[released.day >= "2026-05-01"].reset_index(drop=True)
    grid, spec = chosen(work)
    rule = locked(work)
    cal, joint = base(work)
    earlier = selected(work)
    best = "base"
    current = {}
    scores = {}
    scores["base"], ref = assess(dev, cal, grid, rule, spec, earlier)
    controls = earlier
    for name, flag in (("copy", "waive_copy"), ("scale", "adjust_variance")):
        option = {**current, flag: True}
        config = dict(spec, **option)
        law = Contract.make(d, cal, grid, rule, config)
        t = fit_strength(d, cal, law)
        params = calibrate(d, cal, law, joint["offset"], t)
        params["sorting"] = t
        row, table = assess(dev, cal, grid, rule, config, params, ref)
        row.update(
            parameters=params, previous=best, passed=passes(name, row, scores[best])
        )
        if row["passed"]:
            best, controls, ref, current = name, params, table, option
        scores[name] = row
    path = work / "prices" / "behavior.json"
    dump(path, dict(options=current, parameters=controls))
    result = dict(
        selected=best, options=current, validation=scores, sha256=digest(path)
    )
    dump(work / "alignment_fit.json", result)
    return result


def fitted(work: Path):
    path = work / "prices" / "behavior.json"
    verify(path, load(HERE / "alignment_fit.json")["sha256"])
    grid, spec = chosen(work)
    item = load(path)
    return grid, dict(spec, **item["options"]), item["parameters"]


def test(work: Path, root: Path):
    f = materialize(work, root, True)
    grid, spec, params = fitted(work)
    rule = locked(work)
    cal, _ = base(work)
    _, old = chosen(work)
    ref = net_prediction(f, cal, Contract.make(f, cal, grid, rule, old))
    result, _ = assess(f, cal, grid, rule, spec, params, ref)
    dump(work / "alignment_test.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["fit", "test"])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--work", type=Path, default=WORK)
    args = ap.parse_args()
    if args.stage == "fit":
        print(fit(args.work, args.root)["selected"])
    else:
        print(test(args.work, args.root)["net"])
