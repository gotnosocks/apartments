"""Calibrate the nominal gross margin and compare coherent forecasts after opening."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import alignment
from .condition import Evidence
from .contract import Contract
from .contract_fit import materialize
from .coupling_fit import calibrate
from .evaluate import dump, load
from .owner import digest
from .prepare import ROOT, WORK, verify
from .projection import crps
from .rule_fit import base, locked
from .sorting import fit_strength
from .trajectory import paired_interval

HERE = Path(__file__).with_name("results")


def conditional(f, cal, grid, rule, spec, params, stage):
    # The earlier response comparison ends on May 26 to allow full first-month histories.
    if stage == "dev":
        f = f[f.day.lt("2026-05-27")]
    reference = load(HERE / ("mixture_" + stage + ".json"))
    shape = reference["n"]
    n = reference["population"]
    if n != len(f):
        raise ValueError("Mismatched after-opening population")
    pos = np.random.default_rng(51103).choice(n, shape, replace=False)
    d = (
        f.sort_values(["day", "listing_id"], ignore_index=True)
        .iloc[pos]
        .reset_index(drop=True)
    )
    y = d.net.to_numpy()
    opening = d.rent.to_numpy()
    rng = np.random.default_rng(523041)
    draws = 192
    predictions = []
    for i in range(0, len(d), 100):
        b = d.iloc[i : i + 100].reset_index(drop=True)
        c = Contract.make(b, cal, grid, rule, spec)
        observed = b.rent.to_numpy(dtype=float)
        e = Evidence.build(b, cal, c, params, observed)
        predictions.append(e.draw(c, params, draws, rng).net)
    samples = np.vstack(predictions)
    q = np.quantile(samples, (0.1, 0.5, 0.9), axis=1, method="inverted_cdf")
    ties = (samples == opening[:, None]).mean(axis=1)
    fair_brier = (ties - (y == opening)) ** 2 - ties * (1 - ties) / (draws - 1)
    observed = float((y == opening).mean())
    if observed != reference["observed"]:
        raise ValueError("Known opening comparison is misaligned")
    return dict(
        n=len(d),
        draws=draws,
        observed_equal=observed,
        predicted_equal=float(ties.mean()),
        brier=float(fair_brier.mean()),
        coverage80=float(((q[0] <= y) & (y <= q[2])).mean()),
        mae=float(np.abs(q[1] - y).mean()),
        width80=float(np.median(q[2] - q[0])),
        log_crps=float(crps(np.log(samples), np.log(y)).mean()),
        dynamic=reference["reweighted"],
    )


def strengths(d, cal, grid, rule, spec):
    scores = []
    for value in np.arange(9) / 10:
        c = Contract.make(d, cal, grid, rule, dict(spec, gross_pull=float(value)))
        gross = float(np.log(c.gross_marginal(d, cal)).mean())
        net = float(np.log(c.net_likelihood(d, cal)).mean())
        scores.append(dict(pull=float(value), gross=gross, net=net))
        print(value, gross, net, flush=True)
    best = max(
        (r for r in scores if r["net"] >= scores[0]["net"] - 0.002),
        key=lambda r: r["gross"],
    )
    return best["pull"], scores


def compare(f, cal, grid, rule, spec, current):
    before = Contract.make(f, cal, grid, rule, spec)
    after = Contract.make(f, cal, grid, rule, current)
    logs = np.log(before.gross_marginal(f, cal))
    latest = np.log(after.gross_marginal(f, cal))
    return dict(
        previous=float(logs.mean()),
        updated=float(latest.mean()),
        gain=paired_interval(latest - logs, f.bid),
    )


def fit(work: Path, root: Path):
    f = materialize(work, root, False)
    released = f[f.end_day + pd.Timedelta(days=7) < "2026-07-01"]
    d = released[released.day < "2026-05-01"].reset_index(drop=True)
    dev = released[released.day >= "2026-05-01"].reset_index(drop=True)
    grid, spec, old = alignment.fitted(work)
    rule = locked(work)
    cal, joint = base(work)
    value, scores = strengths(d, cal, grid, rule, spec)
    trial = dict(spec, gross_pull=value)
    law = Contract.make(d, cal, grid, rule, trial)
    strength = fit_strength(d, cal, law)
    params = calibrate(d, cal, law, joint["offset"], strength)
    params["sorting"] = strength
    gross = compare(dev, cal, grid, rule, spec, trial)
    validation, _ = alignment.assess(dev, cal, grid, rule, trial, params)
    ref = load(HERE / "alignment_fit.json")
    baseline = ref["validation"][ref["selected"]]

    def error(v):
        return abs(v["prices"]["gross"]["magnitude"]["difference"]["mean"])

    ok = bool(
        gross["gain"]["mean"] > 0
        and validation["net"]["log_per_dollar"]
        >= baseline["net"]["log_per_dollar"] - 0.002
        and validation["net"]["mdape"] <= baseline["net"]["mdape"] + 0.001
        and error(validation) < error(baseline)
    )
    path = work / "prices" / "gross.json"
    dump(path, dict(gross_pull=value if ok else 0.0, parameters=params if ok else old))
    post = conditional(
        dev, cal, grid, rule, trial if ok else spec, params if ok else old, "dev"
    )
    result = dict(
        selected=ok,
        candidate=value,
        parameters=params,
        curves=scores,
        gross=gross,
        validation=validation,
        conditional=post,
        sha256=digest(path),
    )
    dump(work / "gross_fit.json", result)
    return result


def fitted(work: Path):
    grid, spec, _ = alignment.fitted(work)
    path = work / "prices" / "gross.json"
    verify(path, load(HERE / "gross_fit.json")["sha256"])
    saved = load(path)
    return grid, dict(spec, gross_pull=saved["gross_pull"]), saved["parameters"]


def test(work: Path, root: Path):
    f = materialize(work, root, True)
    grid, spec, params = fitted(work)
    rule = locked(work)
    cal, _ = base(work)
    _, original, _ = alignment.fitted(work)
    gross = compare(f, cal, grid, rule, original, spec)
    before = f[f.day < "2026-11-01"].reset_index(drop=True)
    post = conditional(before, cal, grid, rule, spec, params, "test")
    test, _ = alignment.assess(f, cal, grid, rule, spec, params)
    result = dict(gross=gross, test=test, conditional=post)
    dump(work / "gross_test.json", result)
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
        print(test(args.work, args.root)["conditional"])
