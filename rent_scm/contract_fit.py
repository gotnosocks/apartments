"""Pre-ad scoring of a nominal-price mechanism with campaign terms integrated out."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import ending, owner, prior, terms
from .contract import Contract, amounts
from .evaluate import dump, load
from .grid_fit import TARGETS, forecast, frozen, metrics, panels
from .index import DATE
from .prepare import ROOT, WORK, verify
from .rule_fit import base, locked
from .sticker import Law, as_weights, likelihood
from .trajectory import paired_interval

HERE = Path(__file__).with_name("results")


def materialize(work: Path, root: Path, test: bool) -> pd.DataFrame:
    f = prior.sample(work, test)
    return terms.attach(work, ending.append(work, f), root)


def gross_style(
    data: dict, cal: dict, grid: dict, rule: dict, contract: dict
) -> tuple[dict, dict]:
    designs, priors, posteriors = [], [], []
    for key, f in data.items():
        w = as_weights(f, grid, cal)[0]
        if key == "rent":
            law = Law.make(f, cal, grid, rule)
            l = likelihood(f, cal, "rent")
            norm = law.pmf(f.rent.to_numpy(), l)
        else:
            current = Contract.make(f, cal, grid, rule, contract)
            law = current.law
            l = current.gross_likelihood(f, cal)
            # Conditioning on a discount precludes both special, full-price rules.
            no = (f.gross == f.net).to_numpy()
            atom = ((law.points == f.gross.to_numpy()[:, None]) * law.atom).sum(axis=1)
            normal = (l * law.weights).sum(axis=1)
            norm = normal + np.where(no, atom / current.prob[:, 0], 0.0)
        designs.append(ending.design(f, "building"))
        priors.append(w)
        posteriors.append(law.weights * l / norm[:, None])
    theta, diagnostic = owner.tilt(
        np.vstack(designs), np.vstack(priors), np.vstack(posteriors)
    )
    return dict(mode="building", theta=theta.tolist()), diagnostic


def accounting(f: pd.DataFrame, dist: Contract) -> dict:
    d = f.net < f.gross
    observed = f[d]
    exact = (
        observed.gross
        * (observed.lease_term - observed.months_free)
        / observed.lease_term
    )
    error = (exact - observed.net).abs()
    if not np.isfinite(error).all() or error.max() > 0.005001:
        raise ValueError("The pipeline effective price cannot be recovered")
    k = terms.package(f.net.to_numpy(), f.gross.to_numpy())
    modeled = terms.effective(f.gross.to_numpy(), k)
    y = d.to_numpy(dtype=float)
    p = dist.discount
    losses = (y - p) ** 2
    logloss = -(y * np.log(p) + (1 - y) * np.log1p(-p))
    conditional = dist.prob[d, 1:] / (1 - dist.prob[d, 0, None])
    rank = conditional[np.arange(len(observed)), k[d] - 1]
    bins = []
    for ix in np.array_split(np.argsort(p), 10):
        bins.append(
            dict(n=len(ix), predicted=float(p[ix].mean()), observed=float(y[ix].mean()))
        )
    return dict(
        n=len(f),
        discounted=int(d.sum()),
        inactive_terms=int(((~d) & (f.months_free > 0)).sum()),
        predicted=float(p.mean()),
        observed=float(y.mean()),
        brier=float(losses.mean()),
        log_loss=float(logloss.mean()),
        base_brier=float(y.var()),
        package_logloss=float(-np.log(rank).mean()),
        accounting_max_error=float(error.max()),
        recovered_fraction=float((np.abs(modeled[d] - observed.net) < 0.005001).mean()),
        cal=bins,
    )


def net_prediction(f: pd.DataFrame, cal: dict, contract: Contract) -> pd.DataFrame:
    q = contract.net_quantiles(f, cal)
    p = contract.net_likelihood(f, cal)
    if not ((p > 0) & (p <= 1)).all() or not (np.diff(q, axis=1) >= 0).all():
        raise ValueError("Invalid price law")
    return pd.DataFrame(q, index=f.index, columns=["lo80", "mid", "hi80"]).assign(
        logpmf=np.log(p)
    )


def evaluate(
    data: dict,
    cal: dict,
    rule: dict,
    grid: dict,
    params: dict,
    style: dict | None,
    original: dict | None = None,
) -> tuple[dict, dict]:
    if style is not None:
        grid = dict(grid, tilt=style)
    result = {}
    tables = {}
    for key in TARGETS:
        f = data[key]
        if original is not None and key == "rent" and style is None:
            t = original[key]
        elif original is None or key == "rent":
            t = forecast(f, cal, key, grid, rule, likelihood(f, cal, key))
        else:
            c = Contract.make(f, cal, grid, rule, params)
            t = net_prediction(f, cal, c)
        tables[key] = t
        result[key] = metrics(f, key, t)
        if original is not None:
            gain = (t.logpmf - original[key].logpmf).to_numpy()
            result[key]["gain"] = paired_interval(gain, f.bid)
            if key == "net":
                for group, mask in (
                    ("full", f.net == f.gross),
                    ("discounted", f.net < f.gross),
                    ("eligible", f.annual),
                ):
                    result[key][group] = dict(
                        n=int(mask.sum()),
                        gain=paired_interval(gain[mask], f.bid[mask]),
                        metrics=metrics(f[mask], key, t[mask]),
                    )
    print(
        [(key, result[key]["mdape"], result[key]["log_per_dollar"]) for key in TARGETS],
        flush=True,
    )
    return result, tables


def wins(candidate: dict, previous: dict) -> bool:
    return (
        candidate["net"]["log_per_dollar"] > previous["net"]["log_per_dollar"]
        and candidate["rent"]["log_per_dollar"] >= previous["rent"]["log_per_dollar"]
        and all(candidate[k]["mdape"] <= previous[k]["mdape"] + 0.001 for k in TARGETS)
    )


def fit(work: Path, root: Path) -> dict:
    f = materialize(work, root, False)
    cal, _ = base(work)
    rule, grid = locked(work), owner.model(work)
    mask = f.day.lt("2026-05-01")
    train = panels(f[mask].reset_index(drop=True), "2026-05-27")
    validation = panels(f[~mask].reset_index(drop=True), "2026-07-01")
    params = terms.fit(train["net"])
    market = Contract.make(train["net"], cal, grid, rule, params)
    shift = amounts(train["net"], cal, market.prob)
    results = {}
    results["base"], ref = evaluate(validation, cal, rule, grid, {}, None)
    best = "base"
    options = {"base": None}
    for label, value in (
        ("terms", params),
        ("location", dict(params, slopes=shift["slopes"])),
    ):
        options[label] = value
        results[label], _ = evaluate(validation, cal, rule, grid, value, None, ref)
        if wins(results[label], results[best]):
            best = label
    current = options[best] or params
    updated, tilt = gross_style(train, cal, frozen(work), rule, current)
    options["refit"] = dict(current, tilt=updated)
    results["refit"], _ = evaluate(validation, cal, rule, grid, current, updated, ref)
    if wins(results["refit"], results[best]):
        best = "refit"
    chosen = options[best]
    path = work / "prices" / "package.json"
    dump(path, dict(active=chosen is not None, spec=chosen or params))
    dev = validation["net"]
    stats = accounting(dev, Contract.make(dev, cal, grid, rule, chosen or params))
    obj = dict(
        selected=best,
        validation=results,
        accounting=stats,
        propensity={k: params[k] for k in ("n", "training_rate", "iterations", "gap")},
        location=shift,
        refit=tilt,
        sha256=owner.digest(path),
        snapshot=owner.digest(terms.snapshot(work, DATE)),
    )
    dump(work / "contract_fit.json", obj)
    return obj


def chosen(work: Path) -> tuple[dict, dict]:
    path = work / "prices" / "package.json"
    verify(path, load(HERE / "contract_fit.json")["sha256"])
    obj = load(path)
    if not obj["active"]:
        raise ValueError("Contract model did not pass the development gate")
    grid = owner.model(work)
    spec = obj["spec"]
    if spec.get("tilt"):
        grid = dict(grid, tilt=spec["tilt"])
    return grid, spec


def test(work: Path, root: Path) -> dict:
    grid, spec = chosen(work)
    f = materialize(work, root, True)
    cal, _ = base(work)
    rule = locked(work)
    data = panels(f, None)
    old, ref = evaluate(data, cal, rule, owner.model(work), {}, None)
    result, tables = evaluate(data, cal, rule, grid, spec, spec.get("tilt"), ref)
    c = Contract.make(f, cal, grid, rule, spec)
    stats = accounting(f, c)
    path = work / "prices" / "replay_contracts.parquet"
    f[["listing_id", *terms.COLS]].to_parquet(path, index=False, compression="zstd")
    out = dict(
        base=old,
        selected=result,
        accounting=stats,
        tails=owner.tails(
            work,
            f.drop(columns="gross"),
            {k: dict(base=ref[k], selected=tables[k]) for k in TARGETS},
        ),
        replay=owner.digest(path),
    )
    dump(work / "contract_test.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["fit", "test"])
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    if args.stage == "fit":
        print(fit(args.work, args.root)["selected"])
    else:
        print(test(args.work, args.root)["selected"]["net"])
