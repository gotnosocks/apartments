"""Do ads offering concessions open higher in the predicted range?"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .contract import Contract
from .contract_fit import chosen, materialize
from .coupling_fit import assessment, calibrate, frozen
from .evaluate import dump, load
from .formula import cdf
from .nominal import Margins
from .owner import digest
from .prepare import ROOT, WORK, verify
from .rank import Rank
from .rule_fit import base, locked
from .sticker import FIRST, STEP, grid_probability, strata
from .trajectory import paired_interval

HERE = Path(__file__).with_name("results")


def boundaries(q, m, s, y, rank):
    """Conditional CDF intervals for all compatible price styles."""
    marginal = grid_probability(q, m, s, y)
    lo = np.where(y[:, None] == FIRST, 0.0, np.maximum(y[:, None] - STEP / 2, 0.0))
    hi = y[:, None] + STEP / 2
    with np.errstate(divide="ignore"):
        u = cdf(q, (np.log(lo) - m[:, None]) / s[:, None])
        v = cdf(q, (np.log(hi) - m[:, None]) / s[:, None])
    if rank is None:
        return u, marginal
    bottom = rank.forward(u)
    mass = np.where(marginal > 0.0, rank.forward(v) - bottom, 0.0)
    # Outside the internal rank knots, the map is linear. Avoid cancelling
    # nearly equal cumulative probabilities for rare high-dollar draws.
    for i in (0, -2):
        a, b = rank.population[:, i, None], rank.population[:, i + 1, None]
        fraction = (
            rank.conditional[:, i + 1, None] - rank.conditional[:, i, None]
        ) / np.maximum(1e-30, b - a)
        mass = np.where((u >= a) & (v <= b) & (b > a), marginal * fraction, mass)
    return bottom, mass


def posterior(f: pd.DataFrame, cal: dict, c: Contract) -> tuple[np.ndarray, np.ndarray]:
    """Pr(discount | opening) at both extremes of the conditional rank model."""
    gross = Margins.build(f, cal, "net", c.gross_mu[:, 0])
    observed = f.rent.to_numpy(dtype=float)
    base = np.empty(len(f))
    full_price = np.empty(len(f))
    for ix, q, m, s in strata(f, cal, "rent"):
        rank = Rank.build(
            c.prob[ix],
            c.gross_mu[ix],
            c.scale[ix],
            gross.idx[ix],
            gross.knots,
            np.zeros(len(ix), dtype=int),
            1.0,
        )
        base[ix] = (grid_probability(q, m, s, observed[ix]) * c.law.weights[ix]).sum(
            axis=1
        )
        full_price[ix] = (
            boundaries(q, m, s, observed[ix], rank)[1] * c.law.weights[ix]
        ).sum(axis=1)
    atom = ((c.law.points == observed[:, None]) * c.law.atom).sum(axis=1)
    denominator = atom + base
    eligible = c.eligible_copy * (c.law.points[:, 0] == observed)
    a = (base + eligible) * (1.0 - c.prob[:, 0]) / denominator
    b = (
        base - full_price * c.prob[:, 0] + eligible * (1.0 - c.prob[:, 0])
    ) / denominator
    if not np.all(np.isfinite(b) & (b >= -1.0e-6) & (b <= 1.0 + 1.0e-6)):
        raise ArithmeticError("Conditional discount probability escaped its support")
    return a, b.clip(0.0, 1.0)


def score(y, p):
    p = p.clip(1e-12, 1.0 - 1e-12)
    return np.where(y, np.log(p), np.log1p(-p))


def fit_strength(f, cal, c):
    if not (
        f.day.between("2026-03-01", "2026-04-30")
        & (f.end_day + pd.Timedelta(days=7) < "2026-07-01")
    ).all():
        raise ValueError("Train only on the registered cohort")
    y = (f.net < f.gross).to_numpy()
    a, b = posterior(f, cal, c)

    def loss(t):
        return -score(y, (1 - t) * a + t * b).mean()

    optimum = minimize_scalar(
        loss, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-10}
    )
    if not optimum.success:
        raise ArithmeticError("Could not determine degree of sorting")
    return float(min([0.0, 1.0, optimum.x], key=loss))


def check(f, cal, c, strength):
    y = (f.net < f.gross).to_numpy()
    a, b = posterior(f, cal, c)
    p = (1.0 - strength) * a + strength * b
    result = {}
    for name, u in (("prior", c.discount), ("independent", a), ("sorted", p)):
        result[name] = dict(
            n=len(f),
            mean=float(u.mean()),
            actual=float(y.mean()),
            brier=float(((y - u) ** 2).mean()),
            score=float(score(y, u).mean()),
        )
    result["gain"] = paired_interval(score(y, p) - score(y, a), f.bid)
    return result


def fit(work: Path, root: Path) -> dict:
    f = materialize(work, root, False)
    released = f[f.end_day + pd.Timedelta(days=7) < "2026-07-01"]
    d = released[released.day < "2026-05-01"].reset_index(drop=True)
    dev = released[released.day >= "2026-05-01"].reset_index(drop=True)
    grid, spec = chosen(work)
    rule = locked(work)
    cal, joint = base(work)
    c = Contract.make(d, cal, grid, rule, spec)
    strength = fit_strength(d, cal, c)
    print("Package sorting", strength, flush=True)
    current = calibrate(d, cal, c, joint["offset"], strength)
    current["sorting"] = strength
    before = load(HERE / "coupling_fit.json")
    val = assessment(dev, cal, grid, rule, spec, current)
    discounts = check(dev, cal, Contract.make(dev, cal, grid, rule, spec), strength)

    def error(params):
        d = params["diagnostics"][1]
        return abs(d["target_move"] - d["simulated_move"])

    def mismatch(result):
        return abs(result["gross"]["magnitude"]["difference"]["mean"])

    ok = bool(
        discounts["gain"]["mean"] > 0.0
        and error(current) < error(before["parameters"])
        and mismatch(val) <= mismatch(before["validation"]) + 0.001
    )
    path = work / "prices" / "association.json"
    dump(path, current if ok else frozen(work))
    out = dict(
        selected=ok,
        sorting=strength,
        params=current,
        conditional=discounts,
        validation=val,
        sha256=digest(path),
    )
    dump(work / "sorting_fit.json", out)
    return out


def selected(work: Path) -> dict:
    path = work / "prices" / "association.json"
    verify(path, load(HERE / "sorting_fit.json")["sha256"])
    return load(path)


def test(work: Path, root: Path) -> dict:
    f = materialize(work, root, True)
    grid, spec = chosen(work)
    rule = locked(work)
    cal, _ = base(work)
    p = selected(work)
    old = assessment(f, cal, grid, rule, spec, frozen(work))
    dump(work / "coupling_test.json", old)
    result = dict(
        original=old,
        selected=assessment(f, cal, grid, rule, spec, p),
        conditional=check(
            f, cal, Contract.make(f, cal, grid, rule, spec), p.get("sorting", 0.0)
        ),
    )
    dump(work / "sorting_test.json", result)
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
