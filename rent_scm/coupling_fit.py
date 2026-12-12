"""Match gross revisions while preserving opening and effective marginal laws."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

from .contract import Contract
from .contract_fit import chosen, materialize
from .evaluate import dump, load
from .nominal import Coupling, categorical, simulate
from .owner import digest
from .prepare import ROOT, WORK, verify
from .rank import interpolate
from .rule_fit import base, locked
from .sticker import round_price
from .terms import package
from .trajectory import paired_interval

HERE = Path(__file__).with_name("results")


class Moment:
    """Integrate copying, formula and the continuous overlap. Fixed draws on residual ranks."""

    def __init__(
        self,
        f: pd.DataFrame,
        cal: dict,
        contract: Contract,
        offset: float,
        discounted: bool,
        rng,
        sorting: float = 0.0,
    ):
        k = package(f.net.to_numpy(), f.gross.to_numpy())
        ix = np.flatnonzero((k > 0) == discounted)
        ix = rng.choice(ix, min(len(ix), 3000), replace=False)
        self.link = link = Coupling.build(f, cal, contract, ix, k[ix], offset, sorting)
        self.atom = (
            contract.full_atom[ix] / (1 - contract.discount[ix])
            if not discounted
            else contract.eligible_copy[ix]
            * (1 - contract.prob[ix, 0])
            / contract.discount[ix]
        )
        shape = (len(ix), 96)
        self.z, self.v = rng.normal(size=(2, *shape))
        self.r = ndtr(self.z)
        self.style = categorical(contract.law.weights[ix], rng.random(shape))
        u = rng.random(shape)
        self.shared = self.moments(link.shared, link.shared, u, u)
        actual = np.log(f.gross.to_numpy()[ix] / f.rent.to_numpy()[ix])
        self.rate = float((actual == 0).mean())
        self.size = float(np.abs(actual).mean())
        self.n = len(ix)
        self.population = int(((k > 0) == discounted).sum())

    def moments(self, a, g, u, v):
        first = self.link.a.valuation(interpolate(u, a, self.link.opening))
        last = self.link.g.valuation(interpolate(v, g, self.link.gross))
        delta = np.log(round_price(last, self.style) / round_price(first, self.style))
        return np.column_stack(((delta == 0).mean(axis=1), np.abs(delta).mean(axis=1)))

    def solve(self, rho):
        v = ndtr(self.z * rho + np.sqrt(1.0 - rho**2) * self.v)

        def objective(b):
            h = self.link.amount(dict(rho=rho, offsets=[b, b]))
            split = self.link.shared * h[:, None]
            rest = 1.0 - h[:, None]
            outcome = self.moments(
                (self.link.opening - split) / rest,
                (self.link.gross - split) / rest,
                self.r,
                v,
            )
            joint = self.shared * h[:, None] + rest * outcome
            joint *= 1 - self.atom[:, None]
            joint[:, 0] += self.atom
            return joint.mean(axis=0)

        b, bound = solve(lambda t: objective(t)[0] - self.rate, -8.0, 8.0)
        tie, amount = objective(b)
        return dict(
            n=self.n,
            population=self.population,
            offset=b,
            boundary=bound,
            target_same=self.rate,
            simulated_same=float(tie),
            target_move=self.size,
            simulated_move=float(amount),
            avg_capacity=float(self.link.capacity.mean()),
        )


def solve(fn, lo, hi):
    a, b = fn(lo), fn(hi)
    if a * b > 0:
        return (lo if abs(a) < abs(b) else hi), True
    return float(brentq(fn, lo, hi, xtol=2.0e-5)), False


def calibrate(
    f: pd.DataFrame, cal: dict, law: Contract, offset: float, sorting: float = 0.0
) -> dict:
    if not (
        f.day.between("2026-03-01", "2026-04-30")
        & (f.end_day + pd.Timedelta(days=7) < "2026-07-01")
    ).all():
        raise ValueError("Incorrect calibration cohort")
    rng = np.random.default_rng(260422)
    parts = [Moment(f, cal, law, offset, k, rng, sorting) for k in (False, True)]
    results = {}

    def evaluate(rho):
        if rho not in results:
            results[rho] = [g.solve(rho) for g in parts]
        return sum(
            (j["simulated_move"] - j["target_move"]) * j["population"]
            for j in results[rho]
        ) / len(f)

    r, bound = solve(evaluate, 0.0, 0.999)
    evaluate(r)
    return dict(
        rho=r,
        base_offset=offset,
        boundary=bound,
        diagnostics=results[r],
        offsets=[piece["offset"] for piece in results[r]],
        iterations=len(results),
    )


def summary(a, g, n):
    def deltas(final):
        z = np.log(final / a)
        return dict(
            unchanged=(z == 0).mean(axis=1),
            down=(z < 0).mean(axis=1),
            up=(z > 0).mean(axis=1),
            magnitude=np.abs(z).mean(axis=1),
        )

    return dict(gross=deltas(g), net=deltas(n))


def assessment(f, cal, grid, rule, spec, params):
    rng = np.random.default_rng(701214)
    d = f.iloc[rng.choice(len(f), size=min(3000, len(f)), replace=False)].reset_index(
        drop=True
    )
    draws = 192
    blocks = []
    for begin in range(0, len(d), 250):
        b = d.iloc[begin : begin + 250].reset_index(drop=True)
        law = Contract.make(b, cal, grid, rule, spec)
        blocks.append(simulate(b, cal, law, params, draws, rng)[:3])
    observed = summary(*(d[k].to_numpy()[:, None] for k in ("rent", "gross", "net")))
    a, g, n = (np.vstack(part) for part in zip(*blocks, strict=True))
    simulated = summary(a, g, n)
    results = dict(n=len(d), draws=draws)
    for key, actual in observed.items():
        record = results[key] = {}
        for k, v in actual.items():
            est = simulated[key][k]
            record[k] = dict(
                observed=float(v.mean()),
                simulated=float(est.mean()),
                difference=paired_interval(est - v, d.bid),
            )
            if k == "unchanged":
                record[k]["brier"] = float(np.mean((est - v) ** 2))
                record[k]["constant_brier"] = float(v.var())
    return results


def fit(work: Path, root: Path) -> dict:
    f = materialize(work, root, False)
    released = f[f.end_day + pd.Timedelta(days=7) < "2026-07-01"]
    d = released[released.day < "2026-05-01"].reset_index(drop=True)
    dev = released[released.day >= "2026-05-01"].reset_index(drop=True)
    grid, spec = chosen(work)
    rule = locked(work)
    cal, joint = base(work)
    c = Contract.make(d, cal, grid, rule, spec)
    params = calibrate(d, cal, c, joint["offset"])
    path = work / "prices" / "coupling.json"
    dump(path, params)
    results = dict(
        n=len(d),
        parameters=params,
        sha256=digest(path),
        validation=assessment(dev, cal, grid, rule, spec, params),
    )
    dump(work / "coupling_fit.json", results)
    return results


def frozen(work: Path) -> dict:
    path = work / "prices" / "coupling.json"
    verify(path, load(HERE / "coupling_fit.json")["sha256"])
    return load(path)


def test(work: Path, root: Path) -> dict:
    grid, spec = chosen(work)
    rule = locked(work)
    cal, _ = base(work)
    f = materialize(work, root, True)
    results = assessment(f, cal, grid, rule, spec, frozen(work))
    dump(work / "coupling_test.json", results)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["fit", "test"])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--work", type=Path, default=WORK)
    args = ap.parse_args()
    if args.stage == "fit":
        print(fit(args.work, args.root)["parameters"])
    else:
        print(test(args.work, args.root)["net"])
