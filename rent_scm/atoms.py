"""Exact point mass at the opening, integrating first-day status and all five weekly exit paths."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .entry import design as initial
from .evaluate import dump, load
from .joint import common
from .lifecycle import Lifecycle
from .prepare import WORK
from .terminal import design
from .trajectory import paired_interval
from .transition import design_rows


def stationary(f: pd.DataFrame, opening: np.ndarray, law: Lifecycle) -> pd.DataFrame:
    """Integrate all no-change paths. Exact cancellation of nonzero continuous draws is null."""
    n = len(f)
    h = initial(f, opening)
    active = law.entry.prob("active", h)[:, 1]
    entry = h.assign(entered=np.float32(1))
    first = active * law.entry.prob("revision", entry)[:, 1]
    other = h.assign(entered=np.float32(0))
    direct = (1 - active) * law.entry.prob("revision", other)[:, 1]
    direct_net = (
        direct * law.entry.prob("discount", other.assign(revision=np.float32(0)))[:, 0]
    )
    signal = np.log(opening) - f.expected.to_numpy()
    alive = first.copy()
    paths = []
    z = np.zeros(n)
    for j in range(4):
        k = design_rows(f, np.arange(n), j, z, z, z, signal)
        exit_p = law.weekly.prob("exit", k)

        def move(e):
            return law.weekly.prob("move", k.assign(exit=np.float32(e)))[:, 0]

        paths.append(alive * exit_p[:, 1] * move(1))
        alive = alive * exit_p[:, 0] * move(0)
    paths.append(alive)
    gross = direct.copy()
    net = direct_net.copy()
    stay_by_exit = {}
    price = np.repeat(opening[:, None], 4, axis=1)
    for j, mass in enumerate(paths):
        left = np.tile(np.arange(4) >= j, (n, 1))
        g = design(f.assign(p0=opening), price, left)
        still = mass * law.endpoint.prob("revision", g)[:, 1]
        final = (
            still
            * law.endpoint.prob("discount", g.assign(revision=np.float32(0)))[:, 0]
        )
        gross += still
        net += final
        stay_by_exit[f"branch_{j + 1 if j < 4 else 'remaining'}"] = final
    d = pd.DataFrame(
        dict(
            entered=active,
            first=first + direct,
            stopped=sum(paths) + direct,
            gross=gross,
            net=net,
            branch_direct=direct_net,
            **stay_by_exit,
        )
    )
    if (
        (d.to_numpy() < 0).any()
        or (d.to_numpy() > 1).any()
        or not np.isfinite(d).all().all()
    ):
        raise ValueError("Invalid atom probability")
    np.testing.assert_allclose(d.filter(like="branch_").sum(axis=1), d.net)
    assert (np.diff(d[["first", "stopped", "gross", "net"]], axis=1) <= 1.0e-12).all()
    return d


def observed(f: pd.DataFrame) -> pd.DataFrame:
    active = f.p0.notna()
    direct = ~active & f.gross.eq(f.rent)
    first = direct | (active & f.p0.eq(f.rent))
    flat = f[["p7", "p14", "p21", "p28"]].eq(f.rent, axis=0).all(axis=1)
    stopped = direct | (first & flat)
    gross = stopped & f.gross.eq(f.rent)
    net = gross & f.net.eq(f.rent)
    stay = f.net.eq(f.rent)
    return pd.DataFrame(
        dict(
            entered=active,
            first=first,
            stopped=stopped,
            gross=gross,
            net=net,
            stay=stay,
            reversal=stay & ~net,
        )
    )


def static_stay(d: pd.DataFrame, cal: dict, joint: dict) -> pd.DataFrame:
    """Conditional probability of the common atom given the actual opening."""
    panels = []
    for k in range(0, len(d), 4096):
        f = d.iloc[k : k + 4096]
        edges, a, _, h, stay, _ = common(f, cal, joint["offset"])
        idx = (edges[:, 1:] <= np.log(f.rent.to_numpy(dtype=float))[:, None]).sum(
            axis=1
        )
        idx = np.minimum(idx, a.shape[1] - 1)
        ix = (np.arange(len(f)), idx)
        p = h[ix] / np.maximum(1e-15, a[ix])
        panels.append(pd.DataFrame(dict(static=p, prior=stay)))
    return pd.concat(panels, ignore_index=True)


def stats(prob: np.ndarray, y: np.ndarray) -> dict:
    a = prob.clip(1e-12, 1 - 1e-12)
    return dict(
        predicted=float(prob.mean()),
        observed=float(y.mean()),
        brier=float(np.mean((prob - y) ** 2)),
        log_score=float(np.where(y, np.log(a), np.log1p(-a)).mean()),
    )


def run(work: Path) -> dict:
    f = pd.read_parquet(work / "entry" / "predictions.parquet")
    law = Lifecycle.load(work)
    p = stationary(f, f.rent.to_numpy(dtype=float), law)
    actual = observed(f)
    compare = static_stay(
        f,
        load(work / "blend" / "calibration.json"),
        load(work / "blend" / "joint.json"),
    )
    y = actual.stay.to_numpy(dtype=float)

    def summary(idx):
        return dict(
            n=int(idx.sum()),
            unchanged=stats(p.net.to_numpy()[idx], y[idx]),
            reversal=float(actual.reversal[idx].mean()),
        )

    curves = {}
    for key, labels in dict(
        borough=f.boro,
        month=f.day.dt.month,
        repeat=f.gap.notna(),
        building=f.property_n3650.gt(0),
        pressure=pd.qcut(np.log(f.rent) - f.expected, 5, labels=False),
        risk=pd.qcut(p.net, 5, labels=False),
        recorded_exit=f.end_day.notna(),
    ).items():
        curves[key] = {
            str(k): summary(labels.eq(k).to_numpy()) for k in sorted(labels.unique())
        }
    ix = np.random.default_rng(51103).choice(len(f), 3000, replace=False)
    brier = (p.net - y) ** 2
    report = dict(
        n=len(f),
        stages={
            k: stats(p[k].to_numpy(), actual[k].to_numpy(dtype=float))
            for k in ("entered", "first", "stopped", "gross", "net")
        },
        unconditional=stats(compare.prior.to_numpy(), y),
        static=stats(compare.static.to_numpy(), y),
        dynamic=stats(p.net.to_numpy(), y),
        shortfall=paired_interval(y - p.net.to_numpy(), f.bid),
        gain={
            key: paired_interval(((compare[key] - y) ** 2 - brier).to_numpy(), f.bid)
            for key in compare
        },
        predicted_by_exit=p.filter(like="branch_").mean().to_dict(),
        sample_exact=float(p.net.iloc[ix].mean()),
        sample_observed=float(y[ix].mean()),
        sample_simulated=load(work / "entry" / "chain_test.json")["conditional"][
            "dynamic"
        ]["p_stay"],
        reversals=int(actual.reversal.sum()),
        by_group=curves,
    )
    dump(work / "atoms.json", report)
    pd.concat([f[["listing_id"]], p.add_prefix("mass_"), compare], axis=1).to_parquet(
        work / "atoms.parquet", index=False
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    print(run(parser.parse_args().work)["dynamic"])
