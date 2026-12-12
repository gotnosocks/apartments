"""Learn one regularized update of the probabilities of conventional price endings."""

import argparse
import hashlib
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax

from .ending import COLS, append, design, snapshot
from .evaluate import dump, load
from .grid_fit import TARGETS, compare, forecast, frozen, metrics, movement, panels
from .index import DATE
from .prepare import WORK, verify
from .prior import sample
from .rule_fit import base, locked
from .sticker import Law, as_weights, likelihood
from .trajectory import paired_interval

HERE = Path(__file__).with_name("results")


def tilt(x: np.ndarray, w: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    """Concave penalized complete-data objective using fractional responsibilities."""
    if (
        w.shape != y.shape
        or len(w) != len(x)
        or (w <= 0).any()
        or (y < 0).any()
        or (y.sum(axis=1) > 1 + 1e-9).any()
    ):
        raise ValueError("Need positive grid weights and valid posterior memberships")
    penalty = 20.0
    prior = np.log(w)
    total = y.sum(axis=1, keepdims=True)

    def objective(v):
        b = v.reshape((x.shape[1], w.shape[1]))
        logp = log_softmax(prior + x @ b, axis=1)
        loss = -(y * logp).sum() + 0.5 * penalty * (v @ v)
        score = x.T @ (np.exp(logp) * total - y)
        return loss, score.ravel() + penalty * v

    start = np.zeros(x.shape[1] * w.shape[1])
    fit = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 5e-15, "gtol": 1e-6, "maxiter": 1000, "maxcor": 24},
    )
    # The penalty lower bounds the curvature everywhere.
    gap = float((fit.jac @ fit.jac) / (2 * penalty * len(x)))
    gain = float((objective(start)[0] - fit.fun) / len(x))
    if not fit.success or gap > 1e-8 or gain < -1e-10:
        raise ArithmeticError(f"Insufficient softmax convergence {gap} {fit.message}")
    return fit.x.reshape((x.shape[1], w.shape[1])), dict(
        n=len(x),
        steps=int(fit.nit),
        loss=float(fit.fun),
        lower_bound_gain=gain,
        gap_per_row=gap,
        penalty=penalty,
    )


def train(data: dict, cal: dict, model: dict, rule: dict) -> tuple[dict, dict]:
    inputs, targets, weights = [], [], []
    for k, f in data.items():
        law = Law.make(f, cal, model, rule)
        L = likelihood(f, cal, k)
        denom = law.pmf(f[k].to_numpy(), L)
        targets.append(law.weights * L / denom[:, None])
        weights.append(as_weights(f, model, cal)[0])
        inputs.append(f)
    x = pd.concat(inputs, ignore_index=True)
    w, y = np.vstack(weights), np.vstack(targets)
    params, details = {}, {}
    for mode in ("context", "building"):
        theta, details[mode] = tilt(design(x, mode), w, y)
        params[mode] = dict(mode=mode, theta=theta.tolist())
    return params, details


def score(
    data: dict, cal: dict, model: dict, rule: dict, arms: dict
) -> tuple[dict, dict]:
    results, tables = {}, {}
    for key, g in data.items():
        components = likelihood(g, cal, key)
        preds = tables[key] = {}
        for label, tilt in arms.items():
            current = dict(model, tilt=tilt)
            t = preds[label] = forecast(g, cal, key, current, rule, components)
            results.setdefault(label, {})[key] = metrics(g, key, t)
            if label != "base":
                for other in ["base", "context"]:
                    if other == label or other not in preds:
                        continue
                    diff = t.logpmf - preds[other].logpmf
                    results[label][key]["vs_" + other] = paired_interval(
                        diff.to_numpy(), g.bid
                    )
        print(
            key, [(k, round(t.logpmf.mean(), 6)) for k, t in preds.items()], flush=True
        )
    return results, tables


def digest(path: Path) -> str:
    with path.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def fit(work: Path) -> dict:
    grid, rule = frozen(work), locked(work)
    cal, joint = base(work)
    f = append(work, sample(work, False))
    first = f.day.lt("2026-05-01")
    params, diagnostics = train(
        panels(f[first].reset_index(drop=True), "2026-05-27"), cal, grid, rule
    )
    dev = panels(f[~first].reset_index(drop=True), "2026-07-01")
    variants = dict(base=None, **params)
    results, _ = score(dev, cal, grid, rule, variants)
    best = "base"
    for name in params:
        if compare(results[name], results[best]):
            best = name
    path = work / "prices" / "tilt.json"
    dump(path, dict(tilt=variants[best]))
    active = dict(grid, tilt=variants[best])
    obj = dict(
        selected=best,
        diagnostics=diagnostics,
        validation=results,
        movement=movement(dev["net"], active, rule, cal, joint),
        sha256=digest(path),
        snapshot=digest(snapshot(work, DATE)),
    )
    dump(work / "ending_fit.json", obj)
    return obj


def model(work: Path) -> dict:
    spec = load(HERE / "ending_fit.json")
    path = work / "prices" / "tilt.json"
    verify(path, spec["sha256"])
    return dict(frozen(work), **load(path))


def tails(work: Path, f: pd.DataFrame, tables: dict) -> dict:
    with duckdb.connect(config={"threads": 1, "memory_limit": "420MB"}) as db:
        db.read_parquet(str(work / "panel.parquet")).create_view("p")
        db.register("ids", f[["listing_id"]])
        extra = db.sql(
            """select p.listing_id, gross,regulated,sublet,reno,described from p semi join ids using(listing_id)"""
        ).df()
    d = f.merge(extra, on="listing_id", validate="1:1")
    if not d.listing_id.equals(f.listing_id):
        raise ValueError("Misaligned diagnostics")
    ans = {}
    for k in TARGETS:
        p = tables[k]["selected"]
        g = tables[k]["base"]
        yc = d[k].to_numpy(dtype=float)
        gain = p.logpmf - g.logpmf
        count = d[COLS].sum(axis=1)
        order = np.lexsort((d.listing_id, np.log(p.mid / yc)))
        bottom = np.lexsort((d.listing_id, p.logpmf))
        n = len(d) // 100
        cuts = dict(
            all=np.arange(len(d)),
            under=order[:n],
            over=order[-n:],
            surprise=bottom[:n],
            discount=np.flatnonzero(d.gross > d.net),
            full=np.flatnonzero(d.gross == d.net),
            frequent=np.flatnonzero(count >= 20),
            isolated=np.flatnonzero(count == 0),
            prior=np.flatnonzero(d.annual),
        )
        results = ans[k] = {}
        for name, idx in cuts.items():
            v = d.iloc[idx]
            results[name] = dict(
                n=len(v),
                gain=float(gain.iloc[idx].mean()),
                mdape=float((p.mid.iloc[idx] / v[k] - 1).abs().median()),
                previous=float(v.prior_gap.notna().mean()),
                regulated=float(v.regulated.fillna(False).mean()),
                sublet=float(v.sublet.fillna(False).mean()),
                renovation=float(v.reno.fillna(False).mean()),
                odd=float((v[k] % 5 != 0).mean()),
                discount=float((v.gross > v.net).mean()),
                without_history=float((count.iloc[idx] == 0).mean()),
            )
    return ans


def test(work: Path) -> dict:
    selected = model(work)
    cal, joint = base(work)
    f = append(work, sample(work, True))
    scores, tables = score(
        panels(f, None),
        cal,
        frozen(work),
        locked(work),
        dict(base=None, selected=selected["tilt"]),
    )
    path = work / "prices" / "replay_endings.parquet"
    f[["listing_id", *COLS]].to_parquet(path, compression="zstd", index=False)
    ans = dict(
        scores=scores,
        tails=tails(work, f, tables),
        movement=movement(f, selected, locked(work), cal, joint),
        replay=digest(path),
    )
    dump(work / "ending_test.json", ans)
    return ans


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["fit", "test"])
    ap.add_argument("--work", type=Path, default=WORK)
    args = ap.parse_args()
    if args.stage == "fit":
        print(fit(args.work)["selected"])
    else:
        print(test(args.work)["scores"]["selected"])
