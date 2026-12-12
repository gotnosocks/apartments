"""Calibrate and score alternative recording mechanisms on identical one-dollar bins."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import dump, load
from .joint import Revision, common
from .prepare import WORK, verify
from .prior import sample
from .rule_fit import base, locked
from .sticker import (
    STYLES,
    Law,
    as_weights,
    copy_key,
    likelihood,
    round_price,
    style_key,
)
from .trajectory import paired_interval

HERE = Path(__file__).with_name("results")
TARGETS = ("rent", "net")


def pooling(matrix: np.ndarray, pseudo: np.ndarray) -> tuple[list, dict]:
    """Damped Newton after initial EM steps. Report a bound on the remaining score gain."""
    if (
        (matrix < 0).any()
        or (pseudo <= 0).any()
        or not len(matrix)
        or (matrix.max(axis=1) <= 0).any()
    ):
        raise ValueError("Nonnegative likelihoods and positive prior counts required")
    rel = np.ascontiguousarray(matrix / matrix.max(axis=1, keepdims=True))
    size = len(matrix) + pseudo.sum()
    w = pseudo / pseudo.sum()
    for count in range(1, 101):
        grad = (rel.T @ (1 / (rel @ w)) + pseudo / w) / size
        # Any feasible increase in objective per observation is at most this
        # linearized improvement at the current iterate.
        gap = np.max(grad) - w @ grad
        if gap < 2e-8:
            return w.tolist(), dict(n=len(matrix), iterations=count, gap=float(gap))
        if count <= 10:
            w = grad * w
        else:
            # Some coarse grids are nested. EM can take thousands of iterations
            # along flat directions. Use the exact constrained Newton direction.
            v = rel / (rel @ w)[:, None]
            curvature = (v.T @ v + np.diag(pseudo / w**2)) / size
            delta, normal = np.linalg.solve(
                curvature, np.column_stack([grad - 1, np.ones(len(w))])
            ).T
            delta -= normal * (delta.sum() / normal.sum())
            step = min(1.0, -0.95 / np.min(delta / w))
            obs, reg = v @ delta, delta / w
            while step >= 1e-12:
                gain = (
                    np.log1p(step * obs).sum() + pseudo @ np.log1p(step * reg)
                ) / size
                if gain >= 0.01 * step * ((grad - 1) @ delta):
                    break
                step *= 0.5
            w += step * delta
        w /= w.sum()
    raise ArithmeticError(f"Incomplete convergence {gap}")


def panels(f: pd.DataFrame, through: str | None):
    if through is None:
        return dict(rent=f, net=f)
    release = f.end_day + pd.Timedelta(days=7)
    return dict(rent=f, net=f[release.lt(through)].reset_index(drop=True))


def fit_rounding(data: dict, probs: dict) -> tuple[dict, dict]:
    keys = np.concatenate([style_key(data[k]) for k in TARGETS])
    L = np.vstack([probs[k] for k in TARGETS])
    p, diagnostic = pooling(L, np.full(L.shape[1], 0.5))
    info = dict(overall=diagnostic)
    weights = {}
    for key in sorted(set(keys)):
        weights[key], info[key] = pooling(L[keys == key], np.array(p) * 80.0)
    return {"styles": STYLES, "global": p, "group": weights}, info


def fit_copy(data: dict, probs: dict, cal: dict, model: dict) -> tuple[dict, dict]:
    keys = []
    L = []
    for k in TARGETS:
        d = data[k]
        keys.extend(copy_key(d, cal))
        w, _ = as_weights(d, model, cal)
        mass = (w * probs[k]).sum(axis=1)
        copied = np.floor(d[k] + 0.5) == np.floor(d.prev_gross + 0.5)
        L.append(np.column_stack((mass, copied)))
    s = np.asarray(keys)
    L = np.vstack(L)
    valid = s != "missing"
    p, details = pooling(L[valid], np.array([19.5, 0.5]))
    info = dict(overall=details)
    weights = {}
    for group in sorted(set(s[valid])):
        params, info[group] = pooling(L[s == group], 20 * np.array(p))
        weights[group] = params[1]
    return weights, info


def forecast(
    f: pd.DataFrame,
    cal: dict,
    key: str,
    model: dict,
    rule: dict,
    components: np.ndarray,
    bp: float | None = None,
) -> pd.DataFrame:
    law = Law.make(f, cal, model, rule, bp)
    prob = law.pmf(f[key].to_numpy(dtype=float), components)
    if not ((prob > 0) & (prob <= 1 + 1e-10)).all():
        raise ArithmeticError("Invalid mass on a realized outcome")
    q = law.quantiles(f, cal, key)
    return pd.DataFrame(q, columns=["lo80", "mid", "hi80"], index=f.index).assign(
        logpmf=np.log(prob)
    )


def metrics(data: pd.DataFrame, key: str, table: pd.DataFrame) -> dict:
    y = data[key]
    return dict(
        n=len(y),
        mdape=float((table.mid / y - 1).abs().median()),
        mae=float((table.mid - y).abs().mean()),
        coverage=float(y.between(table.lo80, table.hi80).mean()),
        width=float((table.hi80 - table.lo80).median()),
        log_per_dollar=float(table.logpmf.mean()),
        total_log_probability=float(table.logpmf.sum()),
    )


def compare(a: dict, b: dict) -> bool:
    """Both target scores must improve, allowing at most 0.10 percentage points on each median."""
    return all(
        a[key]["log_per_dollar"] > b[key]["log_per_dollar"]
        and a[key]["mdape"] <= b[key]["mdape"] + 0.001
        for key in TARGETS
    )


def develop(work: Path) -> dict:
    f = sample(work, False)
    cal, joint = base(work)
    rule = locked(work)
    if not f.day.between("2026-03-01", "2026-06-30").all():
        raise ValueError("Incorrect development window")
    first = f.day.lt("2026-05-01")
    train = panels(f[first].reset_index(drop=True), "2026-05-27")
    validation = panels(f[~first].reset_index(drop=True), "2026-07-01")
    train_probs = {k: likelihood(train[k], cal, k) for k in TARGETS}
    dev_probs = {k: likelihood(validation[k], cal, k) for k in TARGETS}
    params, grid_info = fit_rounding(train, train_probs)
    scores = {}

    def score(name, model, prev):
        result = {}
        for key, d in validation.items():
            table = forecast(d, cal, key, model, rule, dev_probs[key])
            result[key] = metrics(d, key, table)
        ok = prev is None or compare(result, scores[prev])
        result.update(previous=prev, passed=ok)
        scores[name] = result
        print(
            name,
            ok,
            *[
                (round(result[k]["log_per_dollar"], 5), round(result[k]["mdape"], 5))
                for k in TARGETS
            ],
            flush=True,
        )
        return ok

    best = "plain"
    model = {"grid": "plain", **params}
    score(best, model, None)
    for level in ("global", "group"):
        candidate = dict(model, grid=level)
        if score(level, candidate, best):
            model, best = candidate, level
    copy, copy_info = fit_copy(train, train_probs, cal, model)
    if score("copy", dict(model, copy=copy), best):
        model, best = dict(model, copy=copy), "copy"
    if score("rule", dict(model, rule=True), best):
        model, best = dict(model, rule=True), "rule"
    path = work / "prices" / "grid.json"
    dump(path, model)
    info = dict(
        train={k: len(d) for k, d in train.items()},
        last_release=str((train["net"].end_day.max() + pd.Timedelta(days=7)).date()),
        validation=scores,
        selected=best,
        grid=model["grid"],
        diagnostics=dict(grid=grid_info, copy=copy_info),
        copy_weights=copy,
        global_distribution={
            str(k): v for k, v in zip(STYLES, params["global"], strict=True)
        },
        movement=movement(validation["net"], model, rule, cal, joint),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    dump(work / "grid_fit.json", info)
    return info


def movement(f: pd.DataFrame, model: dict, rule: dict, cal: dict, joint: dict) -> dict:
    """Measure extra ties from common-style rounding, separately from exact shared atoms."""
    rng = np.random.default_rng(701214)
    d = f.iloc[rng.choice(len(f), size=min(3000, len(f)), replace=False)].reset_index(
        drop=True
    )
    e, a, b, h, stay, _ = common(d, cal, joint["offset"])
    law = Law.make(d, cal, model, rule)
    plain, grid, mixed = [], [], []
    for i in range(len(d)):
        pair = Revision(e[i], a[i], b[i], h[i], joint["rho"])
        x, y = [np.exp(z) for z in pair.sample(rng, 96)]
        style = rng.choice(
            len(STYLES), size=len(x), p=law.weights[i] / law.weights[i].sum()
        )
        g = np.log(round_price(y, style) / round_price(x, style))
        plain.append(np.log(np.floor(y + 0.5) / np.floor(x + 0.5)))
        grid.append(g)
        mixed.append(np.where(rng.random(len(x)) < law.atom[i].sum(), 0.0, g))

    def summarize(z):
        v = np.asarray(z)
        return dict(
            same=float((v == 0).mean()),
            down=float((v < 0).mean()),
            up=float((v > 0).mean()),
            magnitude=float(np.abs(v).mean()),
        )

    return dict(
        n=len(d),
        draws=96,
        expected_continuous=float(stay.mean()),
        observed=summarize(np.log(d.net / d.rent)),
        plain=summarize(plain),
        grid=summarize(grid),
        selected=summarize(mixed),
    )


def frozen(work: Path) -> dict:
    path = work / "prices" / "grid.json"
    verify(path, load(HERE / "grid_fit.json")["sha256"])
    return load(path)


def assess(f: pd.DataFrame, model: dict, rule: dict, cal: dict, key: str) -> dict:
    """Common controls and timing placebos. All scores use recorded dollars."""
    components = likelihood(f, cal, key)
    market = {k: v for k, v in model.items() if k not in ("copy", "rule")}
    copy = {k: v for k, v in model.items() if k != "rule"}
    variants = {
        "plain": {"grid": "plain"},
        "market": market,
        "copy": copy,
        "rule": dict(copy, rule=True),
    }
    tables = {
        k: forecast(f, cal, key, v, rule, components) for k, v in variants.items()
    }
    tables["flat_three"] = tables["rule"].copy()
    fall = f.annual & f.day.ge("2026-10-01")
    if fall.any():
        tables["flat_three"].loc[fall] = forecast(
            f[fall], cal, key, variants["rule"], rule, components[fall], 300
        )
    tables["selected"] = tables["rule" if model.get("rule") else "copy"]
    ans = {}
    for name, cut in {
        "all": np.ones(len(f), bool),
        "prior": f.prior_gap.notna(),
        "annual": f.annual,
        "earlier": f.annual & ~fall,
        "fall": fall,
        "odd": f.annual & (f.prev_gross % 5 != 0),
        "regular": f.annual & (f.prev_gross % 5 == 0),
        "tagged": f.annual & f.marked,
        "other": f.annual & ~f.marked,
        "september": f.annual & f.day.dt.month.eq(9),
    }.items():
        d = f[cut]
        if d.bid.nunique() < 2:
            continue
        s = ans[name] = {k: metrics(d, key, t[cut]) for k, t in tables.items()}
        for better, other in [
            ("market", "plain"),
            ("copy", "market"),
            ("rule", "copy"),
            ("rule", "flat_three"),
            ("selected", "plain"),
        ]:
            diff = tables[better].logpmf[cut] - tables[other].logpmf[cut]
            s[better + "_vs_" + other] = paired_interval(diff.to_numpy(), d.bid)
    return ans


def test(work: Path) -> dict:
    model = frozen(work)
    rule = locked(work)
    cal, joint = base(work)
    f = sample(work, True)
    if len(f) != 81050:
        raise ValueError("Unexpected evaluation universe")
    scores = {}
    for k in TARGETS:
        scores[k] = assess(f, model, rule, cal, k)
        print(k, scores[k]["all"]["selected"], flush=True)
    scores["movement"] = movement(f, model, rule, cal, joint)
    path = work / "prices" / "replay.parquet"
    f.drop(columns=["rent", "net", "end_day"]).to_parquet(
        path, index=False, compression="zstd"
    )
    scores["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    dump(work / "grid_test.json", scores)
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["fit", "test"])
    ap.add_argument("--work", type=Path, default=WORK)
    args = ap.parse_args()
    if args.stage == "fit":
        print(develop(args.work)["selected"])
    else:
        print(test(args.work)["movement"])
