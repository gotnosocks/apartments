"""Calibrate the probability of an unchanged final net ask after observing the opening."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from .atoms import stationary, stats
from .chain import PRICE
from .evaluate import dump, load
from .lifecycle import Lifecycle
from .prepare import WORK
from .trajectory import paired_interval

HERE = Path(__file__).with_name("results")
CANDIDATES = {"offset": 1, "combined": 3, "surprise": 5}


def context(work: Path, test: bool) -> pd.DataFrame:
    begin, end = ("2026-07-01", "2026-11-13") if test else ("2026-03-01", "2026-05-27")
    data = pd.read_parquet(
        work / "index" / "sequential.parquet",
        filters=[("day", ">=", pd.Timestamp(begin)), ("day", "<", pd.Timestamp(end))],
    )
    source = work / (
        "blend/predictions.parquet" if test else "state/development.parquet"
    )
    predictions = pd.read_parquet(
        source, columns=["listing_id", "day", "bid", "rent", "net", "end_day"]
    )
    g = data.merge(
        predictions,
        on=["listing_id", "day", "bid"],
        how="left",
        validate="1:1",
    )
    if not len(g) or not np.isfinite(g[["rent", "net", *PRICE]]).all().all():
        raise ValueError("Incomplete opening histories")
    g["released"] = g.end_day + pd.Timedelta(days=7)
    return g


def predictors(f: pd.DataFrame, first: np.ndarray, dynamic: np.ndarray) -> np.ndarray:
    """No response, concession or status enters these features."""
    d = logit(dynamic.clip(1e-8, 1 - 1e-8)).clip(-6, 6)
    p = -logit(f.p_change.to_numpy(dtype=float).clip(1e-8, 1 - 1e-8)).clip(-6, 6)
    z = ((np.log(first) - f.rent_mu.to_numpy()) / f.rent_scale.to_numpy()).clip(-5, 5)
    x = np.column_stack([np.ones(len(f)), d, p, z, np.abs(z)])
    if not np.isfinite(x).all():
        raise ValueError("Need valid price distributions")
    return x


def stack(x: np.ndarray, y: np.ndarray, n: int) -> list:
    """Intercept shift or regularized binomial log odds. Shrink toward the original law."""
    reference = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    if n not in CANDIDATES.values() or len(x) != len(y) or x.shape[1] != 5:
        raise ValueError("Invalid stack")

    def value(v):
        theta = reference.copy()
        theta[:n] += v
        eta = x @ theta
        loss = (np.logaddexp(0.0, eta) - y * eta).sum() + 0.5 * (v @ v)
        grad = x[:, :n].T @ (expit(eta) - y) + v
        return float(loss), grad

    fit = minimize(
        value,
        np.zeros(n),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1.0e-13, "gtol": 1.0e-8},
    )
    if not fit.success or np.max(np.abs(fit.jac)) > 1.0e-2:
        raise ArithmeticError(fit.message)
    reference[:n] += fit.x
    return reference.tolist()


def estimate(x: np.ndarray, original: np.ndarray, theta: list | None) -> np.ndarray:
    return original if theta is None else expit(x @ np.array(theta))


def given_opening(
    f: pd.DataFrame, first: np.ndarray, law: Lifecycle
) -> tuple[np.ndarray, np.ndarray]:
    """Two factual forecast probabilities. The calibration is never used as a response."""
    p = stationary(f, first, law).net.to_numpy()
    q = estimate(predictors(f, first, p), p, load(HERE / "stay_fit.json")["chosen"])
    return p, q


def select(
    data: pd.DataFrame,
    x: np.ndarray,
    dynamic: np.ndarray,
    train: np.ndarray,
    dev: np.ndarray,
) -> dict:
    if np.any(train & dev) or not train.any() or not dev.any():
        raise ValueError("Separate training and development observations required")
    y = data.rent.eq(data.net).to_numpy(dtype=float)
    rows = {"dynamic": stats(dynamic[dev], y[dev])}
    winner = "dynamic"
    coefficients = {"dynamic": None}
    for key, n in CANDIDATES.items():
        coefficients[key] = stack(x[train], y[train], n)
        p = estimate(x[dev], dynamic[dev], coefficients[key])
        rows[key] = stats(p, y[dev])
        if (
            rows[key]["log_score"] > rows[winner]["log_score"]
            and rows[key]["brier"] < rows[winner]["brier"]
        ):
            winner = key
    return dict(
        selected=winner,
        n_train=int(train.sum()),
        n_dev=int(dev.sum()),
        selection=rows,
        coefficients=coefficients,
        chosen=coefficients[winner],
    )


def comparison(f: pd.DataFrame, dynamic: np.ndarray, proposed: np.ndarray) -> dict:
    y = f.rent.eq(f.net).to_numpy(dtype=float)

    def difference(x):
        return paired_interval(x, f.bid)

    def scores(p):
        q = p.clip(1e-12, 1 - 1e-12)
        return y * np.log(q) + (1 - y) * np.log1p(-q)

    return dict(
        n=len(f),
        original=stats(dynamic, y),
        proposed=stats(proposed, y),
        brier_gain=difference((dynamic - y) ** 2 - (proposed - y) ** 2),
        log_score_gain=difference(scores(proposed) - scores(dynamic)),
        calibration_gap=difference(y - proposed),
    )


def run(work: Path, test: bool) -> dict:
    g = context(work, test)
    opening = g.rent.to_numpy(dtype=float)
    p = stationary(g, opening, Lifecycle.load(work)).net.to_numpy()
    x = predictors(g, opening, p)
    if not test:
        dev = (g.day.ge("2026-05-01") & g.released.lt("2026-07-01")).to_numpy()
        prior = g.day.lt("2026-05-01")
        sample = (prior & g.released.lt("2026-05-27")).to_numpy()
        strict = (prior & g.released.lt("2026-05-01")).to_numpy()
        result = select(g, x, p, sample, dev)
        result["released_before_may"] = select(g, x, p, strict, dev)
        pd.DataFrame(dict(listing_id=g.listing_id, dynamic=p)).to_parquet(
            work / "stay_development.parquet", index=False
        )
    else:
        fit = load(HERE / "stay_fit.json")
        if fit != load(work / "stay_fit.json"):
            raise ValueError("Stay-probability calibration changed after selection")
        nov = g.day.ge("2026-11-01").to_numpy()
        q = estimate(x, p, fit["chosen"])
        strict = estimate(x, p, fit["released_before_may"]["chosen"])
        result = {}
        for key, subset in [("july_october", ~nov), ("november", nov)]:
            row = result[key] = comparison(g[subset], p[subset], q[subset])
            row["by_boro"] = {}
            for boro in sorted(g.boro.unique()):
                ids = subset & g.boro.eq(boro).to_numpy()
                row["by_boro"][boro] = comparison(g[ids], p[ids], q[ids])
            row["released_before_may"] = comparison(
                g[subset], p[subset], strict[subset]
            )
            row["still_open"] = int(g[subset].end_day.isna().sum())
        pd.DataFrame(dict(listing_id=g.listing_id, dynamic=p, calibrated=q)).to_parquet(
            work / "stay_test.parquet", index=False
        )
    dump(work / ("stay_test.json" if test else "stay_fit.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "test"])
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    result = run(args.work, args.stage == "test")
    print(result.get("selection", result.get("november", {}).get("proposed")))
