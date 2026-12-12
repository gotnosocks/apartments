"""Directly balance pre-return means as a sensitivity check on the seasonal estimates."""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit

from .evaluate import dump
from .opportunity import WINDOWS, balance, cluster, cohort, covariates, observed
from .prepare import WORK


def standardized(frame: pd.DataFrame) -> np.ndarray:
    d = frame.copy()
    for k in frame.columns[frame.isna().any()]:
        d[k + "_missing"] = frame[k].isna().astype(float)
    x = d.astype(float)
    x = x.fillna(x.median()).fillna(0).to_numpy()
    s = x.std(axis=0)
    keep = s > 1e-10
    x = (x[:, keep] - x[:, keep].mean(axis=0)) / s[keep]
    return np.column_stack([np.ones(len(x)), x])


def logistic(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Unpenalized intercept, ridge of one on standardized columns."""
    penalty = np.ones(x.shape[1])
    penalty[0] = 0

    def loss(beta):
        v = x @ beta
        value = np.sum(np.logaddexp(0, v) - z * v) + 0.5 * np.sum(penalty * beta**2)
        score = x.T @ (expit(v) - z) + penalty * beta
        return float(value), score

    fit = minimize(
        loss,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1e-14, gtol=1e-7, maxiter=1000),
    )
    err = float(np.max(np.abs(fit.jac)))
    if not fit.success or err > 0.005:
        raise ArithmeticError(f"Logistic balance failed at {err}")
    e = expit(x @ fit.x)
    hessian = (x.T * (e * (1 - e))) @ x + np.diag(penalty)
    return e, hessian, err


def ratio(
    y: np.ndarray,
    den: np.ndarray,
    z: np.ndarray,
    x: np.ndarray,
    e: np.ndarray,
    factor: tuple,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearize the two weighted means jointly with the logistic score."""
    levels = []
    scores = []
    for a in (0, 1):
        b = (z == a) * np.abs(z - e)
        total = b @ den
        if total <= 0:
            raise ValueError("No positive return denominator")
        level = (b @ y) / total
        levels.append(level)
        residual = y - level * den
        slope = x.T @ ((1 - 2 * a) * (z == a) * e * (1 - e) * residual)
        adj = (z - e) * (x @ cho_solve(factor, slope))
        influence = (b * residual + adj) / (total / len(z))
        scores.append(influence - influence.mean())
    return np.array(levels), np.array(scores)


def study(f: pd.DataFrame) -> dict:
    z = f.exposed.to_numpy(dtype=float)
    d = covariates(f, False)
    x = standardized(d)
    e, h, err = logistic(x, z)
    factor = cho_factor(h)
    y = observed(f)
    r, high = y[:, 0], y[:, 1]
    baseline = np.ones_like(z)
    out = dict(
        n=len(f),
        returned=int(r.sum()),
        buildings=f.bid.nunique(),
        neighborhoods=f.area.nunique(),
        by_arm=[int((z == a).sum()) for a in (0, 1)],
        balance=balance(d, z, e),
        max_gradient=err,
    )
    for name, value, den in (
        ("return", r, baseline),
        ("at_least_5pct", high, baseline),
        ("below_5pct", r - high, baseline),
        ("share_high_among_returns", high, r),
        ("clipped", y[:, 2], r),
        ("unbounded", y[:, 3], r),
        ("opening", y[:, 4], r),
    ):
        level, scores = ratio(value, den, z, x, e, factor)
        gap = float(level[1] - level[0])
        obj = dict(gap=gap, exposed=float(level[1]), control=float(level[0]))
        for key in ("area", "bid"):
            info = cluster(scores[1] - scores[0], f[key])
            width = info.pop("half")
            obj[key] = dict(lo=gap - width, hi=gap + width, **info)
        out[name] = obj
    return out


def restrict(f: pd.DataFrame) -> pd.DataFrame:
    counts = f.groupby(["area", "exposed"]).bid.nunique().unstack(fill_value=0)
    if set(counts.columns) != {0, 1}:
        raise ValueError("Both exposure groups required")
    return f[f.area.isin(counts.index[counts.min(axis=1) >= 3])]


def run(work: Path) -> dict:
    result = {}
    with duckdb.connect(config={"memory_limit": "700MB", "threads": 2}) as db:
        db.read_parquet(str(work / "panel.parquet")).create_view("p")
        for start, end in WINDOWS:
            d = cohort(db, start, end)
            for exposure, all_units in (("explicit", d[d.eligible]), ("broad", d)):
                for suffix, frame in (
                    ("", all_units),
                    ("_supported", restrict(all_units)),
                ):
                    key = f"{exposure}_{end}{suffix}"
                    result[key] = study(frame.reset_index(drop=True))
                    print(
                        key,
                        len(frame),
                        result[key]["return"]["gap"],
                        result[key]["clipped"]["gap"],
                        flush=True,
                    )
    dump(work / "balanced.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    run(args.work)
