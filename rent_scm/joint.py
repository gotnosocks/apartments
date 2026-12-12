"""A generative repricing equation that preserves the two calibrated price distributions.

An opening-price innovation and a stay/change decision allocate a common density
to identical asking prices. The changes use a Gaussian copula on the remaining
two densities. This avoids pretending that two independent continuous draws can
ever produce an unchanged price.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, logit, ndtr, ndtri

from .distribution import P, group, quantile
from .train import CAL_START, DEV_START, TEST_START

TAIL = np.geomspace(1e-7, 0.004, 18)
GRID = np.r_[TAIL, P, 1 - TAIL[::-1]]


def bounds(f: pd.DataFrame, cal: dict, target: str) -> np.ndarray:
    """Quantile knots on the log-dollar scale. Resolve tails to one part in ten million."""
    labels = group(f, cal[target])
    knots = np.empty((len(f), len(GRID)))
    for key in set(labels):
        knots[labels == key] = quantile(np.array(cal[target][key]["q"]), GRID)
    return (
        f[target + "_mu"].to_numpy()[:, None]
        + f[target + "_scale"].to_numpy()[:, None] * knots
    )


def common(f: pd.DataFrame, cal: dict, intercept: float) -> tuple:
    """Align both densities on the union of their knots and split out their overlap."""
    a, b = bounds(f, cal, "rent"), bounds(f, cal, "net")
    edges = np.sort(np.hstack([a, b]), axis=1)

    def masses(q):
        cdf = np.stack([np.interp(e, k, GRID) for e, k in zip(edges, q, strict=True)])
        return np.diff(cdf, axis=1) / (GRID[-1] - GRID[0])

    first, net = masses(a), masses(b)
    overlap = np.minimum(first, net)
    capacity = overlap.sum(axis=1)
    desired = expit(
        -logit(f.p_change.to_numpy(dtype=float).clip(1e-5, 0.99999)) + intercept
    )
    stay = np.minimum(desired, 0.999 * capacity)
    shared = overlap * (stay / np.maximum(1e-12, capacity))[:, None]
    return edges, first, net, shared, stay, desired


def movement(f: pd.DataFrame, cal: dict, offset: float) -> tuple[float, float]:
    """Simulated method of moments on calibration ads, using fixed random numbers.

    Solve for the copula correlation that reproduces mean absolute log revisions.
    Only changes contribute to this moment. Integrate out the no-change decision.
    """
    observed = float(np.abs(np.log(f.net / f.rent)).mean())
    edges, a, b, h, stay, _ = common(f, cal, offset)
    change = 1 - stay

    def cdf(mass):
        return np.c_[np.zeros(len(edges)), (mass - h).cumsum(axis=1) / change[:, None]]

    def draw(u, probs):
        return np.array(
            [np.interp(r, c, e) for r, c, e in zip(u, probs, edges, strict=True)]
        )

    rng = np.random.default_rng(886)
    z, r = rng.normal(size=(2, len(f), 32))
    first = draw(ndtr(z), cdf(a))
    residual = cdf(b)

    def gap(rho):
        net = draw(ndtr(rho * z + np.sqrt(1 - rho * rho) * r), residual)
        return np.average(np.abs(first - net) * change[:, None]) - observed

    if gap(0.0) <= 0:
        return 0.0, observed
    if gap(0.999) >= 0:
        return 0.999, observed
    return float(brentq(gap, 0.0, 0.999, xtol=0.0001)), observed


def fit_joint(d: pd.DataFrame, cal: dict) -> dict:
    """Calibrate the probability of no revision and estimate dependence among changes."""
    mask = (
        (d.day >= CAL_START)
        & (d.day < DEV_START)
        & (d.end_day + pd.Timedelta(days=7) < TEST_START)
    )
    f = d[mask].copy()
    stable = (f.rent == f.net).to_numpy()
    raw = -logit(f.p_change.to_numpy(dtype=float).clip(1e-5, 0.99999))

    def loss(delta):
        return (np.logaddexp(0, raw + delta) - stable * (raw + delta)).sum()

    offset = float(minimize_scalar(loss, bounds=(-3.0, 3.0), method="bounded").x)
    rho, amount = movement(f, cal, offset)
    return dict(
        offset=offset,
        rho=rho,
        mean_abs_log_change=amount,
        n=len(f),
        rate=float(stable.mean()),
        changed=int((~stable).sum()),
    )


def diagnostics(d: pd.DataFrame, cal: dict, params: dict) -> dict:
    """Score the atom and compare simulated changes with observed changes."""
    rng = np.random.default_rng(707)
    stays = []
    caps = []
    for start in range(0, len(d), 5000):
        *_, stay, wanted = common(d.iloc[start : start + 5000], cal, params["offset"])
        stays.append(stay)
        caps.append(stay < wanted)
    p = np.concatenate(stays)
    actual = (d.rent == d.net).to_numpy()
    brier = np.mean((p - actual) ** 2)
    # Use a deterministic sample for the joint sign and magnitude check.
    f = d.iloc[rng.choice(len(d), size=min(2000, len(d)), replace=False)]
    edges, a, b, h, _, _ = common(f, cal, params["offset"])
    simulations = []
    for e, o, n, s in zip(edges, a, b, h, strict=True):
        first, net = Revision(e, o, n, s, params["rho"]).sample(rng, 100)
        simulations.append(net - first)
    delta = np.concatenate(simulations)
    observed = np.log(f.net / f.rent).to_numpy()

    def summary(v):
        return {
            "down": float((v < 0).mean()),
            "up": float((v > 0).mean()),
            "unchanged": float((v == 0).mean()),
            "average_absolute_log_change": float(np.mean(np.abs(v))),
        }

    return {
        "n": len(d),
        "brier": float(brier),
        "base_brier": float(((params["rate"] - actual) ** 2).mean()),
        "predicted_stay": float(p.mean()),
        "observed_stay": float(actual.mean()),
        "capped": float(np.concatenate(caps).mean()),
        "comparison_n": len(f),
        "simulation": summary(delta),
        "observation": summary(observed),
    }


@dataclass
class Revision:
    edges: np.ndarray
    opening: np.ndarray
    net: np.ndarray
    shared: np.ndarray
    rho: float

    @classmethod
    def from_row(cls, row: pd.DataFrame, cal: dict, params: dict) -> "Revision":
        if len(row) != 1:
            raise ValueError("Choose a single ad")
        edges, a, b, h, _, _ = common(row, cal, params["offset"])
        return cls(edges[0], a[0], b[0], h[0], params["rho"])

    def sample(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw the opening shock first, then persistence and a correlated revision."""
        first = np.interp(rng.random(n), np.r_[0.0, self.opening.cumsum()], self.edges)
        return first, self.conditional(first, rng)

    def conditional(self, first: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Draw log net asks given natural openings. This is conditioning, not intervention."""
        if first.ndim != 1 or not np.isfinite(first).all():
            raise ValueError("Expected finite log opening prices")
        bin_id = (
            np.searchsorted(self.edges, first, side="right").clip(1, len(self.opening))
            - 1
        )
        stay = rng.random(len(first)) < self.shared[bin_id] / np.maximum(
            1e-15, self.opening[bin_id]
        )
        result = first.copy()
        rest = 1 - self.shared.sum()
        rank = np.interp(
            first[~stay],
            self.edges,
            np.r_[0.0, (self.opening - self.shared).cumsum() / rest],
        )
        z = ndtri(rank.clip(1e-12, 1 - 1e-12))
        correlated = self.rho * z + np.sqrt(1 - self.rho**2) * rng.normal(size=len(z))
        result[~stay] = np.interp(
            ndtr(correlated),
            np.r_[0.0, (self.net - self.shared).cumsum() / rest],
            self.edges,
        )
        return result
