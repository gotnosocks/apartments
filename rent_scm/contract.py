"""Joint posted-offer law for a natural gross ask and its effective dollar value."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .distribution import P
from .formula import cdf
from .sticker import FIRST, OFFSET, STEP, Law, grid_probability, strata
from .terms import COUNT, LOG_COST, effective, gross_ceiling, package, probabilities


def variance(q):
    """Unconditional variance of a linear quantile spline and its exponential tails."""
    a, b = q[:-1], q[1:]
    mean = np.diff(P) @ ((a + b) / 2)
    second = np.diff(P) @ ((a * a + a * b + b * b) / 3)
    for u, x, step in [
        (P[0], q[0], (q[0] - q[1]) * P[0] / (P[1] - P[0])),
        (1 - P[-1], q[-1], (q[-1] - q[-2]) * (1 - P[-1]) / (P[-1] - P[-2])),
    ]:
        mean += u * (x + step)
        second += u * ((x + step) ** 2 + step**2)
    return second - mean**2


def centered(prob: np.ndarray) -> np.ndarray:
    """Natural terms stratify the latent effective valuation without shifting its mean."""
    raw = np.column_stack((LOG_COST > 0, LOG_COST))
    return raw[None, :, :] - (prob @ raw)[:, None, :]


def amounts(f: pd.DataFrame, cal: dict, prob: np.ndarray) -> dict:
    """Soft-L1 location correction inside each package. Predictors are the two centered terms."""
    i = package(f.net.to_numpy(), f.gross.to_numpy())
    x = centered(prob)[np.arange(len(i)), i]
    y = np.log(f.net.to_numpy(dtype=float))
    for a, q, m, s in strata(f, cal, "net"):
        y[a] -= m + s * q[len(q) // 2]
    result = least_squares(
        lambda v: x @ v - y,
        np.zeros(2),
        jac=lambda _: x.copy(),
        loss="soft_l1",
        f_scale=0.04,
        ftol=1e-13,
        xtol=1e-13,
        gtol=1e-10,
    )
    if not result.success or result.optimality > 1e-5:
        raise ArithmeticError("Gross location incomplete")
    return dict(slopes=result.x.tolist(), gradient=float(result.optimality))


def gross_mass(q, m, s, y):
    """Gross amounts compatible with nearest-dollar effective y. All supported factors exceed 1/2."""
    hi = gross_ceiling(y)
    lo = gross_ceiling(y - 1) + 1
    if not ((hi - lo >= 0) & (hi - lo <= 1)).all():
        raise ValueError("Unsupported effective multiplier")
    n = len(y)
    repeated = np.broadcast_to(s[:, None], hi.shape)
    result = grid_probability(q, m.ravel(), repeated.ravel(), hi.ravel()).reshape(
        n, COUNT, -1
    )
    i, j = np.nonzero(lo < hi)
    result[i, j] += grid_probability(q, m[i, j], s[i], lo[i, j])
    return result


def log_bounds(y: np.ndarray) -> np.ndarray:
    last = (y[..., None] - OFFSET) // STEP * STEP + OFFSET
    return np.where(last < FIRST, -np.inf, np.log(np.maximum(0.5, last + STEP / 2)))


@lru_cache(maxsize=1)
def lattice():
    return log_bounds(np.arange(65536))


def across(q, m, s, w, prob, y, threshold):
    """CDF sufficient to compare to threshold. Skip low-probability terms only if sign is known."""

    def price(z):
        return lattice()[z] if z.max() < 65536 else log_bounds(z)

    v = (price(y) - m[:, 0, None]) / s[:, None]
    first = (cdf(q, v) * w).sum(axis=1) * prob[:, 0]
    rest = (1 - prob[:, 0]) * w.sum(axis=1)
    need = (first < threshold) & (first + rest + 1e-12 >= threshold)
    if need.any():
        cap = gross_ceiling(y[need])[:, 1:]
        z = (price(cap) - m[need, 1:, None]) / s[need, None, None]
        h = np.interp(z, q, P)
        tail = (z < q[0]) | (z > q[-1])
        if tail.any():
            h[tail] = cdf(q, z[tail])
        first[need] += np.einsum("nk,nj,nkj->n", prob[need, 1:], w[need], h)
    return first >= threshold


@dataclass
class Contract:
    law: Law
    prob: np.ndarray
    gross_mu: np.ndarray
    scale: np.ndarray
    waive_copy: bool = False

    @classmethod
    def make(
        cls,
        f: pd.DataFrame,
        cal: dict,
        grid: dict,
        rule: dict,
        spec: dict,
        bp: float | None = None,
        attribution: float = 1.0,
    ):
        law = Law.make(f, cal, grid, rule, bp, attribution)
        allow = spec.get("waive_copy", False)
        p = probabilities(f, spec, law.weights.sum(axis=1) + law.atom[:, 0] * allow)
        slopes = np.asarray(spec.get("slopes", [0.0, 0.0]))
        shift = centered(p) @ slopes
        gross = f.net_mu.to_numpy(dtype=float)[:, None] + LOG_COST + shift
        scale = f.net_scale.to_numpy(dtype=float, copy=True)
        if spec.get("adjust_variance"):
            between = (p * shift**2).sum(axis=1)
            for ix, q, _, s in strata(f, cal, "net"):
                scale[ix] = np.sqrt(
                    np.maximum((0.65 * s) ** 2, s**2 - between[ix] / variance(q))
                )
        pull = spec.get("gross_pull", 0.0)
        if not 0 <= pull <= 1:
            raise ValueError("Invalid gross shrinkage")
        if pull:
            opening = np.empty(len(f))
            for ix, q, m, s in strata(f, cal, "rent"):
                opening[ix] = m + s * q[len(q) // 2]
            for ix, q, _, _ in strata(f, cal, "net"):
                old = (p[ix] * gross[ix]).sum(axis=1) + scale[ix] * q[len(q) // 2]
                diff = pull * (f.rent_scale.to_numpy(dtype=float)[ix] - scale[ix])
                scale[ix] += diff
                gross[ix] += (pull * (opening[ix] - old) - diff * q[len(q) // 2])[
                    :, None
                ]
        return cls(law, p, gross, scale, allow)

    def __post_init__(self):
        if (
            self.prob.shape != (len(self.law.weights), COUNT)
            or self.gross_mu.shape != self.prob.shape
            or not np.allclose(self.prob.sum(axis=1), 1, rtol=0, atol=1e-10)
            or (self.prob < 0).any()
            or not np.isfinite(self.gross_mu).all()
            or not np.all(np.isfinite(self.scale) & (self.scale > 0))
        ):
            raise ValueError("Incorrect contract law")

    @property
    def discount(self):
        return (self.law.weights.sum(axis=1) + self.eligible_copy) * (
            1 - self.prob[:, 0]
        )

    @property
    def eligible_copy(self):
        return self.law.atom[:, 0] * self.waive_copy

    @property
    def full_atom(self):
        return self.law.atom.sum(axis=1) - self.eligible_copy * (1 - self.prob[:, 0])

    def net_atoms(self, whole_dollars=True):
        if not self.waive_copy:
            return self.law.points, self.law.atom
        paid = effective(self.law.points[:, 0, None], np.arange(COUNT))
        points = np.column_stack(
            [self.law.points[:, 1:], np.floor(paid + 0.5) if whole_dollars else paid]
        )
        mass = np.column_stack(
            [self.law.atom[:, 1:], self.prob * self.eligible_copy[:, None]]
        )
        return points, mass

    def net_likelihood(self, f: pd.DataFrame, cal: dict) -> np.ndarray:
        y = np.floor(f.net.to_numpy() + 0.5).astype(np.int64)
        v = np.empty(len(f))
        for ix, q, _, _ in strata(f, cal, "net"):
            l = gross_mass(q, self.gross_mu[ix], self.scale[ix], y[ix])
            v[ix] = np.einsum("ij,ijk,ik->i", self.prob[ix], l, self.law.weights[ix])
        points, mass = self.net_atoms()
        return v + ((points == y[:, None]) * mass).sum(axis=1)

    def gross_likelihood(self, f: pd.DataFrame, cal: dict) -> np.ndarray:
        """For calibration only. Condition on the observed package to recover style counts."""
        k = package(f.net.to_numpy(), f.gross.to_numpy())
        y = f.gross.to_numpy()
        result = np.empty_like(self.law.weights)
        for ix, q, _, _ in strata(f, cal, "net"):
            result[ix] = grid_probability(
                q, self.gross_mu[ix, k[ix]], self.scale[ix], y[ix]
            )
        return result

    def gross_marginal(self, f: pd.DataFrame, cal: dict) -> np.ndarray:
        """Score a nominal amount before observing the discount."""
        y = f.gross.to_numpy(dtype=float)
        prob = np.empty(len(f))
        for ix, q, _, _ in strata(f, cal, "net"):
            v = grid_probability(
                q,
                self.gross_mu[ix].ravel(),
                np.repeat(self.scale[ix], COUNT),
                np.repeat(y[ix], COUNT),
            ).reshape(len(ix), COUNT, -1)
            prob[ix] = np.einsum("ij,ijk,ik->i", self.prob[ix], v, self.law.weights[ix])
        return prob + ((self.law.points == y[:, None]) * self.law.atom).sum(axis=1)

    def net_quantiles(
        self, f: pd.DataFrame, cal: dict, levels=(0.1, 0.5, 0.9)
    ) -> np.ndarray:
        p = np.asarray(levels)
        if (
            len(f) != len(self.scale)
            or p.ndim != 1
            or not p.size
            or not ((p > 0) & (p < 1)).all()
        ):
            raise ValueError("Need aligned contexts and valid probabilities")
        result = np.empty((len(f), len(p)))
        values, atoms = self.net_atoms()
        for rows, q, _, _ in strata(f, cal, "net"):
            # Keep at most a few thousand simultaneous quantile searches.
            for start in range(0, len(rows), 512):
                a = rows[start : start + 512]
                ix = np.repeat(a, len(p))
                prob = np.tile(p, len(a))
                m, s, w, t = (
                    self.gross_mu[ix],
                    self.scale[ix],
                    self.law.weights[ix],
                    self.prob[ix],
                )
                atom, points = atoms[ix], values[ix]

                def below(y):
                    remaining = prob - (atom * (points <= y[:, None])).sum(axis=1)
                    return ~across(q, m, s, w, t, y, remaining)

                low = np.zeros(len(ix), dtype=np.int64)
                high = np.full(len(ix), 16384, dtype=np.int64)
                while (smaller := below(high)).any():
                    if high.max() > 2**39:
                        raise ArithmeticError("Invalid support")
                    high[smaller] *= 2
                while (high - low).max() > 1:
                    mid = (low + high) // 2
                    choose = below(mid)
                    low = np.where(choose, mid, low)
                    high = np.where(choose, high, mid)
                result[a] = high.reshape(len(a), len(p))
        return result
