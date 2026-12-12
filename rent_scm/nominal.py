"""Couple exact opening and gross quantile ranks without changing either marginal.

Mass shared inside a common log-price interval uses the same local quantile.
It is exactly a tie on linear segments. Outside those segments we still use
the analytic univariate quantiles, including both tails.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtr, ndtri

from .contract import Contract
from .distribution import group, quantile
from .formula import cdf
from .joint import GRID
from .rank import Rank
from .sticker import round_price
from .terms import COUNT, effective


@dataclass
class Margins:
    location: np.ndarray
    scale: np.ndarray
    knots: dict
    idx: np.ndarray
    rank: Rank | None = None

    @classmethod
    def build(cls, f: pd.DataFrame, cal: dict, key: str, mu: np.ndarray):
        labels = group(f, cal[key])
        knots = {
            i: np.asarray(cal[key][label]["q"])
            for i, label in enumerate(sorted(set(labels)))
        }
        return cls(
            mu,
            f[key + "_scale"].to_numpy(dtype=float),
            knots,
            np.unique(labels, return_inverse=True)[1],
        )

    def edges(self):
        z = np.vstack([quantile(q, GRID) for q in self.knots.values()])
        e = self.location[:, None] + self.scale[:, None] * z[self.idx]
        if self.rank is not None:
            extra = self.valuation(self.rank.population[:, 1:-1], conditional=False)
            e = np.column_stack([e, np.log(extra)])
        return e

    def cumulative(self, edges):
        h = (edges - self.location[:, None]) / self.scale[:, None]
        values = np.empty_like(h)
        for i, q in self.knots.items():
            here = self.idx == i
            values[here] = cdf(q, h[here])
        if self.rank is not None:
            values = self.rank.forward(values)
        return np.column_stack((np.zeros(len(h)), values, np.ones(len(h))))

    def valuation(self, u, ids=None, conditional=True):
        if self.rank is not None and conditional:
            u = self.rank.inverse(u, ids)
        labels = self.idx if ids is None else self.idx[ids]
        raw = np.empty_like(u, dtype=float)
        for i, q in self.knots.items():
            here = labels == i
            raw[here] = quantile(q, u[here].clip(1e-14, 1.0 - 1e-14))
        if ids is None:
            return np.exp(self.location[:, None] + self.scale[:, None] * raw)
        return np.exp(self.location[ids] + self.scale[ids] * raw)


@dataclass
class Coupling:
    a: Margins
    g: Margins
    opening: np.ndarray
    gross: np.ndarray
    shared: np.ndarray
    capacity: np.ndarray
    predictor: np.ndarray
    positive: np.ndarray

    @classmethod
    def build(
        cls,
        f: pd.DataFrame,
        cal: dict,
        c: Contract,
        ix: np.ndarray,
        k: np.ndarray,
        offset: float,
        sorting: float = 0.0,
    ):
        if ix.ndim != 1 or ix.shape != k.shape or not ((k >= 0) & (k < COUNT)).all():
            raise ValueError("Need aligned offer and package indices")
        d = f.iloc[ix]
        a = Margins.build(d, cal, "rent", d.rent_mu.to_numpy(dtype=float))
        g = Margins.build(d, cal, "net", c.gross_mu[ix, k])
        g.scale = c.scale[ix]
        if sorting:
            a.rank = Rank.build(
                c.prob[ix], c.gross_mu[ix], g.scale, g.idx, g.knots, k, sorting
            )
        edges = np.sort(np.column_stack([a.edges(), g.edges()]), axis=1)
        x, y = a.cumulative(edges), g.cumulative(edges)
        part = np.minimum(np.diff(x), np.diff(y))
        if (part < -1.0e-12).any():
            raise ArithmeticError("Unordered marginal probabilities")
        cumulative = np.maximum(part, 0).cumsum(axis=1)
        capacity = cumulative[:, -1]
        common = np.column_stack(
            [np.zeros(len(x)), cumulative / np.maximum(capacity[:, None], 1e-30)]
        )
        natural = expit(
            offset - logit(d.p_change.to_numpy(dtype=float).clip(1e-5, 0.99999))
        )
        certain = c.full_atom[ix]
        market_full = c.law.weights.sum(axis=1)[ix] * c.prob[ix, 0]
        z = logit(
            ((natural - certain) / np.maximum(1e-8, market_full)).clip(0.025, 0.975)
        )
        return cls(a, g, x, y, common, capacity, z, k > 0)

    def amount(self, parameters: dict):
        if not 0 <= parameters["rho"] < 1:
            raise ValueError("Invalid copula correlation")
        b = np.asarray(parameters["offsets"])[self.positive.astype(int)]
        return np.minimum(expit(self.predictor + b), 0.999 * self.capacity)

    def gross_rank(self, indices, u, keep, shock, params):
        """Map the opening rank and two independent disturbances to a gross rank."""
        h = self.amount(params)
        rho = params["rho"]
        result = np.empty_like(u, dtype=float)
        ids = np.argsort(indices, kind="stable")
        breaks = np.flatnonzero(np.diff(indices[ids])) + 1
        for r in np.split(ids, breaks):
            i = indices[r[0]]
            x = self.opening[i]
            y = self.gross[i]
            j = np.searchsorted(x, u[r], side="right").clip(1, len(x) - 1)
            shared = self.shared[i] * h[i]
            width = x[j] - x[j - 1]
            frac = (u[r] - x[j - 1]) / width
            prob = (shared[j] - shared[j - 1]) / width
            same = keep[r] < prob
            result[r[same]] = (y[j - 1] + frac * (y[j] - y[j - 1]))[same]
            change = r[~same]
            if len(change):
                order = (u[change] - np.interp(u[change], x, shared)) / (1.0 - h[i])
                rank = ndtr(
                    rho * ndtri(order.clip(1e-14, 1 - 1e-14))
                    + np.sqrt(1 - rho**2) * shock[change]
                )
                result[change] = np.interp(rank, (y - shared) / (1.0 - h[i]), y)
        return result


def categorical(weights: np.ndarray, u: np.ndarray) -> np.ndarray:
    if (
        (weights < 0).any()
        or (weights.sum(axis=1) <= 0).any()
        or len(weights) != len(u)
    ):
        raise ValueError("Invalid categorical draw")
    thresholds = weights.cumsum(axis=1)
    return np.stack(
        [
            np.searchsorted(p[:-1], r * p[-1], side="right")
            for p, r in zip(thresholds, u, strict=True)
        ]
    )


def market_prices(
    f: pd.DataFrame,
    cal: dict,
    c: Contract,
    params: dict,
    terms,
    styles,
    open_rank,
    keep,
    shock,
):
    """Given price ranks, style, package, and ad, draw two nominal dollar prices."""
    keys = np.arange(len(f))[:, None] * COUNT + terms
    unique, inv = np.unique(keys.ravel(), return_inverse=True)
    link = Coupling.build(
        f,
        cal,
        c,
        unique // COUNT,
        unique % COUNT,
        params["base_offset"],
        params.get("sorting", 0.0),
    )
    a = open_rank.ravel()
    g = link.gross_rank(inv, a, keep.ravel(), shock.ravel(), params)
    first = round_price(link.a.valuation(a, inv).reshape(terms.shape), styles)
    final = round_price(link.g.valuation(g, inv).reshape(terms.shape), styles)
    return first, final


@dataclass
class Prices:
    opening: np.ndarray
    gross: np.ndarray
    net: np.ndarray
    term: np.ndarray
    copied: np.ndarray
    formula: np.ndarray


def natural(
    f: pd.DataFrame,
    cal: dict,
    c: Contract,
    params: dict,
    draws: int,
    rng: np.random.Generator,
):
    """Unconditional natural offers. Work in batches for large cohorts."""
    if not len(f) or len(f) > 1000 or draws < 1:
        raise ValueError("Use 1–1000 contexts per batch and positive draws")
    shape = len(f), draws
    k = categorical(c.prob, rng.random(shape))
    weights = np.column_stack((c.law.weights, c.law.atom))
    choice = categorical(weights, rng.random(shape))
    boundary = c.law.weights.shape[1]
    special = choice >= boundary
    styles = np.where(special, 0, choice)
    first, gross = market_prices(
        f,
        cal,
        c,
        params,
        k,
        styles,
        rng.random(shape),
        rng.random(shape),
        rng.normal(size=shape),
    )
    atom = c.law.points[np.arange(len(f))[:, None], np.maximum(0, choice - boundary)]
    first = np.where(special, atom, first)
    gross = np.where(special, atom, gross)
    k = np.where(choice >= boundary + int(c.waive_copy), 0, k)
    return Prices(
        first, gross, effective(gross, k), k, choice == boundary, choice > boundary
    )


def simulate(f, cal, c, params, draws, rng):
    p = natural(f, cal, c, params, draws, rng)
    return p.opening, p.gross, p.net, p.term
