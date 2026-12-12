"""Condition the joint nominal model on a known opening, including its dollar lattice."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .contract import Contract
from .nominal import Coupling, categorical
from .rank import Rank
from .sorting import boundaries
from .sticker import STYLES, round_price
from .terms import COUNT, effective


@dataclass
class Prices:
    opening: np.ndarray
    gross: np.ndarray
    net: np.ndarray
    term: np.ndarray
    copied: np.ndarray
    formula: np.ndarray


@dataclass
class Evidence:
    link: Coupling
    bottom: np.ndarray
    mass: np.ndarray
    weights: np.ndarray
    observed: np.ndarray
    price_likelihood: np.ndarray

    @classmethod
    def build(
        cls, f: pd.DataFrame, cal: dict, c: Contract, params: dict, observed: np.ndarray
    ):
        n = len(f)
        if (
            not 1 <= n <= 350
            or observed.shape != (n,)
            or not np.all(
                (observed >= 1)
                & (observed == np.floor(observed))
                & np.isfinite(observed)
            )
        ):
            raise ValueError("Need 1 to 350 aligned positive whole-dollar openings")
        record = np.arange(n * COUNT)
        idx = record // COUNT
        link = Coupling.build(
            f,
            cal,
            c,
            idx,
            record % COUNT,
            params["base_offset"],
            params.get("sorting", 0.0),
        )
        a = link.a
        bottom = np.empty((n * COUNT, len(STYLES)))
        mass = np.empty_like(bottom)
        for key, q in a.knots.items():
            ix = np.flatnonzero(a.idx == key)
            rank = a.rank
            if rank is not None:
                rank = Rank(rank.population[ix], rank.conditional[ix])
            bottom[ix], mass[ix] = boundaries(
                q, a.location[ix], a.scale[ix], observed[idx[ix]], rank
            )
        market = (
            mass.reshape(n, COUNT, -1) * c.prob[:, :, None] * c.law.weights[:, None, :]
        )
        special = (c.law.points == observed[:, None]) * c.law.atom
        w = np.column_stack([market.reshape(n, -1), special])
        p = w.sum(axis=1)
        if not np.all((p > 0.0) & (p <= 1.0 + 1.0e-10)):
            raise ValueError("Opening too remote for numerical conditioning")
        return cls(link, bottom, mass, w / p[:, None], observed, p)

    def branch(self):
        split = COUNT * len(STYLES)
        return self.weights[:, split], self.weights[:, split + 1 :].sum(axis=1)

    def draw(
        self, c: Contract, params: dict, draws: int, rng: np.random.Generator
    ) -> Prices:
        n = len(self.observed)
        shape = (n, draws)
        choice = categorical(self.weights, rng.random(shape))
        split = COUNT * len(STYLES)
        special = choice >= split
        copied = choice == split
        eligible = copied & c.waive_copy
        k = np.where(special, 0, choice // len(STYLES))
        k = np.where(eligible, categorical(c.prob, rng.random(shape)), k)
        style = np.where(special, 0, choice % len(STYLES))
        ix = (np.arange(n)[:, None] * COUNT + k).ravel()
        ixg = ix, style.ravel()
        u = self.bottom[ixg] + self.mass[ixg] * rng.random(ix.size)
        market = ~special.ravel()
        first = np.broadcast_to(self.observed[:, None], shape).copy()
        gross = first.copy()
        if market.any():
            ids = ix[market]
            z = u[market].clip(1e-14, 1 - 1e-14)
            value = self.link.gross_rank(
                ids, z, rng.random(len(z)), rng.normal(size=len(z)), params
            )
            g = self.link.g.valuation(value, ids)
            gross.ravel()[market] = round_price(g, style.ravel()[market])
        return Prices(first, gross, effective(gross, k), k, copied, choice > split)
