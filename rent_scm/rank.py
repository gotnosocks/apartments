"""Associate the package with opening rank, preserving a uniform rank marginal."""

from dataclasses import dataclass

import numpy as np

from .formula import cdf


def interpolate(u: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.interp(a, b, c) for a, b, c in zip(u, source, target, strict=True)]
    )


@dataclass
class Rank:
    population: np.ndarray
    conditional: np.ndarray

    @classmethod
    def build(cls, propensity, mu, s, group, knots, which, strength):
        """CDF of rank under package k at shared percentiles M(z) of the gross mixture."""
        if not 0 <= strength <= 1:
            raise ValueError("Sorting fraction must be in [0,1]")
        shape = len(s), len(next(iter(knots.values()))) + 2
        pop, cond = np.empty(shape), np.empty(shape)
        for k, q in knots.items():
            selected = np.flatnonzero(group == k)
            for start in range(0, len(selected), 512):
                y = selected[start : start + 512]
                center = (propensity[y] * mu[y]).sum(axis=1)
                shifts = (center[:, None] - mu[y]) / s[y, None]
                all_prob = cdf(q, shifts[:, :, None] + q)
                m = np.einsum("ij,ijl->il", propensity[y], all_prob)
                pop[y, 1:-1] = np.maximum.accumulate(m.clip(0, 1), axis=1)
                cond[y, 1:-1] = all_prob[np.arange(len(y)), which[y]]
        for array in (pop, cond):
            array[:, 0] = 0.0
            array[:, -1] = 1.0
        return cls(pop, (1.0 - strength) * pop + strength * cond)

    def forward(self, x):
        return interpolate(x, self.population, self.conditional)

    def inverse(self, u, ids=None):
        if ids is None:
            return interpolate(u, self.conditional, self.population)
        order = np.argsort(ids, kind="stable")
        breaks = np.flatnonzero(np.diff(ids[order])) + 1
        out = np.empty_like(u, dtype=float)
        for r in np.split(order, breaks):
            i = ids[r[0]]
            out[r] = np.interp(u[r], self.conditional[i], self.population[i])
        return out
