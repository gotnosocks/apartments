"""Robust filtering of unobserved local, building and apartment pricing conditions.

All advertisements starting on a given day see the same pre-update state.
The discount process updates on a different clock, after an ad has closed.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .history import NEVER, closed, dates, number


@dataclass
class Signal:
    """Independent stationary AR(1) prediction between two measurements of a group."""

    code: np.ndarray
    sd: float
    decay: float

    def __post_init__(self):
        self.code = pd.factorize(self.code)[0]
        if self.code.min() < 0:
            raise ValueError("Every observation needs a state index")
        n = self.code.max() + 1
        self.last = np.zeros(n, dtype=np.int32)
        self.level = np.zeros(n)
        self.var = np.full(n, self.sd**2)

    def prior(self, i: np.ndarray, day: int) -> tuple:
        keys, rev = np.unique(self.code[i], return_inverse=True)
        rho = np.exp((self.last[keys] - day) / self.decay)
        mu = rho * self.level[keys]
        v = (rho**2) * self.var[keys] + (1 - rho**2) * self.sd**2
        return keys, rev, mu, v

    def update(
        self,
        day: int,
        values: tuple,
        innovation: np.ndarray,
        variance: np.ndarray,
        robust: np.ndarray,
    ) -> None:
        keys, rev, mu, v = values
        # Project the other components into the observation noise. Approximate
        # each posterior block by independent normals for the next day's forecast.
        info = robust / (variance - v[rev])
        posterior = 1 / (1 / v + np.bincount(rev, weights=info))
        self.var[keys] = posterior
        self.level[keys] = mu + posterior * np.bincount(rev, weights=innovation * info)
        self.last[keys] = day


def filter_panel(
    signals: dict[str, Signal],
    when: np.ndarray,
    events: np.ndarray,
    observations: np.ndarray,
    noise: float,
    prefix: str,
    final_priors: dict | None = None,
) -> dict[str, np.ndarray]:
    """Strict one-step forecast with robust precision downweighting of large innovations."""
    if np.any(events < when):
        raise ValueError("A response cannot arrive before its ad opens")
    n = len(when)
    result = {prefix + k: np.empty(n, dtype=np.float32) for k in signals}
    result[prefix + "sd"] = np.empty(n, dtype=np.float32)
    result[prefix + "sum"] = np.empty(n, dtype=np.float32)
    order = np.argsort(events, kind="stable")
    sorted_events = events[order]
    for day in np.union1d(when, events[events <= when[-1]]):
        a, b = np.searchsorted(when, [day, day + 1])
        if b > a:
            var = np.full(b - a, noise**2)
            total = np.zeros(b - a)
            for k, s in signals.items():
                _, rev, mu, v = s.prior(slice(a, b), day)
                pred = mu[rev]
                if final_priors is not None and day == when[-1]:
                    final_priors[prefix + k] = (pred, v[rev], s.sd**2)
                result[prefix + k][a:b] = pred
                var += v[rev]
                total += pred
            result[prefix + "sd"][a:b] = np.sqrt(var)
            result[prefix + "sum"][a:b] = total
        left, right = np.searchsorted(sorted_events, [day, day + 1])
        if left == right or day >= NEVER:
            continue
        ix = order[left:right]
        values = [s.prior(ix, day) for s in signals.values()]
        err = observations[ix].astype(float)
        var = np.full(len(ix), noise**2)
        for _, rev, mu, v in values:
            err -= mu[rev]
            var += v[rev]
        weight = np.minimum(
            1.0, (2.5 * np.sqrt(var) / np.maximum(np.abs(err), 1e-9)) ** 2
        )
        for s, p in zip(signals.values(), values, strict=True):
            s.update(day, p, err, var, weight)
    return result


def state_features(
    f: pd.DataFrame, x: dict[str, np.ndarray], final_priors: dict | None = None
) -> dict[str, np.ndarray]:
    """Time constants in days and initial SD in log points are specified heuristically.

    Their relevance for pricing is fitted nonparametrically on subsequent held-out innovations.
    """
    day = dates(f, "day")
    bid = f.bid.to_numpy(dtype=np.int64)
    lat, lon = number(f, "lat"), number(f, "lon")
    # A missing point cannot make unrelated buildings neighbors.
    cells = np.floor((lat - 40) * 500).astype(np.float64) * 10000 + np.floor(
        (lon + 75) * 400
    )
    grid = np.where(np.isfinite(cells), cells, -1 - bid).astype(np.int64)
    uid = f.uid.to_numpy()
    line = pd.factorize(f.line)[0]
    stack = np.where(
        (f.line == "").to_numpy(), -uid.astype(np.int64) - 1, bid * 100000 + line
    )
    boro = pd.factorize(f.boro)[0]
    area = pd.factorize(f.area)[0]
    beds = f.beds.to_numpy()
    opening = np.log(number(f, "rent"))
    print("Inferring pre-listing states", flush=True)
    out = filter_panel(
        {
            "city": Signal(boro, 0.016, 12),
            "zone": Signal(area, 0.045, 160),
            "segment": Signal(boro * 10 + beds, 0.025, 100),
            "block": Signal(grid, 0.045, 1200),
            "building": Signal(bid, 0.090, 2300),
            "layout": Signal(bid * 10 + beds, 0.050, 1400),
            "line": Signal(stack, 0.06, 2800),
            "apartment": Signal(uid, 0.075, 3300),
        },
        day,
        day,
        opening - x["anchor"],
        0.068,
        "ask_",
        final_priors,
    )
    print("Inferring repricing states", flush=True)
    out.update(
        filter_panel(
            {
                "city": Signal(boro, 0.012, 40),
                "area": Signal(area, 0.010, 100),
                "building": Signal(bid, 0.033, 300),
                "unit": Signal(uid, 0.018, 1000),
            },
            day,
            closed(f),
            np.log(number(f, "net")) - opening + 0.025,
            0.055,
            "adj_",
            final_priors,
        )
    )
    return out
