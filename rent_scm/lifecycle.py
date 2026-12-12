"""A single structural intervention at the opening, through first day, weekly and final prices."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .entry import Entry, movements
from .incumbent import CAP
from .projection import abduct, forward, innovations
from .terminal import Observation, facts
from .transition import STATIC, Kernel, observed


def inputs(f: pd.DataFrame, draws: int) -> pd.DataFrame:
    return (
        f[["day", *STATIC]]
        .iloc[np.repeat(np.arange(len(f)), draws)]
        .reset_index(drop=True)
    )


def shocks(
    n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return rng.random((n, 5)), *innovations(n, rng)


def active_evidence(f: pd.DataFrame, first: np.ndarray) -> pd.DataFrame:
    """Keep observed percentage movements when the initial edit hits its cap."""
    d = f.reset_index(drop=True).copy()
    for j in (7, 14, 21, 28):
        d[f"p{j}"] = first * (
            d[f"p{j}"].to_numpy(dtype=float) / d.p0.to_numpy(dtype=float)
        )
    d["p0"] = first
    return d


@dataclass
class Lifecycle:
    entry: Entry
    weekly: Kernel
    endpoint: Observation

    @classmethod
    def load(cls, root: Path, threads: int = 2):
        return cls(
            Entry(root / "entry", threads),
            Kernel(root / "trajectory" / "response", threads),
            Observation(root / "endpoint", threads),
        )

    def condition(self, f: pd.DataFrame, u: tuple) -> None:
        """Abduct first, then condition descendants only on the observed branch."""
        o = f.rent.to_numpy(dtype=float)
        a, y = self.entry.first_day(inputs(f, 1), o, u[0], observed=f)
        if a.any():
            first = o[a] * np.exp(y[a, 0])
            evidence = active_evidence(f.loc[a], first)
            local = u[1][a], u[2][a]
            abduct(evidence, self.weekly, self.endpoint, local)
            u[1][a], u[2][a] = local

    def run(
        self,
        f: pd.DataFrame,
        opening: np.ndarray,
        u: tuple,
        shift: float = 0.0,
        sensitivity: float = 1.0,
    ) -> dict:
        """Only the perceived price shift changes behavior. Apply the balance in dollars."""
        if not (
            np.isfinite([shift, sensitivity]).all()
            and abs(shift) <= 0.10
            and 0 <= sensitivity <= 1
        ):
            raise ValueError(
                "Use an opening shift within 10% and sensitivity between zero and one"
            )
        n = len(f)
        if len(u) != 3 or u[1].shape != (n, 4, 3) or u[2].shape != (n, 4):
            raise ValueError(
                "Wrong number of first-day, weekly or endpoint innovations"
            )
        log_signal = sensitivity * np.log1p(shift)
        a, y = self.entry.first_day(f, opening, u[0], log_signal)
        gross = opening * (1.0 + shift) * np.exp(y[:, 0])
        discount = y[:, 1].copy()
        stop = np.full(n, np.nan)
        exited = np.zeros(n, bool)
        if a.any():
            x = f.loc[a].reset_index(drop=True).copy()
            x["p0"] = opening[a] * np.exp(y[a, 0])
            signal = np.expm1(log_signal)
            scale = (1.0 + shift) / (1.0 + signal)
            z = forward(x, self.weekly, self.endpoint, (u[1][a], u[2][a]), signal, 1.0)
            gross[a] = z["gross"] * scale
            discount[a] = z["discount"]
            stop[a] = z["stopped"] * scale
            exited[a] = z["last_exit"]
        net = gross * np.exp(-discount)
        if not ((net > 0) & (net <= gross)).all():
            raise ArithmeticError("Gross and effective prices must be consistent")
        start = opening * (1.0 + shift)
        return dict(
            opening=start,
            entered=a,
            first=np.where(a, start * np.exp(y[:, 0]), np.nan),
            stopped=stop,
            entered_and_exited=exited,
            gross=gross,
            discount=discount,
            discounted=discount > 0,
            net=net,
            early_or_direct=y[:, 0],
        )


def verify_reconstruction(f: pd.DataFrame, model: Lifecycle) -> dict:
    """Recover all empirical states and all amounts up to the documented magnitude caps."""
    o = f.rent.to_numpy(dtype=float)
    u = shocks(len(f), np.random.default_rng(927))
    model.condition(f, u)
    z = model.run(inputs(f, 1), o, u)
    a = f.p0.notna().to_numpy()
    np.testing.assert_array_equal(z["entered"], a)
    _, edit, audit = movements(f)
    np.testing.assert_allclose(z["early_or_direct"], edit[:, 0], rtol=0.0, atol=1e-8)
    gross = o * np.exp(edit[:, 0])
    discount = edit[:, 1].copy()
    if a.any():
        h = f.loc[a]
        change, left = observed(h)
        np.testing.assert_allclose(gross[a], z["first"][a], rtol=1e-9)
        np.testing.assert_array_equal(z["entered_and_exited"][a], left[:, -1])
        stop = gross[a] * np.exp(change.sum(axis=1))
        np.testing.assert_allclose(stop, z["stopped"][a], rtol=1e-9)
        gross[a] = stop * np.exp(np.log(h.gross.to_numpy() / stop).clip(-CAP, CAP))
        _, facts_y, _ = facts(h)
        discount[a] = facts_y[:, 1]
    np.testing.assert_allclose(z["gross"], gross, rtol=1e-8)
    expected = gross * np.exp(-discount)
    np.testing.assert_allclose(z["net"], expected, rtol=1e-8)
    audit.update(max_dollar_error=float(np.max(np.abs(z["net"] - expected))))
    return audit
