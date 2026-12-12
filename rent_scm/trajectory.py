"""Intervene on the first night's posted gross price, holding the listing opportunity fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import WEEKS
from .prepare import WORK
from .transition import Kernel, observed


def support(f: pd.DataFrame, table: dict, shifts: tuple[float, ...]) -> np.ndarray:
    """Check the initial pressure, not overlap at every possible later state."""
    keys = [
        f"{r.boro}-{min(3, int(r.beds))}-{int(pd.notna(r.gap))}" for r in f.itertuples()
    ]
    bounds = np.array(
        [table.get(k, {"range": [np.nan, np.nan]})["range"] for k in keys]
    )
    z = np.log(f.p0.to_numpy()) - f.expected.to_numpy()
    return (z + np.log1p(min(shifts)) >= bounds[:, 0]) & (
        z + np.log1p(max(shifts)) <= bounds[:, 1]
    )


def summaries(
    p: np.ndarray, exited: np.ndarray, initial: np.ndarray, draws: int
) -> dict:
    """Return ad-level Monte Carlo expectations, counting exits in all denominators."""
    moves = np.diff(np.column_stack([initial, p]), axis=1)
    count = len(initial) // draws

    def average(x):
        return x.reshape(count, draws, len(WEEKS)).mean(axis=1)

    return dict(
        exit=average(exited),
        cut=average(np.maximum.accumulate(moves < -1e-7, axis=1)),
        increase=average(np.maximum.accumulate(moves > 1e-7, axis=1)),
        gross=average(p),
        log_gross=average(np.log(p)),
        absolute_move=average(np.abs(np.log(p / initial[:, None]))),
    )


def paired_interval(x: np.ndarray, bid: pd.Series) -> dict:
    """Normal approximation for the conditional mean over the sampled listings."""
    point = float(x.mean())
    a = pd.factorize(bid)[0]
    residual = np.bincount(a, weights=x - point)
    n = len(residual)
    if n < 2:
        raise ValueError("Insufficient buildings")
    half = 1.96 * np.sqrt(n / (n - 1) * np.dot(residual, residual)) / len(x)
    return dict(mean=point, lo=float(point - half), hi=float(point + half))


def rollout(
    f: pd.DataFrame, folder: Path, threads: int, n: int = 3000, draws: int = 96
) -> dict:
    """Prospective simulation uses only initial conditions, never the ad's realized exit."""
    rng = np.random.default_rng(419)
    base = Kernel(folder / "response", threads)
    restricted = Kernel(folder / "restricted", threads)
    table = json.loads((folder / "support.json").read_text())
    g = f.iloc[rng.choice(len(f), size=min(len(f), n), replace=False)].reset_index(
        drop=True
    )
    overlap = support(g, table, (-0.05, 0.05))
    xs = g.iloc[np.repeat(np.arange(len(g)), draws)].reset_index(drop=True)
    noise = rng.random((len(xs), len(WEEKS), 3))
    actual, exited = observed(g)
    previously = g.p0.to_numpy()
    natural = previously[:, None] * np.exp(np.cumsum(actual, axis=1))
    summaries_by_name = {"actual": summaries(natural, exited, previously, 1)}
    for name, model, change in [
        ("restricted", restricted, 0),
        ("baseline", base, 0),
        ("raise", base, 0.05),
        ("lower", base, -0.05),
    ]:
        p, e = model.run(xs, noise, change)
        summaries_by_name[name] = summaries(
            p, e, xs.p0.to_numpy() * (1 + change), draws
        )
    result = {
        "rows": len(g),
        "draws": draws,
        "supported": int(overlap.sum()),
        "support_full_cohort": int(support(f, table, (-0.05, 0.05)).sum()),
        "by_week": {},
        "effect": {},
    }
    for j, week in enumerate(WEEKS):
        result["by_week"][week] = {}
        for label in ("exit", "cut", "increase", "absolute_move", "gross"):
            result["by_week"][week][label] = {
                name: float(v[label][:, j].mean())
                for name, v in summaries_by_name.items()
                if name in ("actual", "restricted", "baseline")
            }
            if label in ("exit", "cut", "increase"):
                for model in ("restricted", "baseline"):
                    error = (
                        summaries_by_name[model][label][:, j]
                        - summaries_by_name["actual"][label][:, j]
                    )
                    result["by_week"][week][label][model + "_brier"] = float(
                        (error**2).mean()
                    )
    result["baseline_supported"] = {
        label: v[overlap].mean(axis=0).tolist()
        for label, v in summaries_by_name["baseline"].items()
    }
    result["start_gross_supported"] = float(previously[overlap].mean())
    extras = []
    if g.day.min() >= pd.Timestamp("2026-07-01"):
        for name, change in [("half_raise", 0.05), ("half_lower", -0.05)]:
            p, e = base.run(xs, noise, change, 0.5)
            summaries_by_name[name] = summaries(
                p, e, xs.p0.to_numpy() * (1 + change), draws
            )
            extras.append(name)
    for name in ("raise", "lower", *extras):
        diff = {}
        for label in ("exit", "cut", "increase", "log_gross", "gross"):
            v = summaries_by_name[name][label] - summaries_by_name["baseline"][label]
            diff[label] = [paired_interval(x, g.bid[overlap]) for x in v[overlap].T]
        result["effect"][name] = diff
    return result


def simulate(
    model: Path,
    listing: int,
    shift: float,
    sensitivity: float,
    condition: bool = False,
    draws: int = 10000,
    seed: int = 197,
) -> dict:
    if not (100 <= draws <= 100000):
        raise ValueError("Choose 100 to 100,000 draws")
    f = pd.read_parquet(
        model / "predictions.parquet", filters=[("listing_id", "=", listing)]
    )
    if len(f) != 1:
        raise ValueError("Need an eligible first-night ad from the July–October replay")
    kernel = Kernel(model / "response")
    base = f.iloc[np.zeros(draws, dtype=int)].reset_index(drop=True)
    noise = np.random.default_rng(seed).random((draws, len(WEEKS), 3))
    if condition:
        factual, known_exit = kernel.run(base, noise, abduct=True)
    before, exit0 = kernel.run(base, noise)
    if condition:
        np.testing.assert_allclose(factual, before, rtol=1e-8)
        np.testing.assert_array_equal(known_exit, exit0)
    after, exit1 = kernel.run(base, noise, shift, sensitivity)
    p0 = float(f.p0.iloc[0])
    table = json.loads((model / "support.json").read_text())
    inside = bool(support(f, table, (0.0, shift))[0])
    result = {
        "listing_id": listing,
        "first_night_gross": p0,
        "set_gross": p0 * (1 + shift),
        "response_sensitivity": sensitivity,
        "paired_draws": draws,
        "condition_on_factual_path": condition,
        "initial_pressure_within_central_95pct": inside,
        "by_day": {},
        "interpretation": "First exit stops price revisions. No lease or net rent is inferred. The price response requires assumptions about hidden quality, urgency and changed demand.",
    }
    a = summaries(before, exit0, base.p0.to_numpy(), draws)
    b = summaries(after, exit1, base.p0.to_numpy() * (1 + shift), draws)
    for j, k in enumerate(WEEKS):
        result["by_day"][k] = {
            label: {
                "baseline": float(a[label][0, j]),
                "intervention": float(b[label][0, j]),
            }
            for label in ("exit", "cut", "increase", "gross")
        }
        result["by_day"][k]["paired_gross_change_p10_p50_p90"] = np.quantile(
            after[:, j] - before[:, j], [0.1, 0.5, 0.9]
        ).tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=WORK / "trajectory")
    parser.add_argument("--listing", type=int, required=True)
    parser.add_argument(
        "--shift",
        type=float,
        required=True,
        help="Proportional change between −0.10 and 0.10",
    )
    parser.add_argument(
        "--sensitivity",
        type=float,
        required=True,
        help="0 for mechanical only, 1 for the fitted response",
    )
    parser.add_argument("--observed", action="store_true")
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    try:
        response = simulate(
            args.model,
            args.listing,
            args.shift,
            args.sensitivity,
            args.observed,
            args.draws,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps(response, indent=2, allow_nan=False))
