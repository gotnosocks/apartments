"""Do successive generations of one-year repeat asks line up with the changing rate?"""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import dump, load
from .guidelines import RATES, SCHEDULE, match
from .incremental import interval
from .prepare import WORK

MID = [12, 1, 2, 3, 4, 5, 6]
FALL = [10, 11]


def select(
    d: pd.DataFrame, years: tuple, months: list, price_only: bool = False
) -> pd.DataFrame:
    period = d.day.dt.year if months == [6, 7] else d.period
    keep = period.isin(years) & d.day.dt.month.isin(months)
    if not price_only:
        keep &= d.marked | d.comparison
    a = d[keep].assign(cohort=period[keep]).reset_index(drop=True)
    a["exposed"] = a.odd if price_only else a.marked
    if len(a.groupby(["cohort", "exposed"])) != 2 * len(years):
        raise ValueError("Each year needs both groups")
    return a


def compare(a: pd.DataFrame, values: np.ndarray, weights: dict) -> dict:
    """Linear combination of cell means. One residual per ad for the cluster sums."""
    if (
        len(values) != len(a)
        or not np.isfinite(values).all()
        or set(a.cohort.unique()) != set(weights)
    ):
        raise ValueError("Expected an aligned, complete matrix of outcomes")
    influence = np.zeros((len(a), 2))
    scores = np.zeros(2)
    for (y, flag), g in a.groupby(["cohort", "exposed"]):
        j = int(flag)
        v = values[g.index]
        scores[j] += weights[y] * v.mean()
        influence[g.index, j] = len(a) * weights[y] * (v - v.mean()) / len(v)
    contributions = influence + scores
    return dict(
        marked=interval(contributions[:, 1], a),
        comparison=interval(contributions[:, 0], a),
        difference=interval(contributions[:, 1] - contributions[:, 0], a),
    )


def cells(a: pd.DataFrame, hits: dict) -> list:
    table = []
    for (y, flag), g in a.groupby(["cohort", "exposed"]):
        table.append(
            dict(
                year=int(y),
                marked=bool(flag),
                n=len(g),
                buildings=int(g.bid.nunique()),
                areas=int(g.area.nunique()),
                prior_capture_before_opening=int(g.captured_prior.lt(g.day).sum()),
                hit_counts={
                    bp: int(value[g.index].sum()) for bp, value in hits.items()
                },
            )
        )
    return table


def rotation(
    a: pd.DataFrame, years: tuple, target="rent", baseline="prev_gross"
) -> dict:
    hits = {r: match(a, r, target, baseline) for r in RATES}
    all_hits = sum(hits.values())

    def score(rates):
        right = np.zeros(len(a))
        for y, r in zip(years, rates, strict=True):
            obs = a.cohort.eq(y).to_numpy()
            right[obs] = hits[r][obs]
        return 1.5 * right - 0.5 * all_hits

    actual = score(RATES)
    weights = {y: 1 / len(years) for y in years}
    main = compare(a, actual, weights)
    all_values = {}
    for perm in permutations(RATES):
        value = compare(a, score(perm), weights)["difference"]["mean"]
        all_values["-".join(map(str, perm))] = value
    return dict(
        n=len(a),
        target=target,
        prior=baseline,
        cells=cells(a, hits),
        result=main,
        rank=1
        + sum(t > main["difference"]["mean"] + 1.0e-12 for t in all_values.values()),
        permutations=all_values,
        each={
            int(y): compare(g.reset_index(drop=True), actual[g.index], {y: 1.0})
            for y, g in a.groupby("cohort")
        },
    )


def switching(a: pd.DataFrame, old: int, new: int) -> dict:
    years = sorted(a.cohort.unique())
    if len(years) != 2 or old == new:
        raise ValueError("Expected two schedule years and two distinct rates")
    hits = {r: match(a, r) for r in (old, new)}
    weights = {years[0]: -1.0, years[1]: 1.0}
    prices = {}
    for key in ("rent", "gross", "net"):
        prices[key] = compare(
            a, np.log(a[key].to_numpy() / a.prev_gross.to_numpy()), weights
        )
    return dict(
        n=len(a),
        from_bp=old,
        to_bp=new,
        cells=cells(a, hits),
        switch=compare(a, (hits[new] - hits[old]) * 0.5, weights),
        old_rate=compare(a, hits[old], weights),
        new_rate=compare(a, hits[new], weights),
        log_growth=prices,
    )


def run(work: Path) -> dict:
    d = pd.read_parquet(work / "guidelines.parquet")
    spec = load(work / "guideline_sample.json")
    if len(d) != spec["n"] or SCHEDULE != {
        int(k): v for k, v in spec["schedule_bp"].items()
    }:
        raise ValueError("Check schedule and cohort")
    result = dict(sample=spec)
    for name, grid in (("description", False), ("price_grid", True)):
        y = (2022, 2023, 2024)
        a = select(d, y, MID, grid)
        if (sum(match(a, r) for r in RATES) > 1).any():
            raise ArithmeticError("Primary hit windows overlap")
        group = result[name] = {}
        group["main"] = rotation(a, y)
        for target in ("gross", "net"):
            group[target] = rotation(a, y, target)
        group["previous_opening"] = rotation(a, y, "rent", "prev_open")
        placebo = (2016, 2017, 2018)
        group["placebo"] = rotation(select(d, placebo, MID, grid), placebo)
        group["back_to_three"] = switching(select(d, (2024, 2025), MID, grid), 275, 300)
        group["freeze"] = switching(select(d, (2025, 2026), FALL, grid), 300, 0)
        group["early"] = switching(select(d, (2025, 2026), [6, 7], grid), 300, 0)
    dump(work / "guidelines.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    print(run(parser.parse_args().work)["description"]["main"]["result"])
