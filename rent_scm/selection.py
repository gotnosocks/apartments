"""Bounds on counterfactual price changes among active ads that change terms."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .evaluate import dump, load
from .incremental import influence_ratio, interval
from .prepare import WORK, verify
from .requote import MATCH, NAMES, events, matched

HERE = Path(__file__).with_name("results")


@dataclass
class Window:
    ordered: np.ndarray
    prefix: np.ndarray
    center: float

    @classmethod
    def create(cls, value):
        v = np.sort(np.asarray(value, dtype=float))
        if v.ndim != 1 or not len(v) or not np.isfinite(v).all():
            raise ValueError("Need finite control outcomes")
        return cls(v, np.r_[0.0, np.cumsum(v)], float(v.mean()))

    def limits(self, gamma: float) -> np.ndarray:
        """Empirical extrema with mean weight one and 1/G <= weight <= G."""
        if not gamma >= 1.0:
            raise ValueError("Density bound must be at least one")
        count = len(self.ordered)
        amount = count / (1.0 + gamma)
        if amount <= 1.0:
            tails = self.ordered[[0, -1]]
        else:
            i = int(np.floor(amount))
            left = self.prefix[i] + (amount - i) * self.ordered[i]
            right = (
                self.prefix[-1]
                - self.prefix[count - i]
                + (amount - i) * self.ordered[count - i - 1]
            )
            tails = np.array([left, right]) / amount
        return self.center / gamma + (1 - 1 / gamma) * tails


@dataclass
class Sensitivity:
    windows: list
    shares: np.ndarray
    gross: float
    amount: float
    n: int

    @classmethod
    def make(cls, a, b, cells=None):
        cells = MATCH if cells is None else cells
        cells_a = a.groupby(cells).size()
        subset = b.merge(
            cells_a.reset_index(name="cases"), on=cells, how="inner", validate="m:1"
        )
        controls = subset.groupby(cells, sort=True).gross_change
        groups = [(key, Window.create(v)) for key, v in controls]
        if not groups:
            raise ValueError("No matched comparisons")
        sizes = np.array([cells_a.loc[k] for k, _ in groups], dtype=float)
        used = a.merge(
            subset[cells].drop_duplicates(), on=cells, how="inner", validate="m:1"
        )
        if len(used) != sizes.sum() or abs(used.amount.mean()) < 1e-8:
            raise ValueError("Invalid reference population")
        return cls(
            [v for _, v in groups],
            sizes / sizes.sum(),
            float(used.gross_change.mean()),
            float(used.amount.mean()),
            len(used),
        )

    def range(self, gamma: float):
        controls = self.shares @ np.vstack([w.limits(gamma) for w in self.windows])
        ranks = np.sort((self.gross - controls) / self.amount)
        return dict(
            untreated=controls.tolist(),
            ratio=ranks.tolist(),
            effective_log_change=(self.gross - controls[::-1] - self.amount).tolist(),
        )

    def tipping(self, target: float):
        def distance(y):
            a, b = self.range(y)["ratio"]
            return max(a - target, target - b)

        if distance(1.0) <= 0:
            return 1.0
        if distance(np.inf) >= 0:
            return None
        return float(brentq(distance, 1.0, 1.0e8))

    def report(self):
        return dict(
            n=self.n,
            cells=len(self.windows),
            gross=self.gross,
            waiver=self.amount,
            needed_for_full=self.gross - self.amount,
            zero=self.tipping(0.0),
            full=self.tipping(1.0),
            bounds={k: self.range(float(k)) for k in (1, 2, 5, 10, 20)},
            support=self.range(np.inf),
        )


def contrast(group, comparator, y, cells):
    """Conditional mean difference vs matched reference cells, weighted by focal count."""
    d = pd.concat(
        [group.assign(treated=1), comparator.assign(treated=0)], ignore_index=True
    )
    p = d.groupby(cells).treated.transform("mean")
    d = d[(p > 0) & (p < 1)].reset_index(drop=True)
    z = d.treated.eq(1)
    result = dict(
        n=int(z.sum()),
        controls=int((~z).sum()),
        ads=int(d.loc[z, "listing_id"].nunique()),
        exposed_buildings=int(d.loc[z, "bid"].nunique()),
        cells=int(d.groupby(cells).ngroups),
    )
    if not z.any():
        return result
    v = d[y].to_numpy(dtype=float)
    g = d[y].where(~z).groupby([d[k] for k in cells])
    reference = g.transform("mean").to_numpy()
    p = d.groupby(cells).treated.transform("mean")
    score = (d.treated - (1 - d.treated) * p / (1 - p)).to_numpy() * (v - reference)
    result.update(treated=float(v[z].mean()), reference=float(reference[z].mean()))
    if d.bid.nunique() > 1 and d.area.nunique() > 1:
        result["difference"] = interval(
            influence_ratio(score, z.to_numpy(dtype=float)), d
        )
    return result


def coordinated(d):
    # Leave out the focal apartment, including any second simultaneous ad
    # under a different listing ID. One interval per unit and date pair.
    time = ["from_date", "first_date"]
    cells = ["bid", *time]
    v = d[~d.prior_waiver].sort_values([*cells, "uid", "listing_id", "obs"])
    v = v.drop_duplicates([*cells, "uid"], keep="first").copy()
    v["added"] = v.kind.eq("introduced").astype(int)
    g = v.groupby(cells)
    v["others"] = g.added.transform("size") - 1
    v["adopting"] = g.added.transform("sum") - v.added
    a = v[v.others >= 2].copy()
    a["volume"] = np.minimum(4, np.floor(np.log2(a.others))).astype(int)
    exposed = a[a.adopting >= 2]
    none = a[a.adopting == 0]
    return dict(
        n=len(a),
        exposed=len(exposed),
        unexposed=len(none),
        days=int(exposed.first_date.nunique()),
        additions=int(exposed.added.sum()),
        common=contrast(exposed, none, "added", ["boro", *time]),
        similar_volume=contrast(exposed, none, "added", ["boro", *time, "volume"]),
    )


def analyze(d):
    d = d.assign(age_band=np.searchsorted([3, 7, 14, 28, 56], d.opening_age))
    stable = d[(d.kind == "stable") & d.stable_amount]
    direct = stable[stable.gross_change.lt(0.0) & ~stable.prior_waiver]
    answers = dict(campaigns=coordinated(d))
    for label in NAMES:
        first = d[d.kind == label].drop_duplicates("listing_id", keep="first")
        small = np.log(1.25)
        a = first[first.gross_change.abs() <= small]
        b = stable[stable.gross_change.abs() <= small]
        range_all = Sensitivity.make(first, stable).report()
        score = matched(first, stable)
        np.testing.assert_allclose(
            range_all["bounds"][1]["ratio"], score["ratio"]["mean"], atol=1.0e-10
        )
        result = answers[label] = dict(
            whole=range_all,
            aged=Sensitivity.make(first, stable, [*MATCH, "age_band"]).report(),
            trimmed=Sensitivity.make(a, b).report(),
        )
        result["by_date"] = {
            str(pd.Timestamp(k).date()): len(group)
            for k, group in first.groupby("first_date")
        }
        result["without_date"] = {}
        for day in sorted(first.first_date.unique()):
            held = first[first.first_date != day]
            case = Sensitivity.make(held, stable)
            result["without_date"][str(pd.Timestamp(day).date())] = case.range(1.0)[
                "ratio"
            ][0]
        if label == "introduced":
            result["vs_price_cut"] = contrast(first, direct, "effective_change", MATCH)
    return answers


def run(work: Path):
    path = work / "quotes.parquet"
    verify(path, load(HERE / "captures.json")["sha256"])
    d, _ = events(pd.read_parquet(path))
    result = analyze(d)
    dump(work / "selection.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=WORK)
    print(run(ap.parse_args().work)["campaigns"])
