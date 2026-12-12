"""Query nominal offers, concessions, and paired rate scenarios. All amounts are monthly dollars."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import ending, terms
from .condition import Evidence
from .contract import Contract, log_bounds
from .evaluate import load
from .formula import cdf, schedule
from .gross import fitted
from .index import DATE
from .nominal import Prices, natural
from .prepare import WORK, verify
from .prior import eligible
from .rule_fit import base, locked
from .sorting import posterior
from .sticker import strata
from .terms import PAID, TERM

HERE = Path(__file__).with_name("results")
COLUMNS = """listing_id day bid uid boro beds baths sqft gap property_n3650
rent_mu rent_scale net_mu net_scale p_change""".split()


def files() -> dict:
    def key(name, field="sha256"):
        return load(HERE / (name + ".json"))[field]

    return {
        "prices/last.parquet": key("prior_snapshot", "files")["last.parquet"],
        "prices/grid.json": key("grid_fit"),
        "prices/tilt.json": key("ending_fit"),
        "prices/package.json": key("contract_fit"),
        "prices/behavior.json": key("alignment_fit"),
        "prices/gross.json": key("gross_fit"),
        "prices/replay.parquet": key("grid_test"),
        "prices/replay_endings.parquet": key("ending_test", "replay"),
        "prices/replay_contracts.parquet": key("contract_test", "replay"),
        "prices/endings.parquet": key("ending_fit", "snapshot"),
        "prices/contracts.parquet": key("contract_fit", "snapshot"),
        "one_year.json": key("rule_fit"),
    }


def read(work, name, listing=None):
    member = "prices/" + name + ".parquet"
    verify(work / member, files()[member])
    filters = [("listing_id", "=", listing)] if listing is not None else None
    return pd.read_parquet(work / member, filters=filters, use_threads=False)


def replay(work: Path, listing: int | None = None) -> pd.DataFrame:
    f = read(work, "replay", listing)
    if f.empty or len(f) != (1 if listing is not None else 81050):
        raise ValueError("Choose a listing in the July–November 2026 replay")
    for key in ("replay_endings", "replay_contracts"):
        d = read(work, key, listing)
        if not f.listing_id.equals(d.listing_id):
            raise ValueError("Misaligned price history")
        f = pd.concat([f, d.drop(columns="listing_id")], axis=1)
    return f


def extend(work: Path, predictions: pd.DataFrame) -> pd.DataFrame:
    """Attach lagged information to an indexed batch. Never accept source prices as predictors."""
    missing = set(COLUMNS) - set(predictions)
    if missing:
        raise ValueError(f"Supply nowcast forecasts, missing {sorted(missing)}")
    f = predictions[COLUMNS].reset_index(drop=True).copy()
    f["day"] = pd.to_datetime(f.day)
    if (
        f.empty
        or not f.day.eq(DATE).all()
        or not f.listing_id.is_unique
        or f[["listing_id", "bid", "uid", "boro"]].isna().any().any()
        or not f.boro.isin(["manhattan", "brooklyn", "queens"]).all()
    ):
        raise ValueError(f"Use the {DATE} index with unique ads in the three boroughs")
    f = eligible(f, read(work, "last"))
    if ((f.prior_gap != f.gap) & f.prior_gap.notna()).any():
        raise ValueError("Forecast and last offer index refer to different histories")
    for key, columns in [("endings", ending.COLS), ("contracts", terms.COLS)]:
        h = read(work, key)
        f = f.merge(h, how="left", on="bid", validate="m:1")
        f[columns] = f[columns].fillna(0).astype(np.int32)
    return f


def budget_probability(
    f: pd.DataFrame, cal: dict, c: Contract, budget: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact probability of not exceeding a dollar-and-cent budget, before observing any prices."""
    if not 0 < budget <= 1.0e7 or not np.isclose(
        budget * 100, round(budget * 100), rtol=0.0, atol=1e-7
    ):
        raise ValueError("Budget must be positive and rounded to cents")
    cents = round(budget * 100)
    a = (c.law.atom * (c.law.points <= budget)).sum(axis=1)
    points, atom = c.net_atoms(whole_dollars=False)
    b = (atom * (points <= budget)).sum(axis=1)
    threshold = log_bounds(np.asarray(cents // 100))
    for ix, q, m, s in strata(f, cal, "rent"):
        p = cdf(q, (threshold - m[:, None]) / s[:, None])
        a[ix] += (c.law.weights[ix] * p).sum(axis=1)
    max_gross = ((2 * cents + 1) * TERM - 1) // (200 * PAID)
    edge = log_bounds(max_gross)
    for ix, q, _, _ in strata(f, cal, "net"):
        z = (edge[None, :, :] - c.gross_mu[ix, :, None]) / c.scale[ix, None, None]
        b[ix] += np.einsum("ij,ijk,ik->i", c.prob[ix], cdf(q, z), c.law.weights[ix])
    return a.clip(0.0, 1.0), b.clip(0.0, 1.0)


def remove_discount(draws: Prices, offset: float) -> Prices:
    """Offset is the fraction of lost log concessions restored by a gross price cut."""
    if not 0 <= offset <= 1:
        raise ValueError("Specify an offset from zero through one")
    revised = draws.gross * (draws.net / draws.gross) ** offset
    amount = np.maximum(1.0, np.floor(revised + 0.5))
    return Prices(
        draws.opening,
        amount,
        amount,
        np.zeros_like(draws.term),
        draws.copied,
        draws.formula,
    )


def replace_rate(
    f: pd.DataFrame, p: Prices, rate: float, attribution: float, rng
) -> Prices:
    """Preserve rounding ranks, including when the opening amount revealed the formula bin."""
    if (
        not -20.0 <= rate <= 20.0
        or not 0 <= attribution <= 1
        or len(f) != len(p.net)
        or not f.annual.all()
    ):
        raise ValueError(
            "Requires one-year repeats, a percentage in [−20,20] and attribution in [0,1]"
        )
    active = p.formula & (rng.random(p.net.shape) < attribution)
    old = f.prev_gross.to_numpy(dtype=float)[:, None]
    factor = 1.0 + schedule(f)[:, None] / 10000.0
    low = np.maximum(old - 0.5, (p.opening - 0.5) / factor)
    high = np.minimum(old + 0.5, (p.opening + 0.5) / factor)
    if (high[active] <= low[active]).any():
        raise ValueError("Infeasible scheduled opening")
    reference = low + (high - low) * rng.random(p.net.shape)
    proposed = np.floor(reference * (1 + rate / 100.0) + 0.5)
    values = [np.where(active, proposed, v) for v in (p.opening, p.gross, p.net)]
    return Prices(*values, p.term, p.copied, p.formula)


def describe(p: Prices, budget: float | None) -> dict:
    ans = {}
    for name, v in (("opening", p.opening), ("gross", p.gross), ("net", p.net)):
        q = np.quantile(v, [0.1, 0.5, 0.9], method="inverted_cdf")
        ans[name] = dict(
            p10=float(q[0]), p50=float(q[1]), p90=float(q[2]), mean=float(v.mean())
        )
        if budget is not None:
            ans[name]["within_budget"] = float((v <= budget).mean())
    return dict(
        **ans,
        discount_probability=float((p.gross > p.net).mean()),
        same_gross=float((p.gross == p.opening).mean()),
        same_net=float((p.net == p.opening).mean()),
        lower_net=float((p.net < p.opening).mean()),
    )


@dataclass
class Model:
    cal: dict
    rule: dict
    grid: dict
    spec: dict
    joint: dict

    @classmethod
    def load(cls, work: Path = WORK):
        cal, _ = base(work)
        return cls(cal, locked(work), *fitted(work))

    def law(self, f):
        return Contract.make(f, self.cal, self.grid, self.rule, self.spec)

    def forecast(self, f: pd.DataFrame, budget: float | None = None) -> pd.DataFrame:
        c = self.law(f)
        out = f[["listing_id", "day", "annual"]].copy()
        out["prob_schedule"] = c.law.atom[:, 1:].sum(axis=1)
        out["prob_copy"] = c.law.atom[:, 0]
        out["prob_discount"] = c.discount
        for key, q in (
            ("opening", c.law.quantiles(f, self.cal, "rent")),
            ("net", c.net_quantiles(f, self.cal)),
        ):
            for j, p in enumerate((10, 50, 90)):
                out[f"{key}_dollar_p{p}"] = q[:, j]
        if budget is not None:
            out["budget"] = budget
            a, n = budget_probability(f, self.cal, c, budget)
            out["opening_within_budget"] = a
            out["net_within_budget"] = n
        return out

    def query(
        self,
        f: pd.DataFrame,
        *,
        draws: int = 50000,
        seed: int = 4818,
        known: float | None = None,
        budget: float | None = None,
        rate: float | None = None,
        attribution: float | None = None,
        offset: float | None = None,
    ) -> dict:
        if len(f) != 1 or not 100 <= draws <= 500000:
            raise ValueError("Need one ad and between 100 and 500,000 draws")
        if (rate is None) != (attribution is None) or (
            rate is not None and offset is not None
        ):
            raise ValueError(
                "Use either a rate and attribution together or a concession offset"
            )
        c = self.law(f)
        rng = np.random.default_rng(seed)
        ans = dict(
            listing_id=int(f.listing_id.iloc[0]),
            day=str(pd.Timestamp(f.day.iloc[0]).date()),
            draws=draws,
            annual_repeat=bool(f.annual.iloc[0]),
            unit="USD per month",
            scope="An advertised offer. No determination of legal status or paid rent.",
        )
        if budget is not None:
            if (
                not 0 < budget <= 1.0e7
                or abs(budget * 100 - round(budget * 100)) > 1.0e-7
            ):
                raise ValueError("Expected positive budget in dollars and cents")
            ans["budget"] = budget
        if known is None:
            ans["information"] = "before opening"
            table = self.forecast(f, budget).drop(
                columns=["listing_id", "day", "annual"]
            )
            ans["exact"] = table.iloc[0].to_dict()
            p = natural(f, self.cal, c, self.joint, draws, rng)
        else:
            if not 750 <= known <= 50000:
                raise ValueError("Opening outside the advertised cohort")
            ans["information"] = "given natural opening"
            e = Evidence.build(
                f, self.cal, c, self.joint, np.array([known], dtype=float)
            )
            copy, formula = e.branch()
            low, high = posterior(f.assign(rent=known), self.cal, c)
            ans["exact"] = dict(
                prob_copy=float(copy[0]),
                prob_schedule=float(formula[0]),
                prob_discount=float((low + (high - low) * self.joint["sorting"])[0]),
                opening_probability=float(e.price_likelihood[0]),
            )
            p = e.draw(c, self.joint, draws, rng)
        ans["natural_draws"] = describe(p, budget)
        if rate is not None:
            alt = replace_rate(f, p, rate, attribution, rng)
            ans["action"] = dict(
                type="substitute annual formula rate",
                baseline_percent=float(schedule(f)[0] / 100),
                scenario_percent=rate,
                attribution=attribution,
                scope="Only responding formula draws change",
            )
        elif offset is not None:
            alt = remove_discount(p, offset)
            ans["action"] = dict(
                type="remove recorded discount",
                gross_offset=offset,
                scope="Only draws with a discounted gross offer change",
            )
        else:
            return ans
        ans["alternative_draws"] = describe(alt, budget)
        delta = alt.net - p.net
        ans["paired_change"] = dict(
            opening=float((alt.opening - p.opening).mean()),
            gross=float((alt.gross - p.gross).mean()),
            net=float(delta.mean()),
            probability_net_changes=float((delta != 0).mean()),
            mcse_mean_net=float(delta.std(ddof=1) / np.sqrt(draws)),
        )
        return ans


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument(
        "--batch",
        type=Path,
        help="Dec 12 indexed nowcast output. Omit for the July–November replay.",
    )
    choose = ap.add_mutually_exclusive_group(required=True)
    choose.add_argument("--listing", type=int)
    choose.add_argument(
        "--out", type=Path, help="Write exact marginal prices for every input row"
    )
    ap.add_argument("--budget", type=float)
    ap.add_argument(
        "--known-opening", type=float, help="Natural, observed opening amount"
    )
    ap.add_argument("--draws", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=4818)
    ap.add_argument(
        "--rate",
        type=float,
        help="Replacement annual rate in percent. Use 3 for three percent.",
    )
    ap.add_argument(
        "--attribution", type=float, help="Fraction of scheduled draws that respond"
    )
    ap.add_argument("--remove-discount", action="store_true")
    ap.add_argument(
        "--offset",
        type=float,
        help="Fraction of the lost waiver offset through the nominal gross",
    )
    args = ap.parse_args()
    if args.remove_discount != (args.offset is not None):
        ap.error("Use --remove-discount and --offset together")
    if args.out and (
        args.out.exists()
        or args.remove_discount
        or any(t is not None for t in (args.known_opening, args.rate, args.attribution))
    ):
        ap.error(
            "Use a new output path and no single-listing actions for a batch forecast"
        )
    model = Model.load(args.work)
    if args.batch:
        f = extend(args.work, pd.read_parquet(args.batch))
        if args.listing is not None:
            f = f[f.listing_id == args.listing].reset_index(drop=True)
    else:
        f = replay(args.work, args.listing)
    if args.out:
        model.forecast(f, args.budget).to_parquet(
            args.out, index=False, compression="zstd"
        )
        print("Scored", len(f), "ads at", args.out)
    else:
        result = model.query(
            f,
            draws=args.draws,
            seed=args.seed,
            known=args.known_opening,
            budget=args.budget,
            rate=args.rate,
            attribution=args.attribution,
            offset=args.offset,
        )
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
