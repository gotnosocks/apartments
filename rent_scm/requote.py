"""Observed gross and effective changes on the same ad, matched to stable-term quotations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import dump, load
from .incremental import influence_ratio, interval
from .prepare import WORK, verify

HERE = Path(__file__).with_name("results")
MATCH = ["boro", "from_date", "first_date", "prior_waiver"]
NAMES = ("introduced", "removed", "larger", "smaller")


def events(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    a = rows.sort_values(["listing_id", "obs"], ignore_index=True).copy()
    if (
        a.duplicated(["listing_id", "obs"]).any()
        or not (a.groupby("listing_id").cumcount() + 1 == a.obs).all()
    ):
        raise ValueError("Incomplete or duplicated response sequence")
    key = a.listing_id
    for col in ("first_date", "last_date", "day", "posted"):
        a[col] = pd.to_datetime(a[col])

    def shift(x, which=1):
        return x.groupby(key, sort=False).shift(which)

    past = shift(a.seen_until.groupby(key, sort=False).cummax())
    future = shift(a.first_seen, -1)
    ordered = ((past < a.first_seen) | past.isna()) & (
        (future > a.seen_until) | future.isna()
    )
    positive = a.waiver.fillna(0) > 0
    valid = a.waiver.fillna(0).eq(0) | (positive & (a.term > a.waiver))
    a["cost"] = -np.log1p(-(a.waiver / a.term).where(positive & valid, 0.0))
    a["effective"] = a.price * np.exp(-a.cost)
    a["agrees"] = np.where(
        positive,
        (a.displayed_net - a.effective).abs() <= 1.0,
        a.displayed_net.isna()
        | a.displayed_net.eq(0)
        | (a.displayed_net - a.price).abs().le(1.0),
    )
    active = a.status.eq("ACTIVE")
    quote = (
        ordered & active & valid & a.price.between(750, 50000) & (a.first_date >= a.day)
    )
    gap = a.first_seen - shift(a.seen_until)
    usable = quote & shift(quote).eq(True) & (gap > 0) & (gap <= 8 * 86400)
    a["from_date"] = shift(a.last_date)
    a["prior_waiver"] = shift(positive).eq(True)
    a["exact"] = a.agrees & shift(a.agrees).eq(True)
    a["same_run"] = a.posted.eq(shift(a.posted))
    a["gap_days"] = gap / 86400.0
    a["amount"] = a.cost - shift(a.cost)
    a["gross_change"] = np.log(a.price.where(quote) / shift(a.price.where(quote)))
    a["effective_change"] = a.gross_change - a.amount
    a["net_distance"] = (a.effective - shift(a.effective)).abs()
    a["previous"] = shift(a.gross_change.where(usable))
    a["previous_waiver"] = shift(a.amount.where(usable))
    a["from_offer"] = shift(a.price)
    a["old_effective"] = shift(a.effective)
    a["opening_age"] = (a.from_date - a.day).dt.days
    a["kind"] = np.select(
        [
            ~a.prior_waiver & positive,
            a.prior_waiver & ~positive,
            a.amount > 1.0e-10,
            a.amount < -1.0e-10,
        ],
        NAMES,
        default="stable",
    )
    a["stable_amount"] = (~positive) | (
        shift(a.waiver).eq(a.waiver) & shift(a.term).eq(a.term)
    )
    use = a[usable].copy().reset_index(drop=True)
    if not np.isfinite(use[["amount", "gross_change", "effective_change"]]).all().all():
        raise ValueError("Inconsistent quotes")
    info = dict(
        records=len(a),
        ambiguous=int((~ordered).sum()),
        active_pairs=int((active & shift(active).eq(True)).sum()),
        eligible=len(use),
        ads=int(use.listing_id.nunique()),
        days=int(use.first_date.nunique()),
        snapshots_agree=int(use.exact.sum()),
        same_run=int(use.same_run.sum()),
    )
    return use, info


def matched(
    treated: pd.DataFrame, stable: pd.DataFrame, key="gross_change", cells=None
) -> dict:
    """Average changes relative to the dated control mean, preserving the treated composition."""
    cells = MATCH if cells is None else cells
    g = pd.concat(
        [treated.assign(treated=1), stable.assign(treated=0)], ignore_index=True
    )
    g = g[g[key].notna()].copy()
    groups = g.groupby(cells)
    n1 = groups.treated.transform("sum")
    n0 = groups.treated.transform("size") - n1
    g = g[(n1 > 0) & (n0 > 0)].copy().reset_index(drop=True)
    flag = g.treated.eq(1)
    out = dict(
        n=int(flag.sum()),
        controls=int((~flag).sum()),
        buildings=int(g.bid.nunique()),
        overlap_cells=int(g.groupby(cells).ngroups),
    )
    if out["n"] < 3 or g.bid.nunique() < 2 or g.area.nunique() < 2:
        return out
    z = flag.to_numpy(dtype=float)
    p = g.groupby(cells).treated.transform("mean").to_numpy()
    y = g[key].to_numpy()
    control = (
        g[key].where(~flag).groupby([g[k] for k in cells]).transform("mean").to_numpy()
    )
    net = (z - (1 - z) * p / (1 - p)) * (y - control)
    # Ratio scores include the empirical treated mix and uncertainty in both
    # the matched controls and the change of concession.
    exposure = z * g.amount.to_numpy()
    out["comparison_mean"] = float(control[flag].mean())
    out["change"] = interval(influence_ratio(net, z), g)
    out["waiver"] = interval(influence_ratio(exposure, z), g)
    out["ratio"] = interval(influence_ratio(net, exposure), g)
    out["net_change"] = (
        interval(influence_ratio(net - exposure, z), g)
        if key == "gross_change"
        else None
    )
    return out


def summarize(t: pd.DataFrame, stable: pd.DataFrame) -> dict:
    n = len(t)
    result = dict(n=n, buildings=int(t.bid.nunique()), agreement=int(t.exact.sum()))
    if n < 3 or t.bid.nunique() < 2 or t.area.nunique() < 2:
        return result
    same = t.gross_change.eq(0.0)
    net = t.net_distance.le(1.10)
    result.update(
        unchanged=int(same.sum()),
        near_net=int(net.sum()),
        joint_count=int((same & net).sum()),
        raised=int((t.gross_change > 0).sum()),
        lowered=int((t.gross_change < 0).sum()),
        median_gap=float(t.gap_days.median()),
        median_age=float(t.opening_age.median()),
        gross_unchanged=interval(same.to_numpy(dtype=float), t),
        effective_same=interval(net.to_numpy(dtype=float), t),
        gross=interval(t.gross_change.to_numpy(), t),
        effective=interval(t.effective_change.to_numpy(), t),
        waiver=interval(t.amount.to_numpy(), t),
        ratio=interval(
            influence_ratio(t.gross_change.to_numpy(), t.amount.to_numpy()), t
        ),
        matched=matched(t, stable),
        prior_gross=matched(t, stable, "previous"),
        prior_terms=matched(t, stable, "previous_waiver"),
    )
    return result


def diagnose(work: Path) -> dict:
    path = work / "quotes.parquet"
    verify(path, load(HERE / "captures.json")["sha256"])
    d, info = events(pd.read_parquet(path))
    results = dict(audit=info)
    for key, selector in (
        ("all", np.ones(len(d), bool)),
        ("consistent", d.exact),
        ("same_run", d.same_run & d.exact),
        ("short", d.exact & (d.gap_days <= 3)),
    ):
        group = results[key] = {}
        prior = d[selector]
        stable = prior[(prior.kind == "stable") & prior.stable_amount]
        for label in NAMES:
            treated = prior[prior.kind == label].drop_duplicates(
                "listing_id", keep="first"
            )
            group[label] = summarize(treated, stable)
    dump(work / "requote.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    print(diagnose(args.work)["audit"])
