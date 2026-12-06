"""The deals table of a drift fit on a market dataset, and a check of what a low ask means.

    python -m rentfrontier.drift_deals deals RUN --ads ADS.parquet --registry REGISTRY.parquet --out DIR
    python -m rentfrontier.drift_deals validate RUN --ads ADS.parquet --out FILE.json [--texts ...]
    python -m rentfrontier.drift_deals texts RUN --out TEXTS.parquet
    python -m rentfrontier.drift_deals publish RUN --out DIR [--texts TEXTS.parquet] ...

`deals` reads a run on the `market` split of a `rentfrontier.market` dataset. Its held-out
rows are the ads on the market on the scoring day. For each one the table gives the ask, the
model's predictive median and intervals for the ad's final ask in dollars (the roots of the
predictive cdf, `rentfrontier.drift_quantiles`; `--sampled` draws them as before), and
- `below_share`: the share of the predictive distribution under the ask. An ask at 0.05
  is lower than 95% of what the model expects for this apartment on that day;
- `discount_pct`: how far the ask sits under the predictive median, in percent of the ask;
- `page_price`: the rent the ad's own page shows. The dataset's ask is net of free months,
  so for an ad with a concession the page shows more than the ask;
- `unit_ads`: the unit's ads in the training rows. A unit with earlier ads carries its own
  level, so its range is narrower than a new unit's;
- `prev_ask`, `prev_day`: the ask and day of the unit's previous ad in the run's own dataset,
  the latest training row of the same building and unit_id dated strictly before the ad
  (`rentfrontier.drift_previous.previous`). Missing where the unit has none. The page
  draws it as a ring on the ad's range;
- `cautions`: reasons the ask may be low that the model does not know, as the codes of
  `rentfrontier.cautions`. They change no score. The ones read from an ad's text need
  `--texts`, the table `texts` writes: each ad's own description from the pipeline's
  records file, which must be the build the run's dataset was made from. `deposit_net`
  reads the flat security deposit the table keeps from the same record (NaN where the
  record has none, which marks no ad). A table written before 2026-11-21 has no deposit
  column and is refused.
The table is sorted by `below_share`. It is written as deals.parquet and deals.json.

A low ask can mark a bargain or a flaw the ad does not state. `validate` measures which, on
a run whose held-out rows have final asks (a backtest dataset, or the latest split): it places
each ad's first ask in the predictive distribution, a distribution fitted without that ad,
and reports by tenth of that position how long the ads stayed on the market and how their
asks changed before they closed. If ads placed low are taken quickly and seldom cut, the
market agrees that they were cheap.

The model's asks are net of free months and an ad's price history is gross, so `validate`
first puts the first ask of an ad with free months on the net basis, by the ratio of the
ad's final net ask to the rent its page shows (`first_net`). Until 2026-11-10 it compared
the gross first ask with the net final ask, which counted every such ad as cut and placed
it too high: the top tenth's share cut read 79% where it is 60%.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import cautions as cautions_module
from . import drift_building_bedtext_layout as layout
from . import drift_previous, drift_score
from . import run as run_module
from .b0data import sha256

AD_FIELDS = (
    "listing_id",
    "page",
    "square_feet",
    "page_price",
    "months_free",
    "days_on_market",
    "first_day",
    "first_ask",
    "status",
    "off_day",
)
ORDINAL = {1: "st", 2: "nd", 3: "rd"}


def title_address(label) -> str:
    """'134 WEST 23 STREET, New York, NY, USA' as '134 West 23rd Street'."""
    if not isinstance(label, str) or not label:
        return ""
    words = label.split(",")[0].title().split()

    def ordinal(w, i):
        if i == 0 or not w.isdigit():
            return w
        n = int(w)
        return w + ("th" if 10 <= n % 100 <= 20 else ORDINAL.get(n % 10, "th"))

    return " ".join(ordinal(w, i) for i, w in enumerate(words))


def unit_label(page) -> str:
    """The unit's label from its page URL: '.../6b' as '6B'."""
    if not isinstance(page, str) or "/" not in page:
        return ""
    return re.sub(r"[?#].*$", "", page.rstrip("/").rsplit("/", 1)[1]).upper()


def _dataset(run_dir: Path) -> Path:
    dataset = drift_score.dataset_dir(run_dir)
    if dataset is None:
        raise SystemExit(
            f"the dataset of {run_dir} is not on this machine, or its rows changed"
        )
    return dataset


def _held_frame(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    frame = pd.read_parquet(_dataset(run_dir) / "rows.parquet")
    held = np.load(run_dir / "posterior.npz")["heldout"]
    return frame, frame[held].reset_index(drop=True), held


def _market_mask(
    run_dir: Path, frame: pd.DataFrame, held: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For a `unified` split, separate active market ads (`open`) from closed eval ads.

    Returns `(target_mask_in_frame, target_mask_in_held)`. On a `market` split, every
    held-out row is an open ad so `target_mask_in_held` is all True."""
    record = json.loads((run_dir / "result.json").read_text())
    held_b = np.asarray(held, bool)
    if record.get("split") in ("unified", "onefit") and "open" in frame:
        is_open = frame.open.to_numpy(bool)
        return held_b & is_open, is_open[held_b]
    return held_b, np.ones(int(held_b.sum()), bool)


def _ads(ads: Path, listing_ids) -> pd.DataFrame:
    a = pd.read_parquet(ads, columns=list(AD_FIELDS))
    a = a.assign(listing_id=a.listing_id.astype(str)).drop_duplicates()
    if a.listing_id.duplicated().any():
        raise SystemExit(f"{ads} has rows that disagree for one listing")
    return a.set_index("listing_id").reindex(pd.Index(listing_ids).astype(str))


def _raised(frame, held, ads: Path, final: bool = False) -> np.ndarray:
    """`cautions.raised` for the held-out rows, on the dataset's market day. A market
    dataset has one row per ad at its ask on that day, so every row's `latest_ask` is
    knowable then. A backtest dataset keeps each open ad's final ask (`final` true), which
    was not knowable on the day, so there an open ad counts at its first ask and marks no
    building. First asks and opening days come from `ads`. A first ask is gross and
    `latest_ask` is net of free months, so an ad with free months needs a larger rise to
    count: the rule can miss such an ad and cannot mark one wrongly."""
    near = frame.building.isin(set(frame.building[held])).to_numpy()
    f = frame[near]
    a = _ads(ads, f.listing_id)
    first = a.first_ask.to_numpy(float)
    ask = f.latest_ask.to_numpy(float)
    if final:
        ask = np.where(np.asarray(held, bool)[near], first, ask)

    def naive(days):
        return pd.DatetimeIndex(pd.to_datetime(np.asarray(days), utc=True)).tz_localize(
            None
        )

    marks = cautions_module.raised(
        f.building.to_numpy(),
        f.unit_id.to_numpy(),
        f.listing_id.astype(str).to_numpy(),
        naive(a.first_day),
        first,
        ask,
        naive(frame.price_at).max(),
    )
    return marks[np.asarray(held, bool)[near]]


def _raised_asof_first_day(frame, held, eval_mask, ads: Path) -> np.ndarray:
    """Leak-free per-ad `cautions.raised` for closed held-out rows spanning multiple years:
    each evaluated ad is marked if its building had a training ad (`~held`) with a known unit
    opened in the prior `cautions.RAISE_DAYS` days that rose `cautions.RAISE` or more above
    its first ask. No held-out row marks any building."""
    held_b = np.asarray(held, bool)
    eval_b = np.asarray(eval_mask, bool)
    near_blds = set(frame.building[eval_b])
    near = frame.building.isin(near_blds).to_numpy()
    f = frame[near]
    a = _ads(ads, f.listing_id)
    first = a.first_ask.to_numpy(float)
    ask = f.latest_ask.to_numpy(float)
    days = (
        pd.DatetimeIndex(pd.to_datetime(a.first_day, utc=True)).tz_localize(None).asi8
    )
    train_local = ~held_b[near]
    up = (
        train_local
        & (first > 0)
        & (ask >= first * (1 + cautions_module.RAISE) - 1e-9)
        & pd.notna(f.unit_id.to_numpy(object))
        & (days != pd.NaT.value)
    )
    by_bld: dict[str, np.ndarray] = {}
    if up.any():
        u_df = pd.DataFrame({"b": f.building.to_numpy()[up], "d": days[up]})
        for b, grp in u_df.groupby("b", sort=False):
            by_bld[b] = np.sort(grp["d"].to_numpy())
    win_ns = int(pd.Timedelta(days=cautions_module.RAISE_DAYS).value)
    eval_local = eval_b[near]
    eval_blds = f.building.to_numpy()[eval_local]
    eval_days = days[eval_local]
    out = np.zeros(len(eval_blds), bool)
    for idx, (b, d) in enumerate(zip(eval_blds, eval_days)):
        arr = by_bld.get(b)
        if arr is None or d == pd.NaT.value:
            continue
        lo = np.searchsorted(arr, d - win_ns, side="left")
        hi = np.searchsorted(arr, d, side="right")
        if hi > lo:
            out[idx] = True
    return out


def _thin(run_dir: Path, frame, held, target: np.ndarray | None = None) -> np.ndarray:
    """`cautions.thin_level` for the held-out rows: the posterior mean of the level of
    each one's building (`drift_diagnostics.levels`) and the building's count of training
    rows, one per ad and every unit's. A held-out row's ask reaches neither. A run that
    keeps no building levels marks none; one whose levels can't be matched to its
    buildings is refused."""
    # `drift_diagnostics` imports this module.
    from . import drift_diagnostics

    held = np.asarray(held, bool)
    eval_mask = held if target is None else np.asarray(target, bool)
    if "kept/bld" not in np.load(run_dir / "posterior.npz"):
        return np.zeros(int(eval_mask.sum()), bool)
    record = json.loads((run_dir / "result.json").read_text())
    building = frame.building.astype(str)
    levels, why = drift_diagnostics.levels(run_dir, record, building.to_numpy())
    if levels is None:
        raise SystemExit(f"no thin_level caution for {run_dir.name}: {why}")
    counts = building[~held].value_counts()
    b = building[eval_mask]
    return cautions_module.thin_level(
        b.map(levels.level).to_numpy(float), b.map(counts).fillna(0).to_numpy(float)
    )


def texts(run_dir: Path, records: dict | None = None) -> pd.DataFrame:
    """Each held-out ad's own description and flat security deposit
    (`descriptions.record_descriptions`) from the checked records file `records`, by
    default the pipeline's newest clean build. A build other than the one the run's
    dataset was made from is refused: its ads are not these."""
    from . import api_records, descriptions

    records = records or api_records.records_file()
    market = _manifest(run_dir)
    if records["ads"]["sha256"] != market["ads_sha256"]:
        raise SystemExit(
            f"the records file {records['path']} is of another build than the dataset of "
            f"{run_dir.name} (its ads file is not {market['ads']})"
        )
    frame, h, held = _held_frame(run_dir)
    _, keep_h = _market_mask(run_dir, frame, held)
    h = h[keep_h].reset_index(drop=True)
    table = descriptions.record_descriptions(records, set(h.listing_id.astype(str)))
    # The table carries its build, so `deals` can refuse the texts of another run's ads.
    return (
        table.rename_axis("listing_id")
        .reset_index()
        .assign(ads_sha256=market["ads_sha256"])
    )


def _cautions(
    frame,
    h,
    held,
    unit_key,
    texts: Path | None,
    ads_sha: str,
    a,
    raised,
    thin,
    target: np.ndarray | None = None,
) -> tuple[list, int | None, int | None]:
    """Each held-out row's caution codes, how many of the rows have a text and how many
    a flat security deposit (both None without `texts`). `a` holds the rows' ads, which
    `cautions.net_ask` and `cautions.deposit_net` read, `raised` marks the rows
    `cautions.raised` found and `thin` those `cautions.thin_level` found. `texts` must be
    the table `texts` wrote for the build whose ads file has the SHA-256 `ads_sha`."""
    eval_mask = np.asarray(held if target is None else target, bool)
    known = frame.unit_id.notna().to_numpy()
    counts = frame.bedrooms[known].groupby(unit_key[known]).nunique()
    varied = unit_key[eval_mask].map(counts).fillna(0) > 1
    # The dataset starts a new piece of a unit, "~1", "~2", where its ads' bedroom count
    # changes (`data.split_unit_histories`), and the model reads a piece as an apartment
    # with no history. Across the pieces of one apartment a difference of one bedroom is
    # common and says little (962 of the 6,774 market ads of 2026-11-09 sit in an apartment
    # whose pieces differ at all, no more often near the top of the table than elsewhere);
    # a difference of `PIECES_APART` or more is a caution. A piece a review split off
    # ("~review-") is another apartment.
    whole = unit_key.str.replace(PIECE, "", regex=True)
    beds = frame.bedrooms[known].groupby(whole[known])
    apart = whole[eval_mask].map(beds.max() - beds.min()).fillna(0) >= PIECES_APART
    varied = (varied | apart).to_numpy() & known[eval_mask]
    # An ad coding more bedrooms or more baths than the latest training ad of its
    # apartment, the pieces of a split unit read together (`layout.changes`).
    marks = layout.changes(frame, ~np.asarray(held, bool))[eval_mask]
    more = (marks[:, MORE_ROOMS] > 0).any(axis=1)
    flagged = (
        h.income_restricted.fillna(False).astype(bool).to_numpy()
        if "income_restricted" in h
        else np.zeros(len(h), bool)
    )
    off = (h.status.astype(str) == cautions_module.OFF_MARKET).to_numpy()
    described, with_text = [None] * len(h), None
    deposit, with_deposit = np.full(len(h), np.nan), None
    if texts is not None:
        t = pd.read_parquet(texts)
        if set(t.get("ads_sha256", [None])) != {ads_sha}:
            raise SystemExit(f"{texts} was not written for the ads of this run")
        t = t.assign(listing_id=t.listing_id.astype(str)).drop_duplicates("listing_id")
        described = (
            t.set_index("listing_id").description.reindex(h.listing_id.astype(str))
        ).tolist()
        with_text = sum(isinstance(d, str) and bool(d.strip()) for d in described)
        if not with_text:
            raise SystemExit(f"{texts} has no text for any ad of the run")
        # A table written before the deposit was kept would mark no ad, silently.
        if "deposit" not in t:
            raise SystemExit(
                f"{texts} has no deposit column; write it again with drift_deals texts"
            )
        deposit = (
            t.set_index("listing_id")
            .deposit.astype(float)
            .reindex(h.listing_id.astype(str))
            .to_numpy()
        )
        with_deposit = int(np.isfinite(deposit).sum())
    first, page, free = a.first_ask, a.page_price, a.months_free
    net = cautions_module.net_ask(first, page, free)
    grossed = cautions_module.deposit_net(deposit, first, page, free)
    out = []
    for text, income, beds, grew, away, netted, by_deposit, rose, bare in zip(
        described, flagged, varied, more, off, net, grossed, raised, thin
    ):
        codes = cautions_module.from_text(text)
        # The dataset's flag stands in only where there is no text to read.
        unread = not (isinstance(text, str) and text.strip())
        codes += ["income"] * bool(income and unread) + ["beds"] * bool(beds)
        codes += ["rooms_up"] * bool(grew)
        codes += ["net_ask"] * bool(netted)
        codes += ["deposit_net"] * bool(by_deposit)
        codes += ["raised"] * bool(rose)
        codes += ["thin_level"] * bool(bare)
        codes += ["off_market"] * bool(away)
        out.append(cautions_module.ordered(codes))
    return out, with_text, with_deposit


def _run_cautions(
    run_dir: Path,
    frame,
    h,
    held,
    a,
    ads: Path,
    texts: Path | None,
    target: np.ndarray | None = None,
    asof_first_day: bool = False,
) -> tuple[list, int | None, int | None]:
    """`_cautions` for the held-out rows `h` of the run at `run_dir`, with `a` their rows
    of the ads table `ads`. `deals` and `validate` both call this, so a backtest's ads
    are cautioned by the rules the published table's are."""
    market = _manifest(run_dir)
    eval_mask = np.asarray(held if target is None else target, bool)
    # The model's unit is the pair of building and unit_id (`drift.unit_index`).
    unit_key = frame.building.astype(str) + "|" + frame.unit_id.astype(str)
    if asof_first_day:
        raised = _raised_asof_first_day(frame, held, eval_mask, ads)
    else:
        raised = _raised(frame, eval_mask, ads, bool(market.get("backtest")))
    return _cautions(
        frame,
        h,
        held,
        unit_key,
        texts,
        market["ads_sha256"],
        a,
        raised,
        _thin(run_dir, frame, held, target=eval_mask),
        target=eval_mask,
    )


def deals(
    run_dir: Path,
    ads: Path,
    registry: Path | None = None,
    texts: Path | None = None,
    exact: bool = True,
) -> pd.DataFrame:
    """One row per ad on the market, lowest `below_share` first. The frame's
    `attrs["ads_with_text"]` is how many of the ads `texts` has a description for, and
    `attrs["ads_with_deposit"]` how many it has a flat security deposit for. The median
    and the bounds solve cdf(q) = p for the cdf `below_share` comes from, so an ask is
    under a bound exactly when its `below_share` is under the bound's level; with `exact`
    false they are sampled (`drift_score.SAMPLES`), as until 2026-11-20."""
    frame, h, held = _held_frame(run_dir)
    target, keep_h = _market_mask(run_dir, frame, held)
    row_sel = None if keep_h.all() else keep_h
    extra = {"rows": row_sel} if row_sel is not None else {}
    res = drift_score.score_run(run_dir, exact=exact, **extra)
    if row_sel is not None:
        h = h[keep_h].reset_index(drop=True)
    a = _ads(ads, h.listing_id)
    q = np.exp(res["q"].astype(float))
    ask = h.latest_ask.to_numpy(float)
    median = np.exp(res["pred"])
    # The model's unit is the pair of building and unit_id (`drift.unit_index`).
    unit_key = frame.building.astype(str) + "|" + frame.unit_id.astype(str)
    train_units = unit_key[~held & frame.unit_id.notna().to_numpy()].value_counts()
    codes, with_text, with_deposit = _run_cautions(
        run_dir, frame, h, held, a, ads, texts, target=target
    )
    prev = drift_previous.previous_columns(frame, target)
    out = pd.DataFrame(
        {
            "listing_id": h.listing_id.astype(str),
            "url": "https://streeteasy.com/rental/" + h.listing_id.astype(str),
            "building": h.building.astype(str),
            "unit": [unit_label(p) for p in a.page],
            "neighbourhood": h.neighbourhood.where(h.neighbourhood.notna(), "").astype(
                str
            ),
            "bedrooms": h.bedrooms.to_numpy(float),
            "full_baths": h.full_baths.to_numpy(float),
            "half_baths": h.half_baths.to_numpy(float),
            "square_feet": a.square_feet.to_numpy(float),
            "status": h.status.astype(str),
            "ask": ask,
            "first_ask": a.first_ask.to_numpy(float),
            "page_price": a.page_price.to_numpy(float),
            "months_free": a.months_free.to_numpy(float),
            "first_day": a.first_day.astype(str).to_numpy(),
            "days_on_market": a.days_on_market.to_numpy(float),
            "prev_ask": prev["prev_ask"],
            "prev_day": prev["prev_day"],
            "model_median": median.round(0),
            "model_lo50": q[:, 3].round(0),
            "model_hi50": q[:, 4].round(0),
            "model_lo80": q[:, 2].round(0),
            "model_hi80": q[:, 5].round(0),
            "model_lo95": q[:, 0].round(0),
            "model_hi95": q[:, 7].round(0),
            "discount_pct": (100 * (median / ask - 1)).round(1),
            "below_share": res["cdf"].round(4),
            "unit_ads": unit_key[target]
            .map(train_units)
            .fillna(0)
            .astype(int)
            .to_numpy(),
            "unit_sd": res["unit_sd"].round(4),
            "cautions": codes,
        }
    )
    if registry is not None:
        reg = pd.read_parquet(
            registry, columns=["building", "label", "latitude", "longitude"]
        )
        reg = (
            reg.drop_duplicates("building").set_index("building").reindex(out.building)
        )
        out["address"] = [title_address(v) for v in reg.label]
        out["latitude"] = reg.latitude.to_numpy(float).round(5)
        out["longitude"] = reg.longitude.to_numpy(float).round(5)
    out = out.sort_values("below_share", kind="stable").reset_index(drop=True)
    out.attrs["ads_with_text"] = with_text
    out.attrs["ads_with_deposit"] = with_deposit
    return out


# The least an ad's net ask can be of the rent its page shows and still be a concession:
# half is six months free in twelve. Below it the two prices are not one ad's.
NET_FLOOR = 0.5
# The end of a unit id that `data.split_unit_histories` gave a later piece of the unit.
PIECE = r"~\d+$"
# The columns of `layout.COLUMNS` that make the rooms_up caution.
MORE_ROOMS = [layout.COLUMNS.index(c) for c in ("ad:beds_up_prev", "ad:baths_up_prev")]
# Bedrooms between two pieces of one apartment that make the beds caution.
PIECES_APART = 2


def first_net(first, final, page, months_free) -> np.ndarray:
    """An ad's first ask on the basis of its final ask. `final` is net of free months and
    `first` and `page`, the rent the ad's page shows, are gross, so an ad with free months
    has its first ask scaled by `final / page`. That reads the concession as there from the
    first day: one added later was a cut in effect, and is not counted as one. It nets with the
    latest coded concession, since the price history holds none
    (`docs/notes/first-net-concessions-2026-11-20.md`).

    An ad with free months whose page price is missing, or not above its net ask, or more
    than twice it, has no basis to compare on and gets NaN."""
    first, final, page = (np.asarray(v, float) for v in (first, final, page))
    free = np.nan_to_num(np.asarray(months_free, float)) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = final / page
    sound = (ratio >= NET_FLOOR) & (ratio < 1)
    return np.where(free, np.where(sound, first * ratio, np.nan), first)


def validate(
    run_dir: Path,
    ads: Path,
    bins: int = 10,
    texts: Path | None = None,
    subset: str = "auto",
) -> dict:
    """By tenth of the first ask's place in the predictive distribution: the ads, their
    median days on the market, the shares whose ask was cut or raised before closing, and the
    median change from first to final ask. The first ask is `first_net`. Also the final asks'
    scores (`drift_score.summary`), and under `without_free_months` the same table over the
    ads with no free months, whose asks need no change of basis.

    On a live market `onefit` run (`backtest` false), `subset="auto"` validates on the closed
    held-out rows (≥1 year old, with complete outcomes) instead of the still-open ads; on a
    backtest dataset or `market` split, it validates on the open ads.

    Under `uncautioned` the same table over the ads with no caution, the ads the Deals
    page lists unless asked for the rest. The cautions are the ones `deals` gives the run's
    table (`_run_cautions`); the tenths are the same, so a row is the uncautioned part of
    the row of `by_first_ask_place` with its `place`. Without `texts`, the table `texts`
    wrote for the run, the cautions read from an ad's text are not made and `texts_read`
    is false."""
    frame, h, held = _held_frame(run_dir)
    record = json.loads((run_dir / "result.json").read_text())
    market = _manifest(run_dir)
    open_target, open_keep_h = _market_mask(run_dir, frame, held)
    use_closed = subset == "closed" or (
        subset == "auto"
        and record.get("split") in ("onefit", "unified")
        and not bool(market.get("backtest"))
        and (~open_keep_h).any()
    )
    if use_closed:
        keep_h = ~open_keep_h
        target = np.asarray(held, bool) & ~open_target
    else:
        keep_h = open_keep_h
        target = open_target
    row_sel = None if keep_h.all() else keep_h
    if row_sel is not None:
        h = h[keep_h].reset_index(drop=True)
    a = _ads(ads, h.listing_id)
    codes, with_text, _ = _run_cautions(
        run_dir,
        frame,
        h,
        held,
        a,
        ads,
        texts,
        target=target,
        asof_first_day=use_closed,
    )
    plain = ~np.array([bool(c) for c in codes], bool)
    final = h.latest_ask.to_numpy(float)
    free = np.nan_to_num(a.months_free.to_numpy(float)) > 0
    gross = a.first_ask.to_numpy(float)
    first = first_net(gross, final, a.page_price, free)
    ok = np.isfinite(first) & (first > 0)
    no_basis = int((np.isfinite(gross) & (gross > 0) & ~ok).sum())
    at_vals = np.log(np.where(ok, first, final))
    extra = {"rows": row_sel} if row_sel is not None else {}
    # A `pred_scores.npz` beside the run already holds its rows' scores: read them and
    # compute only the `cdf_at` this check needs, which takes seconds where scoring the
    # whole run takes minutes.
    stored = drift_score.stored_scores(run_dir, held)
    if stored is not None:
        res = {k: (v if row_sel is None else v[row_sel]) for k, v in stored.items()} | {
            "cdf_at": drift_score.score_run_cdf_at(run_dir, at_vals, rows=row_sel)
        }
    else:
        res = drift_score.score_run(run_dir, at=at_vals, **extra)
    place = res["cdf_at"]
    day = pd.to_datetime(h.final_day if "final_day" in h else h.latest_day)
    off = pd.to_datetime(a.off_day).to_numpy()
    end = np.where(np.isnat(off), day.to_numpy(), off)
    days = (end - pd.to_datetime(a.first_day).to_numpy()) / np.timedelta64(1, "D")
    ok &= np.isfinite(days) & (days >= 0)
    change = final / np.where(ok, first, 1.0) - 1
    edges = np.linspace(0, 1, bins + 1)

    def table(keep):
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = keep & (place >= lo) & ((place < hi) | (hi == 1))
            if not m.any():
                continue
            rows.append(
                {
                    "place": f"{lo:.1f} to {hi:.1f}",
                    "ads": int(m.sum()),
                    "median_days_on_market": float(np.median(days[m])),
                    "mean_days_on_market": float(days[m].mean()),
                    "share_within_14_days": float((days[m] <= 14).mean()),
                    "share_cut": float((change[m] < -0.001).mean()),
                    "share_raised": float((change[m] > 0.001).mean()),
                    "median_change_pct": float(100 * np.median(change[m])),
                    "mean_change_pct": float(100 * change[m].mean()),
                }
            )
        return rows

    out = {
        "run": run_dir.name,
        "ads_with_first_ask": int(ok.sum()),
        "first_ask_basis": "net of the ad's free months, as the model's asks are",
        "ads_with_free_months": int((ok & free).sum()),
        "ads_left_out_without_a_basis": no_basis,
        "final_ask_scores": drift_score.summary(res),
        "by_first_ask_place": table(ok),
        "without_free_months": {
            "ads": int((ok & ~free).sum()),
            "by_first_ask_place": table(ok & ~free),
        },
        "uncautioned": {
            "ads": int((ok & plain).sum()),
            "cautioned_ads": int((ok & ~plain).sum()),
            "texts_read": with_text is not None,
            "by_first_ask_place": table(ok & plain),
        },
    }
    if use_closed:
        out["validation_basis"] = f"{record.get('split')}_closed_heldout"
    return out


def _manifest(run_dir: Path) -> dict:
    """The `market` part of the manifest of the run's dataset (`rentfrontier.market`)."""
    return json.loads((_dataset(run_dir) / "manifest.json").read_text())["market"]


def _replace(path: Path, text: str) -> str:
    """Write `text` to `path` under a temporary name of this process's, then rename it, so
    a reader never sees half a file. Returns the text's sha256."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    return hashlib.sha256(text.encode()).hexdigest()


def _checked(
    run_dir: Path, backtest: bool, model: str | None = None
) -> tuple[dict, dict]:
    """The result and the dataset's market manifest of a run on the market split of a market
    dataset (`backtest` false) or of a backtest dataset (true), fitted with `model` when
    given. Anything else is refused, as is an ads table that changed since the dataset was
    built."""
    result = json.loads((run_dir / "result.json").read_text())
    market = _manifest(run_dir)
    kind = "a backtest" if backtest else "the market"
    if (
        result.get("split") not in ("market", "unified", "onefit")
        or bool(market.get("backtest")) != backtest
    ):
        raise SystemExit(
            f"{run_dir.name} is not a run on the market split of {kind} dataset (or unified)"
        )
    if model is not None and result["model"]["name"] != model:
        raise SystemExit(
            f"{run_dir.name} is a {result['model']['name']} fit, not {model}"
        )
    if sha256(Path(market["ads"])) != market["ads_sha256"]:
        raise SystemExit(f"{market['ads']} changed since the dataset of {run_dir.name}")
    return result, market


def _gate(result: dict) -> dict:
    """A run's convergence gate as its record has it."""
    diag = result.get("diagnostics") or {}
    return {
        "passes": diag.get("passes") is True,
        "max_rhat": diag.get("max_rhat"),
        "min_ess": diag.get("min_ess"),
        "chains": (result.get("sampler_settings") or {}).get("chains"),
    }


def publish(
    run_dir: Path,
    out: Path,
    registry: Path | None = None,
    backtest: Path | None = None,
    heldout: Path | None = None,
    texts: Path | None = None,
    exact: bool = True,
) -> dict:
    """Write the site's Deals folder `out` from the market run at `run_dir`: `deals.json`,
    `meta.json` and, with a backtest run, `validation.json`. `heldout` names a run on a
    held-out split whose `pred_scores.npz` (`rentfrontier.drift_score`) gives the model's
    scores on ads it never saw. Each ads table comes from its run's dataset manifest.
    `texts` is the table the `texts` command wrote for this run; without it the rows carry
    only the cautions the dataset gives, and `meta.json` says the texts were not read.
    `exact` is `deals`'s: false samples the table's median and bounds.

    The three runs must be fits of one model, the market run on a market dataset and the
    backtest run on a backtest dataset. The market run must have passed the convergence
    gate: the page ranks real ads by its draws. `meta.json` records the gate of each run,
    so a backtest or held-out fit that missed it is on record beside the table.
    Everything is computed before anything is written.
    `meta.json` goes last and holds the sha256 of the other two files: the site shows a
    meta or a backtest only beside the table it was published with."""
    result, market = _checked(run_dir, backtest=False)
    model = result["model"]["name"]
    gate = {"market": _gate(result)}
    if not gate["market"]["passes"]:
        raise SystemExit(
            f"{run_dir.name} did not pass the convergence gate (max R-hat "
            f"{gate['market']['max_rhat']}, min ESS {gate['market']['min_ess']}); "
            "the Deals page is published only from a fit that did"
        )
    table = deals(run_dir, Path(market["ads"]), registry, texts, exact)
    listed = table.cautions.explode().dropna()
    meta = {
        "model": model,
        "run": run_dir.name,
        "gate": gate,
        "scoring_day": market["scoring_day"],
        "ads": int(len(table)),
        "cautions": {
            "ads": int(table.cautions.map(bool).sum()),
            "by_code": {
                code: int((listed == code).sum()) for code in cautions_module.CODES
            },
            "ads_with_text": table.attrs["ads_with_text"],
            "ads_with_deposit": table.attrs["ads_with_deposit"],
        },
        "published": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    check = None
    if backtest is not None:
        past_result, past = _checked(backtest, backtest=True, model=model)
        gate["backtest"] = _gate(past_result)
        check = validate(backtest, Path(past["ads"])) | {"as_of": past["scoring_day"]}
        meta["backtest_run"] = backtest.name
    elif result.get("split") in ("onefit", "unified"):
        frame, _, held = _held_frame(run_dir)
        _, keep_h = _market_mask(run_dir, frame, held)
        if (~keep_h).any():
            gate["backtest"] = gate["market"]
            check = validate(run_dir, Path(market["ads"]), subset="closed") | {
                "as_of": market["scoring_day"]
            }
            meta["backtest_run"] = run_dir.name
            if heldout is None:
                gate["heldout"] = gate["market"]
                meta["heldout"] = check["final_ask_scores"] | {
                    "run": run_dir.name,
                    "split": result.get("split"),
                }
    if heldout is not None:
        record = json.loads((heldout / "result.json").read_text())
        if record["model"]["name"] != model:
            raise SystemExit(
                f"{heldout.name} is a {record['model']['name']} fit, not {model}"
            )
        gate["heldout"] = _gate(record)
        scores = np.load(heldout / "pred_scores.npz")
        meta["heldout"] = drift_score.summary(
            {k: scores[k] for k in ("y", "q", "pred", "elpd")}
        ) | {"run": heldout.name, "split": record.get("split")}
    elif "heldout" not in meta and result.get("split") in ("onefit", "unified"):
        frame, _, held = _held_frame(run_dir)
        _, keep_h = _market_mask(run_dir, frame, held)
        scores = drift_score.score_run(run_dir, exact=False)
        closed = ~keep_h
        if closed.any():
            gate["heldout"] = gate["market"]
            meta["heldout"] = drift_score.summary(
                {k: scores[k][closed] for k in ("y", "q", "pred", "elpd")}
            ) | {"run": run_dir.name, "split": result.get("split")}
    out.mkdir(parents=True, exist_ok=True)
    if check is None:
        (out / "validation.json").unlink(missing_ok=True)
    else:
        meta["validation_sha256"] = _replace(
            out / "validation.json", json.dumps(check, indent=2)
        )
    meta["deals_sha256"] = _replace(out / "deals.json", table.to_json(orient="records"))
    _replace(out / "meta.json", json.dumps(meta, indent=2))
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=("deals", "validate", "publish", "texts"))
    p.add_argument("run")
    p.add_argument("--ads", type=Path, help="the ads table (deals and validate)")
    p.add_argument("--registry", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", default=str(run_module.RUNS))
    p.add_argument("--backtest", help="publish: the backtest run")
    p.add_argument("--heldout", help="publish: a scored run on a held-out split")
    p.add_argument(
        "--texts",
        type=Path,
        help="deals, validate and publish: the ads' descriptions",
    )
    p.add_argument(
        "--sampled",
        action="store_true",
        help="deals and publish: sample the median and bounds, not invert the cdf",
    )
    args = p.parse_args(argv)
    run_dir = Path(args.runs) / args.run
    if args.command == "texts":
        table = texts(run_dir)
        table.to_parquet(args.out, index=False)
        print(f"wrote {len(table)} ads, {table.description.notna().sum()} with a text")
        return
    if args.command == "publish":
        meta = publish(
            run_dir,
            args.out,
            args.registry,
            Path(args.runs) / args.backtest if args.backtest else None,
            Path(args.runs) / args.heldout if args.heldout else None,
            args.texts,
            not args.sampled,
        )
        print(json.dumps(meta, indent=2))
        return
    if args.ads is None:
        p.error("--ads is required for deals and validate")
    if args.command == "validate":
        out = validate(run_dir, args.ads, texts=args.texts)
        args.out.write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))
        return
    table = deals(run_dir, args.ads, args.registry, args.texts, not args.sampled)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out / "deals.parquet", index=False)
    table.to_json(args.out / "deals.json", orient="records")
    print(table.head(20).to_string())
    print(f"wrote {len(table)} ads to {args.out}")


if __name__ == "__main__":
    main()
