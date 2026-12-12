"""The declared held-out splits.

Both are reproduced from their written definitions so that results pair with
the promoted model's held-out rows by audit_id:

- rows: 10% of all rows, drawn from units listed more than once; each such
  unit keeps one training row. Seed 20260922.
- units: every row of about 10% of units, drawn from buildings with at least
  three units; each building keeps at least one training unit. Same seed.

- latest: each of a random set of re-listed units' most recent listing, 10% of all
  rows (units with two or more rows; seed as above). No training row comes after
  a held-out row in its unit, so no training row's features can read a held-out
  ask through features built from the same unit's earlier listings (Ben,
  2026-10-05: leak-free feature evaluation; docs/leak-free-scoring.md). It is
  drawn after the data rules, so the units are the merged ones.
- buildings: every row of 10% of buildings, drawn from all buildings with equal
  chance (same seed). A held-out building has no training row, so the fit sees
  it only through its columns and the map: the grouped building holdout of the
  Fable research review (2026-10-08, §3) for building-level features. It is
  drawn after the data rules, on the kept rows' buildings.
- carried: the latest split of the dataset that `rentfrontier.b0chains` collapsed, on the
  rows it kept. The module writes the mask as the column `carried_heldout`, leaving out a
  held-out row that is no longer the single latest row of a unit with two or more rows.
  A fit on the collapsed dataset is then scored on ads the source dataset's fit also held
  out.
- onefit: on a market dataset, the open ads together with the latest split of the closed ads
  of apartments with no open ad, keeping only latest rows a year or more older than the
  newest ad. One fit then serves Deals (the open ads), selection and Diagnostics (the latest
  rows) and deal-score validity (the latest rows, whose final asks are known), in place of
  three. The age filter keeps the last year whole in training: the latest split takes about
  27% of the last year's closed ads, and holding those out cost the open ads 36 nats at k5
  against 12 with the filter (docs/notes/one-fit-protocol-2026-11-22.md).

The promoted model's runs additionally dropped a few held-out rows outside its
training floor range or time horizon. Paired comparisons use the intersection
of held-out audit_ids, which `reference.py` checks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 20260922
FRACTION = 0.10


def row_split(data: pd.DataFrame, fraction=FRACTION, seed=SEED) -> np.ndarray:
    """Boolean held-out mask for the row split."""
    rng = np.random.default_rng(seed)
    counts = data.unit_id.map(data.unit_id.value_counts())
    keep = pd.Series(False, index=data.index)
    kept = data[counts.ge(2)].groupby("unit_id").sample(1, random_state=seed).index
    keep[kept] = True
    candidates = data.index[counts.ge(2) & ~keep]
    chosen = rng.choice(candidates, size=round(fraction * len(data)), replace=False)
    return data.index.isin(chosen)


def unit_split(data: pd.DataFrame, fraction=FRACTION, seed=SEED) -> np.ndarray:
    """Boolean held-out mask for the unit split."""
    units = data.groupby("unit_id").building.first()
    per_building = units.value_counts()
    eligible = units[units.map(per_building).ge(3)].index.to_numpy()
    chosen = set(
        np.random.default_rng(seed).choice(
            np.sort(eligible), size=round(fraction * len(units)), replace=False
        )
    )
    for _, members in units.reset_index().groupby("building").unit_id:
        members = sorted(members)
        if set(members) <= chosen:
            chosen.discard(members[0])
    return data.unit_id.isin(chosen).to_numpy()


def latest_split(data: pd.DataFrame, fraction=FRACTION, seed=SEED) -> np.ndarray:
    """Boolean held-out mask for the latest-listing split."""
    at = pd.to_datetime(data.price_at, utc=True)
    order = data.assign(_at=at).sort_values(["unit_id", "_at", "audit_id"])
    counts = order.unit_id.map(order.unit_id.value_counts())
    last = order[counts.ge(2)].groupby("unit_id").tail(1)
    if last.empty:
        return np.zeros(len(data), dtype=bool)
    # A unit whose two latest listings share a date has no single latest one
    # (features that read earlier listings order ties by frame position).
    tied = (
        order[order.unit_id.isin(last.unit_id)]
        .groupby("unit_id")
        ._at.apply(lambda t: len(t) > 1 and t.iloc[-1] == t.iloc[-2])
    )
    last = last[~last.unit_id.map(tied).to_numpy()]
    size = min(round(fraction * len(data)), len(last))
    chosen = np.random.default_rng(seed).choice(
        np.sort(last.audit_id.to_numpy()), size=size, replace=False
    )
    return data.audit_id.isin(set(chosen)).to_numpy()


def building_split(data: pd.DataFrame, fraction=FRACTION, seed=SEED) -> np.ndarray:
    """Boolean held-out mask for the building split."""
    buildings = np.sort(data.building.astype(str).unique())
    chosen = np.random.default_rng(seed).choice(
        buildings, size=round(fraction * len(buildings)), replace=False
    )
    return data.building.astype(str).isin(set(chosen)).to_numpy()


def no_split(data: pd.DataFrame, fraction=FRACTION, seed=SEED) -> np.ndarray:
    """No held-out rows: the analysis fit on all data (residuals, contributions)."""
    return np.zeros(len(data), dtype=bool)


def market_split(data: pd.DataFrame, fraction=FRACTION, seed=SEED) -> np.ndarray:
    """Boolean held-out mask for the ads on the market on the dataset's scoring day: the rows
    that `rentfrontier.market` marks `open`."""
    if "open" not in data:
        raise ValueError("the market split needs a dataset from rentfrontier.market")
    return data.open.to_numpy(bool)


def carried_split(data: pd.DataFrame, fraction=FRACTION, seed=SEED) -> np.ndarray:
    """Boolean held-out mask carried over from the latest split of the dataset that `data`
    was derived from: the rows that `rentfrontier.b0chains` marks `carried_heldout`."""
    if "carried_heldout" not in data:
        raise ValueError("the carried split needs a dataset from rentfrontier.b0chains")
    return data.carried_heldout.to_numpy(bool)


ONE_FIT_MIN_AGE_DAYS = 365


def one_fit_split(
    data: pd.DataFrame, fraction=FRACTION, seed=SEED, min_age_days=ONE_FIT_MIN_AGE_DAYS
) -> np.ndarray:
    """Boolean held-out mask for the one-fit split (see the module docstring).

    A research copy testing different unit histories may carry the original
    unit assignment. Sample on that assignment so a changed history cannot
    remove its own difficult test cases. Designs still see the trial unit.
    """
    if "open" not in data:
        raise ValueError("the one-fit split needs a dataset from rentfrontier.market")
    if "onefit_reference_unit_id" in data:
        reference = data["onefit_reference_unit_id"]
        if reference.isna().any() or data.unit_id.isna().any():
            raise ValueError("paired unit histories require complete unit IDs")
        original = data[["building", "price_at", "audit_id", "open"]].assign(
            unit_id=reference
        )
        held = one_fit_split(original, fraction, seed, min_age_days)
        _check_reassigned_histories(data, held)
        return held
    open_mask = data.open.to_numpy(bool)
    key = data.building.astype(str) + "|" + data.unit_id.astype(str)
    closed = ~open_mask & ~key.isin(set(key[open_mask])).to_numpy()
    idx = np.flatnonzero(closed)
    held = open_mask.copy()
    if len(idx) == 0:
        return held
    latest = latest_split(data.iloc[idx], fraction=fraction, seed=seed)
    at = pd.to_datetime(data.price_at, utc=True)
    old = ((at.max() - at).dt.days >= min_age_days).to_numpy()
    held[idx[latest]] = True
    return held & (open_mask | old)


def _check_reassigned_histories(data: pd.DataFrame, held: np.ndarray) -> None:
    """Do not add same-day or later training ads to a held-out unit by merging."""
    cols = ["building", "unit_id", "onefit_reference_unit_id"]
    # A subdivision cannot add any new training members. Inspect only units
    # containing rows from more than one original history.
    mapping = data[cols].drop_duplicates()
    merged = mapping[mapping.duplicated(["building", "unit_id"], keep=False)]
    if merged.empty:
        return
    rows = data[cols].assign(at=pd.to_datetime(data.price_at, utc=True), held=held)
    rows = rows.merge(merged, on=cols, how="inner", validate="many_to_one")
    keys = ["building", "unit_id"]
    prior = rows[~rows.held].groupby(keys)["at"].max()
    first = rows[rows.held].groupby(keys)["at"].min()
    if prior.reindex(first.index).ge(first).any():
        raise ValueError("merged history would expose later or concurrent training ads")


SPLITS = {
    "rows": row_split,
    "units": unit_split,
    "latest": latest_split,
    "buildings": building_split,
    "all": no_split,
    "market": market_split,
    "carried": carried_split,
    "onefit": one_fit_split,
}
# Splits drawn after the data rules (on merged units and kept rows).
AFTER_RULES = {"latest", "buildings", "onefit"}
# Single-fit splits holding out both open market ads and closed historical eval ads.
# "unified" is retained here for reading historical runs; "onefit" is the sole split in SPLITS.
SINGLE_FIT_SPLITS = ("onefit", "unified")
