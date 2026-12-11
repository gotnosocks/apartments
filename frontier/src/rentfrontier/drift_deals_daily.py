"""Refresh the Deals table every morning from the newest pipeline build.

    python -m rentfrontier.drift_deals_daily publish \
        --site-root /data1/apartments/site \
        --pipeline-catalog /data1/apartments/pipeline/datasets/catalog.ndjson \
        --registry REGISTRY.parquet [--run RUN] [--runs-dir DIR] [--out DIR] [--force]

`rentfrontier.drift_deals publish` writes the Deals table once from a market fit, with a full
score of every open ad. That fit runs weekly. Between fits the pipeline reads the market every
morning, so the page's asks, days on market, cautions and pet policies go stale within a day.
This refresher keeps the same weekly fit and re-scores the newest build's open ads, honestly:

- an ad the fit saw on its own scoring day (a *continuing* ad) gets the fit's exact predictive
  distribution for that ad, carried forward by the fit's walk (`drift_today.walk`): the mean
  moves `g` per week and the variance grows `tau^2` per week. The table's `below_share` and
  quantiles are then computed at the ad's fresh ask by `drift_score.score_rows`, exactly as
  the weekly table computes them at its own ask;
- an ad that is new but sits in an apartment the fit knows (`today.parquet`, published from
  the same base run) takes that apartment's published quantiles, scaled by the same walk;
  its `below_share` is the probit/log-rent interpolation `apartments.site.lookup` uses;
- a new ad needs a one-to-one link to the fit's apartment through shared listing IDs
  and an unchanged layout. Unknown or ambiguous links and reopened training listings
  are counted in `daily_refresh.unscored_new_units` until the next weekly refit.

The base fit must be a run that passed the convergence gate; this module refuses to publish
from one that did not. The output keeps the site's four files (`deals.parquet`, `deals.json`,
`validation.json` and `meta.json`), and `meta.json` is swapped in last, so the running site
never reads a table and a hash that disagree.

Only the boroughs the base fit trained on are kept. The served fit covers Manhattan, Brooklyn
and Queens; a Bronx, Staten Island or New Jersey ad must not enter a table ranked by it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import cautions as cautions_module
from . import descriptions, drift_deals, drift_previous, drift_score
from .b0data import sha256
from .market import OPEN

SITE_ROOT = Path("/data1/apartments/site")
RUNS = Path("/data1/apartments/frontier/runs")
CATALOG = Path("/data1/apartments/pipeline/datasets/catalog.ndjson")
QUANTILE_PROBS = (
    ("lo95", 0.025),
    ("lo80", 0.10),
    ("lo50", 0.25),
    ("median", 0.50),
    ("hi50", 0.75),
    ("hi80", 0.90),
    ("hi95", 0.975),
)
_NORMAL = statistics.NormalDist()
# Rows scored per block. A block holds the mixture and quantile arrays for every kept draw,
# so a smaller block keeps a five-gigabyte job well inside its cap.
SCORE_CHUNK = 128
# Continue the weekly fit's history cautions on existing ads and calculate
# them from that same fit for newly matched ads (_new_history).
CARRY = ("beds", "rooms_up", "thin_level")


@dataclass
class Base:
    """The gate-passing fit the page ranks with, and what the daily refresh needs from it."""

    run: str
    run_dir: Path
    dataset: Path
    manifest: dict
    result: dict
    rows_sha256: str | None = None

    @property
    def fit_day(self) -> str:
        return str(self.manifest["scoring_day"])


@dataclass
class Build:
    """A pipeline build's files and the hashes of its ads and unit assignments."""

    rows: Path
    ads: Path
    records: Path
    ads_sha256: str
    rows_sha256: str
    built: str | None


def _json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _catalog_entry(catalog: Path) -> tuple[dict, Path]:
    lines = [line for line in catalog.read_text().splitlines() if line.strip()]
    if not lines:
        raise SystemExit(f"{catalog} holds no build")
    return json.loads(lines[-1]), catalog.parent


def _file(entry: dict, *keys: str) -> dict:
    for key in keys:
        value = entry.get(key)
        if isinstance(value, dict) and value.get("path"):
            return value
    raise SystemExit(f"the newest build in the catalog has no {keys[0]}")


def build_from_catalog(catalog: Path = CATALOG) -> Build:
    """The newest catalog line's rows, ads and records files and the ads file's SHA-256."""
    entry, root = _catalog_entry(catalog)
    ads = _file(entry, "ads_file", "ads")
    rows = _file(entry, "rows", "rows_file")
    records = _file(entry, "records", "records_file")
    out = Build(
        rows=root / rows["path"],
        ads=root / ads["path"],
        records=root / records["path"],
        ads_sha256=str(ads["sha256"]),
        rows_sha256=str(rows["sha256"]),
        built=entry.get("built"),
    )
    for path in (out.rows, out.ads, out.records):
        if not path.exists():
            raise SystemExit(f"the newest build's {path.name} is missing")
    return out


def resolve_base(
    site_root: Path = SITE_ROOT, runs_dir: Path = RUNS, run: str | None = None
) -> Base:
    """The base run: `run` when given, else the one the published meta names, with its
    convergence gate checked. A run that missed the gate is refused."""
    if run is None:
        meta = _json(site_root / "deals" / "meta.json") or {}
        daily = meta.get("daily_refresh") or {}
        run = daily.get("base_run") or meta.get("run")
        if not run:
            raise SystemExit(
                f"{site_root / 'deals' / 'meta.json'} names no base run; pass --run"
            )
    run_dir = runs_dir / run
    result = _json(run_dir / "result.json")
    if result is None:
        raise SystemExit(f"the base run {run_dir} is missing or has no result.json")
    gate = drift_deals._gate(result)
    if gate["passes"] is not True:
        raise SystemExit(
            f"{run} did not pass the convergence gate (max R-hat {gate['max_rhat']}, "
            f"min ESS {gate['min_ess']}); the Deals page is not refreshed from it"
        )
    if result.get("split") not in ("market", "unified", "onefit"):
        raise SystemExit(f"{run} is not a run on the market (or unified/onefit) split")
    dataset = drift_score.dataset_dir(run_dir)
    if dataset is None:
        raise SystemExit(f"the dataset of {run} is not on this machine")
    dataset_meta = json.loads((dataset / "manifest.json").read_text())
    manifest = dataset_meta["market"]
    if bool(manifest.get("backtest")):
        raise SystemExit(f"{run} is a backtest, not a market run")
    return Base(
        run=run,
        run_dir=run_dir,
        dataset=dataset,
        manifest=manifest,
        result=result,
        rows_sha256=dataset_meta.get("build", {}).get("rows", {}).get("sha256"),
    )


def _columns(path: Path, wanted: list[str]) -> list[str]:
    names = set(pq.ParquetFile(path).schema_arrow.names)
    return list(dict.fromkeys(name for name in wanted if name in names))


def _read_rows(path: Path) -> pd.DataFrame:
    """The newest build's rows, one row per listing, with the day and ask columns named
    `day` and `ask` whatever the pipeline calls them this month."""
    schema = set(pq.ParquetFile(path).schema_arrow.names)
    ask_col = "latest_ask" if "latest_ask" in schema else "asking_rent"
    day_col = "latest_day" if "latest_day" in schema else "price_at"
    # b0data.query assigns split_unit to the fit's unit_id. The raw page ID can
    # refer to another piece of the same label, or be an alias for this piece.
    unit_col = "split_unit" if "split_unit" in schema else "unit_id"
    wanted = [
        "listing_id",
        "building",
        unit_col,
        "neighbourhood",
        "bedrooms",
        "full_baths",
        "half_baths",
        ask_col,
        day_col,
        "price_at",
        "pet_policy",
    ]
    frame = pd.read_parquet(
        path, columns=_columns(path, wanted), dtype_backend="pyarrow"
    )
    out = pd.DataFrame(
        {
            "listing_id": frame.listing_id,
            "building": frame.building,
            "unit_id": frame[unit_col],
            "neighbourhood": frame.neighbourhood,
            "bedrooms": pd.to_numeric(frame.bedrooms, errors="coerce"),
            "full_baths": pd.to_numeric(frame.full_baths, errors="coerce"),
            "half_baths": pd.to_numeric(frame.half_baths, errors="coerce"),
            "ask": pd.to_numeric(frame[ask_col], errors="coerce"),
            "day": pd.to_datetime(frame[day_col], errors="coerce"),
        }
    )
    if "pet_policy" in frame:
        out["pet_policy_rows"] = frame.pet_policy.astype(object)
    if "price_at" in frame:
        out["price_at"] = pd.to_datetime(frame.price_at, errors="coerce")
    return out


def _read_ads(path: Path) -> pd.DataFrame:
    wanted = [
        "listing_id",
        "building",
        "unit_id",
        "status",
        "first_day",
        "first_ask",
        "off_day",
        "page",
        "square_feet",
        "page_price",
        "months_free",
        "days_on_market",
        "pet_policy",
    ]
    frame = pd.read_parquet(
        path, columns=_columns(path, wanted), dtype_backend="pyarrow"
    )
    out = pd.DataFrame(
        {
            "listing_id": frame.listing_id,
            "building": frame.building,
            "unit_id": frame.unit_id,
            "status": frame.status,
            "first_day": pd.to_datetime(frame.first_day, errors="coerce"),
            "first_ask": pd.to_numeric(frame.first_ask, errors="coerce"),
            "off_day": pd.to_datetime(frame.off_day, errors="coerce"),
            "page": frame.page.astype(object),
            "square_feet": pd.to_numeric(frame.square_feet, errors="coerce"),
            "page_price": pd.to_numeric(frame.page_price, errors="coerce"),
            "months_free": pd.to_numeric(frame.months_free, errors="coerce"),
            "days_on_market": pd.to_numeric(frame.days_on_market, errors="coerce"),
        }
    )
    if "pet_policy" in frame:
        out["pet_policy"] = frame.pet_policy.astype(object)
    return out.drop_duplicates("listing_id")


def _held_mask(z, length: int) -> np.ndarray:
    held = np.asarray(z["heldout"])
    if held.dtype == bool:
        if len(held) != length:
            raise SystemExit(
                f"the run's held-out mask has {len(held)} rows, its dataset {length}"
            )
        return held
    mask = np.zeros(length, bool)
    mask[np.asarray(held, np.int64)] = True
    return mask


def _borough_map(registry: Path, buildings) -> tuple[dict[str, str], set[str]]:
    """Each base building's borough digit, and the digits the base fit covers. A registry
    without `bbl` gives no coverage, and the caller falls back to neighbourhoods."""
    wanted = _columns(registry, ["building", "bbl"])
    if "bbl" not in wanted:
        return {}, set()
    reg = pd.read_parquet(registry, columns=wanted)
    boro = (
        reg.drop_duplicates("building")
        .set_index("building")
        .bbl.astype("string")
        .str[0]
    )
    boro = boro[boro.notna()]
    covered = set(boro.reindex(pd.Index(list(buildings))).dropna())
    return {str(k): str(v) for k, v in boro.items()}, covered


def _covered_rows(
    rows: pd.DataFrame, base: Base, registry: Path
) -> tuple[np.ndarray, set[str]]:
    """The new rows in the boroughs (or, failing a registry `bbl`, the neighbourhoods) the
    base fit trained on."""
    base_frame = pd.read_parquet(
        base.dataset / "rows.parquet", columns=["building", "neighbourhood"]
    )
    buildings = set(base_frame.building.dropna().astype(str))
    neighbourhoods = set(base_frame.neighbourhood.dropna().astype(str))
    boro, covered = _borough_map(registry, buildings)
    if covered:
        digits = rows.building.map(boro)
        return digits.isin(covered).to_numpy(bool), neighbourhoods
    return rows.neighbourhood.astype(str).isin(neighbourhoods).to_numpy(bool), (
        neighbourhoods
    )


def _unit_key(frame: pd.DataFrame) -> pd.Series:
    return frame.building.astype(str) + "|" + frame.unit_id.astype(str)


def _fit_units(
    unseen: pd.DataFrame, current: pd.DataFrame, fitted: pd.DataFrame
) -> pd.Series:
    """Translate current pieces into fit pieces using shared ads in the same building.

    A newly joined page can change a unit's representative ID, and a split can
    renumber its pieces. Check both directions over *all* units in these buildings
    before restricting to the open ones. Neither a many-to-one nor a one-to-many
    link is safe, even if one of the IDs happens to be unchanged.
    """
    buildings = set(unseen.building)
    cols = ["building", "listing_id", "unit_id"]
    left = current.loc[current.building.isin(buildings), cols]
    right = fitted.loc[fitted.building.isin(buildings), cols]
    links = (
        left.merge(right, on=["building", "listing_id"], suffixes=("", "_fit"))
        .drop(columns="listing_id")
        .dropna()
        .drop_duplicates()
    )
    one = ~links.duplicated(["building", "unit_id"], keep=False)
    one &= ~links.duplicated(["building", "unit_id_fit"], keep=False)
    return (
        unseen[["building", "unit_id"]]
        .merge(links[one], on=["building", "unit_id"], how="left", validate="m:1")
        .unit_id_fit
    )


def _previous(
    frame: pd.DataFrame, held: np.ndarray, keep: set[str] | None = None
) -> dict[str, dict]:
    """`prev_ask` and `prev_day` for the base fit's held-out listings, or only `keep`."""
    cols = drift_previous.previous_columns(frame, held)
    lids = frame.listing_id.to_numpy()[held].astype(str)
    return {
        lid: {"prev_ask": ask, "prev_day": day}
        for lid, ask, day in zip(lids, cols["prev_ask"], cols["prev_day"])
        if keep is None or lid in keep
    }


def _score_continuing(
    base: Base,
    positions: np.ndarray,
    ask: np.ndarray,
    dt_weeks: float,
    workers: int,
) -> dict:
    """The fit's exact predictive distribution for the continuing ads at their fresh asks,
    with the walk carried forward by `dt_weeks`. Scored in `SCORE_CHUNK`-row blocks on
    `workers` threads."""
    z = np.load(base.run_dir / "posterior.npz")
    flat = lambda k: z["kept/" + k].reshape(-1, *z["kept/" + k].shape[2:])  # noqa: E731
    loc = flat("pred_loc")[:, positions].astype(float)
    usd = flat("pred_unit_sd")[:, positions].astype(float)
    group = z["kept/pred_group"][positions]
    sigma = flat("sigma")[:, group].astype(float)
    if "kept/pred_phase" in z and "kept/phase_scale" in z:
        phase = z["kept/pred_phase"][positions]
        sigma = sigma * flat("phase_scale")[:, phase]
    g = np.asarray(z["kept/g"], float).reshape(-1)
    tau = np.asarray(z["kept/tau"], float).reshape(-1)
    loc = loc + g[:, None] * dt_weeks
    usd = np.sqrt(usd**2 + (tau[:, None] ** 2) * dt_weeks)
    nu = np.asarray(z["kept/nu"], float).reshape(-1)
    y = np.log(ask)
    chunk = SCORE_CHUNK
    starts = list(range(0, len(y), chunk))

    def part(a):
        sl = slice(a, a + chunk)
        return drift_score.score_rows(
            loc[:, sl],
            usd[:, sl],
            sigma[:, sl],
            nu,
            y[sl],
            exact=True,
            workers=1,
        )

    if workers > 1 and len(starts) > 1:
        with ThreadPoolExecutor(workers) as pool:
            parts = list(pool.map(part, starts))
    else:
        parts = [part(a) for a in starts]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return out


def interpolate_below_share(price: float, quantiles: dict[str, float]) -> float | None:
    """P(model ask <= price) by piecewise-linear interpolation in (log rent, probit) space
    across the published quantiles. A copy of `apartments.site.lookup.interpolate_below_share`,
    so the daily table and the site's lookups agree to the decimal."""
    if not (price and math.isfinite(price) and price > 0):
        return None
    pts: list[tuple[float, float]] = []
    for key, prob in QUANTILE_PROBS:
        val = quantiles.get(key)
        if val is not None and math.isfinite(val) and val > 0:
            pts.append((math.log(float(val)), _NORMAL.inv_cdf(prob)))
    if len(pts) < 2:
        return None
    dedup: list[tuple[float, float]] = [pts[0]]
    for x, z in pts[1:]:
        if x > dedup[-1][0] + 1e-9:
            dedup.append((x, z))
    if len(dedup) < 2:
        return 0.5
    lx = math.log(float(price))
    if lx <= dedup[0][0]:
        x0, z0 = dedup[0]
        x1, z1 = dedup[1]
        z = z0 + (lx - x0) * (z1 - z0) / (x1 - x0)
    elif lx >= dedup[-1][0]:
        x0, z0 = dedup[-2]
        x1, z1 = dedup[-1]
        z = z1 + (lx - x1) * (z1 - z0) / (x1 - x0)
    else:
        z = dedup[0][1]
        for (x0, z0), (x1, z1) in zip(dedup, dedup[1:]):
            if x0 <= lx <= x1:
                t = (lx - x0) / (x1 - x0)
                z = z0 + t * (z1 - z0)
                break
    return max(0.0001, min(0.9999, float(_NORMAL.cdf(z))))


def _old_rows(folder: Path) -> dict[str, dict]:
    """The last published table's rows, by listing id, for the cautions a daily refresh
    carries forward."""
    parquet = folder / "deals.parquet"
    if parquet.exists():
        try:
            frame = pd.read_parquet(parquet)
        except (OSError, ValueError):
            frame = None
        if frame is not None and "listing_id" in frame:
            return {
                str(row["listing_id"]): row
                for row in frame.to_dict(orient="records")
                if "listing_id" in row
            }
    try:
        rows = json.loads((folder / "deals.json").read_text())
    except (OSError, ValueError):
        return {}
    if isinstance(rows, list):
        return {str(r["listing_id"]): r for r in rows if isinstance(r, dict)}
    return {}


def _carried(cautions: list[str], old: dict | None) -> list[str]:
    if not old:
        return cautions
    codes = old.get("cautions")
    if isinstance(codes, str):
        codes = [codes]
    if not isinstance(codes, (list, tuple, np.ndarray)):
        return cautions
    return cautions + [code for code in codes if code in CARRY]


def _raised_marks(
    ads: pd.DataFrame, frame: pd.DataFrame, opened: pd.DataFrame, day: str
) -> pd.Series:
    """`cautions.raised` for the open ads, computed over the base dataset's
    own rows as `drift_deals._raised` does: the ask is the dataset's chosen `latest_ask`,
    not the page's gross price, so a grossed-up concession cannot mark a building."""
    cols = ["building", "unit_id", "listing_id", "latest_ask"]
    near = frame.loc[frame.building.isin(set(opened.building)), cols]
    # Evaluate new ads too, without letting their own prices mark a building.
    new = opened.loc[~opened.listing_id.isin(near.listing_id), cols[:3]]
    near = pd.concat([near, new.assign(latest_ask=np.nan)], ignore_index=True)
    a = (
        ads.drop_duplicates("listing_id")
        .set_index("listing_id")
        .reindex(near.listing_id.astype(str))
    )
    marks = cautions_module.raised(
        near.building.to_numpy(),
        near.unit_id.to_numpy(object),
        near.listing_id.to_numpy(),
        pd.to_datetime(a.first_day),
        a.first_ask.to_numpy(float),
        near.latest_ask.to_numpy(float),
        pd.Timestamp(day),
    )
    return pd.Series(marks, index=near.listing_id.astype(str))


def _new_history(
    base: Base, frame: pd.DataFrame, held: np.ndarray, new: pd.DataFrame
) -> dict[str, dict]:
    """The weekly publisher's history cautions for new, matched ads.

    Restrict the layout calculation to the relevant buildings, preserving all
    pieces and excluding the new ads and weekly holdout from training. Thin
    levels need the original building order, so compute those before slicing.
    """
    near = frame.building.isin(set(new.building)).to_numpy(bool)
    first = near & ~frame.building.duplicated().to_numpy()
    thin = pd.Series(
        drift_deals._thin(base.run_dir, frame, held, target=first),
        index=frame.building[first],
    )
    cols = ["building", "unit_id", "bedrooms", "full_baths", "half_baths", "price_at"]
    history = pd.concat([frame.loc[near, cols], new[cols]], ignore_index=True)
    target = np.arange(len(history)) >= near.sum()
    codes, _, _ = drift_deals._cautions(
        history,
        new,
        np.r_[held[near], np.ones(len(new), bool)],
        _unit_key(history),
        texts=None,
        ads_sha="",
        a=new,
        raised=np.zeros(len(new), bool),
        thin=new.building.map(thin).fillna(False).to_numpy(bool),
        target=target,
    )
    return {str(lid): {"cautions": flags} for lid, flags in zip(new.listing_id, codes)}


def _cautions(
    scored: pd.DataFrame,
    texts: pd.DataFrame,
    raised_all: pd.Series,
    old_rows: dict[str, dict],
) -> pd.DataFrame:
    """Each scored ad's caution codes: the text's codes plus the ones the newest build's
    fields and the building's other ads give, ordered as `cautions.ordered`."""
    scored = scored.reset_index(drop=True)
    text = texts.description.reindex(scored.listing_id.astype(str)).to_list()
    deposit = texts.deposit.reindex(scored.listing_id.astype(str)).to_numpy(float)
    net = cautions_module.net_ask(
        scored.first_ask.to_numpy(float),
        scored.page_price.to_numpy(float),
        scored.months_free.to_numpy(float),
    )
    by_deposit = cautions_module.deposit_net(
        deposit,
        scored.first_ask.to_numpy(float),
        scored.page_price.to_numpy(float),
        scored.months_free.to_numpy(float),
    )
    rose = (
        raised_all.reindex(scored.listing_id.astype(str)).fillna(False).to_numpy(bool)
    )
    away = (scored.status.astype(str) == cautions_module.OFF_MARKET).to_numpy(bool)
    out = []
    for lid, description, netted, deposit_net, raised, off_market in zip(
        scored.listing_id.astype(str),
        text,
        net,
        by_deposit,
        rose,
        away,
    ):
        codes = cautions_module.from_text(description)
        codes += ["net_ask"] * bool(netted)
        codes += ["deposit_net"] * bool(deposit_net)
        codes += ["raised"] * bool(raised)
        codes += ["off_market"] * bool(off_market)
        codes = _carried(codes, old_rows.get(lid))
        out.append(cautions_module.ordered(codes))
    return pd.Series(out, index=scored.index, dtype=object)


def _sort_key(table: pd.DataFrame) -> pd.DataFrame:
    return table.sort_values("below_share", kind="stable").reset_index(drop=True)


def publish(
    site_root: Path = SITE_ROOT,
    pipeline_catalog: Path = CATALOG,
    registry: Path | None = None,
    run: str | None = None,
    runs_dir: Path = RUNS,
    out: Path | None = None,
    force: bool = False,
    workers: int | None = None,
) -> dict | None:
    """Refresh the Deals folder `out` from the newest build, re-scoring the base fit's
    continuing ads and the new ads in apartments it knows. Returns the new meta, or None
    when the folder already holds this fit and build and `force` is false."""
    site_root = Path(site_root)
    out = Path(out) if out is not None else site_root / "deals"
    registry = Path(registry) if registry is not None else None
    if registry is None:
        raise SystemExit(
            "pass --registry, the building registry with labels and points"
        )
    base = resolve_base(site_root, runs_dir, run)
    build = build_from_catalog(Path(pipeline_catalog))

    old_meta = _json(out / "meta.json") or {}
    if not force:
        daily = old_meta.get("daily_refresh") or {}
        if (
            daily.get("base_run") == base.run
            and daily.get("ads_sha256") == build.ads_sha256
            and daily.get("rows_sha256") == build.rows_sha256
        ):
            print(f"already up to date for {build.ads_sha256[:12]}")
            return None
        if (
            daily.get("ads_sha256") is None
            and old_meta.get("run") == base.run
            and base.manifest.get("ads_sha256") == build.ads_sha256
            and base.rows_sha256 == build.rows_sha256
        ):
            print(f"already up to date for {build.ads_sha256[:12]}")
            return None

    rows = _read_rows(build.rows)
    ads = _read_ads(build.ads)
    # The ads file also holds drafts and ads with no dated ACTIVE event, which the pipeline
    # leaves out of its rows and the fit never saw. They cannot mark a building.
    ads = ads[ads.listing_id.isin(rows.listing_id)]
    day = pd.to_datetime(rows.day).max()
    if pd.isna(day):
        raise SystemExit(f"{build.rows} has no dated row")
    scoring_day = str(day.date())
    kept, _ = _covered_rows(rows, base, registry)
    rows = rows.loc[kept].reset_index(drop=True)
    open_ads = rows.merge(
        ads[ads.status.isin(OPEN)], on="listing_id", suffixes=("", "_ad")
    )
    rows = rows[["building", "listing_id", "unit_id"]]
    open_ads = open_ads[open_ads.ask.notna() & (open_ads.ask > 0)].reset_index(
        drop=True
    )

    held_frame = pd.read_parquet(
        base.dataset / "rows.parquet",
        dtype_backend="pyarrow",
        columns=[
            "listing_id",
            "building",
            "unit_id",
            "bedrooms",
            "full_baths",
            "half_baths",
            "latest_ask",
            "latest_day",
            "price_at",
            "status",
            "open",
        ],
    )
    held_frame["listing_id"] = held_frame.listing_id.astype(str)
    z = np.load(base.run_dir / "posterior.npz")
    held = _held_mask(z, len(held_frame))
    open_bool = (
        held_frame.open.to_numpy(bool)
        if "open" in held_frame
        else held_frame.status.isin(OPEN).to_numpy(bool)
    )
    # The building's `raised` caution reads every ad of its buildings, so work it out on
    # the base dataset's own rows, then let the ads table go before scoring.
    raised_all = _raised_marks(ads, held_frame, open_ads, scoring_day)
    del ads
    held_positions = np.flatnonzero(held)
    open_positions = np.flatnonzero(open_bool[held_positions])
    base_open_lids = held_frame.listing_id.to_numpy()[held_positions[open_positions]]
    position_of = {lid: int(pos) for lid, pos in zip(base_open_lids, open_positions)}

    keys = _unit_key(held_frame)
    train_units = keys[~held & held_frame.unit_id.notna().to_numpy()].value_counts()
    previous = _previous(held_frame, held, set(base_open_lids))
    base_open_rows = held_frame.iloc[held_positions[open_positions]]
    unit_ads = {
        lid: int(train_units.get(key, 0))
        for lid, key in zip(
            base_open_rows.listing_id.astype(str), _unit_key(base_open_rows)
        )
    }

    del keys, train_units
    continuing = open_ads[open_ads.listing_id.isin(position_of)].reset_index(drop=True)
    dropped = len(set(base_open_lids) - set(continuing.listing_id))
    # A listing ID can survive a correction or a newly missing field. Do not
    # display the old prediction beside a different apartment or layout.
    original = base_open_rows.set_index("listing_id").loc[continuing.listing_id]
    unchanged = np.ones(len(continuing), dtype=bool)
    for field in ("building", "unit_id", "bedrooms", "full_baths", "half_baths"):
        before = original[field].reset_index(drop=True)
        after = continuing[field]
        same = before.eq(after).fillna(False) | (before.isna() & after.isna())
        unchanged &= same.to_numpy(bool)
    continuing = continuing[unchanged].reset_index(drop=True)
    unseen = open_ads[~open_ads.listing_id.isin(position_of)].reset_index(drop=True)
    if len(unseen) and "split_unit" in pq.ParquetFile(build.rows).schema_arrow.names:
        unseen["unit_id"] = _fit_units(unseen, rows, held_frame)
    del rows
    # A previously closed listing may now be active again. Never use a
    # prediction trained on that same listing's ask to score it.
    eligible = ~unseen.listing_id.isin(held_frame.listing_id)
    returning = int((~eligible).sum())
    eligible &= unseen[["unit_id", "bedrooms", "full_baths"]].notna().all(axis=1)
    today = _today_table(site_root, base)
    scale = _walk_scale(z, scoring_day, today)
    if today is not None:
        keys = [
            _today_key(row)
            for row in unseen[
                ["building", "unit_id", "bedrooms", "full_baths"]
            ].itertuples(index=False)
        ]
        found = today.positions(keys)
        matched = (found >= 0) & eligible.to_numpy(bool)
        if "half_baths" in today.frame:
            # Old Today tables lack half baths. When present, require a
            # known agreement; even two unknowns are insufficient.
            at = np.flatnonzero(matched)
            matched[at] &= (
                unseen.half_baths.to_numpy(float)[at]
                == today.frame.half_baths.to_numpy(float)[found[at]]
            )
        new = unseen[matched].reset_index(drop=True)
        new_at = found[matched]
    else:
        new = unseen.iloc[0:0].copy()
        new_at = np.empty(0, np.int64)
    unscored = unseen[~unseen.listing_id.isin(set(new.listing_id))].reset_index(
        drop=True
    )

    frames: list[pd.DataFrame] = []
    if len(continuing):
        frames.append(
            _continuing_table(
                base, continuing, position_of, unit_ads, previous, scoring_day, workers
            )
        )
    if len(new):
        frames.append(_new_table(today, new, new_at, scale))
    del today
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if table.empty:
        raise SystemExit(
            f"no open ad of {build.ads.name} is in {base.run}'s apartments or range"
        )
    usable = (
        table.ask.gt(0)
        & table.model_median.gt(0)
        & table.below_share.notna()
        & table.below_share.between(0, 1)
    )
    table = table[usable].reset_index(drop=True)
    if table.empty:
        raise SystemExit(
            f"no open ad of {build.ads.name} got a usable estimate from {base.run}"
        )

    texts = descriptions.record_descriptions(
        {"path": str(build.records), "ads": {"path": str(build.ads)}},
        set(table.listing_id.astype(str)),
    )
    old_rows = _old_rows(site_root / "deals")
    if len(new):
        old_rows.update(_new_history(base, held_frame, held, new))
    table = table.reset_index(drop=True)
    table["cautions"] = _cautions(table, texts, raised_all, old_rows)
    table = _enrich(table, registry)
    table = table.drop(columns=["unit_id"])
    table = _sort_key(table)

    kept_lids = set(table.listing_id.astype(str))
    continued_out = len(set(continuing.listing_id.astype(str)) & kept_lids)
    new_out = len(set(new.listing_id.astype(str)) & kept_lids)
    meta = _meta(
        base,
        build,
        table,
        texts,
        scoring_day,
        old_meta,
        continued=continued_out,
        new_units=new_out,
        dropped=dropped,
        changed=int((~unchanged).sum()),
        returning=returning,
        unscored=len(unscored)
        + (len(new) - new_out)
        + (len(continuing) - continued_out),
    )
    _write(out, table, meta, site_root / "deals" / "validation.json")
    return meta


@dataclass
class Today:
    """The base run's `today.parquet`, indexed by rounded apartment key."""

    frame: pd.DataFrame
    day: str
    index: pd.MultiIndex

    def positions(self, keys: list[tuple]) -> np.ndarray:
        """Each key's row number, or -1 when the fit has no such apartment."""
        if not keys:
            return np.empty(0, np.int64)
        wanted = pd.MultiIndex.from_tuples(keys, names=self.index.names)
        return self.index.get_indexer(wanted)


def _round(value) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return -1.0
    try:
        return round(float(value), 2)
    except (TypeError, ValueError):
        return -1.0


def _today_key(row) -> tuple:
    building, unit_id, bedrooms, full_baths = row
    return (str(building), str(unit_id), _round(bedrooms), _round(full_baths))


def _today_table(site_root: Path, base: Base) -> Today | None:
    folder = site_root / "today"
    meta = _json(folder / "meta.json") or {}
    frame_path = folder / "today.parquet"
    if meta.get("run") != base.run or not frame_path.exists():
        return None
    frame = pd.read_parquet(
        frame_path,
        dtype_backend="pyarrow",
        columns=_columns(
            frame_path,
            [
                "building",
                "unit_id",
                "bedrooms",
                "full_baths",
                "half_baths",
                "listing_id",
                "last_day",
                "last_ask",
                "on_market",
                "unit_ads",
                "median",
                "lo95",
                "lo80",
                "lo50",
                "hi50",
                "hi80",
                "hi95",
                "unit_sd",
            ],
        ),
    )
    frame = frame.assign(
        _beds=[_round(v) for v in frame.bedrooms],
        _baths=[_round(v) for v in frame.full_baths],
    )
    frame = frame.drop_duplicates(["building", "unit_id"], keep=False)
    index = pd.MultiIndex.from_arrays(
        [
            frame.building.astype(str),
            frame.unit_id.astype(str),
            frame._beds,
            frame._baths,
        ],
        names=["building", "unit_id", "bedrooms", "full_baths"],
    )
    day = str(meta.get("day") or meta.get("scoring_day") or base.fit_day)
    return Today(frame=frame, day=day, index=index)


def _walk_scale(z, scoring_day: str, today: Today | None) -> float:
    if today is None:
        return 1.0
    weeks = max(0.0, (pd.Timestamp(scoring_day) - pd.Timestamp(today.day)).days / 7.0)
    mean_g = float(np.mean(z["kept/g"]))
    return math.exp(mean_g * weeks)


def _continuing_table(
    base: Base,
    continuing: pd.DataFrame,
    position_of: dict,
    unit_ads: dict,
    previous: dict,
    scoring_day: str,
    workers: int | None,
) -> pd.DataFrame:
    positions = np.array([position_of[lid] for lid in continuing.listing_id], int)
    dt_weeks = max(
        0.0,
        (pd.Timestamp(scoring_day) - pd.Timestamp(base.fit_day)).days / 7.0,
    )
    threads = workers if workers is not None else min(4, os.cpu_count() or 1)
    res = _score_continuing(
        base, positions, continuing.ask.to_numpy(float), dt_weeks, threads
    )
    q = np.exp(res["q"].astype(float))
    median = np.exp(res["pred"])
    return _table_from_rows(
        continuing,
        median=median,
        q=q,
        below_share=res["cdf"],
        unit_sd=res["unit_sd"],
        unit_ads=np.array([unit_ads.get(lid, 0) for lid in continuing.listing_id]),
        prev=[
            previous.get(lid, {"prev_ask": np.nan, "prev_day": None})
            for lid in continuing.listing_id
        ],
    )


def _new_table(
    today: Today, new: pd.DataFrame, at: np.ndarray, scale: float
) -> pd.DataFrame:
    medians, quantiles, shares, unit_sds, unit_ad_counts, previous = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for i, row in enumerate(new.itertuples(index=False)):
        found = today.frame.iloc[int(at[i])].to_dict()
        published = {
            key: (None if pd.isna(found.get(key)) else float(found.get(key)))
            for key in ("median", "lo95", "lo80", "lo50", "hi50", "hi80", "hi95")
        }
        scaled = {key: val * scale for key, val in published.items() if val is not None}
        medians.append(scaled.get("median", np.nan))
        # `drift_score.Q` has eight levels; a published `today.parquet` carries seven
        # (the 5% and 95% points are not kept), so those two slots stay NaN and the table
        # never reads them.
        quantiles.append(
            np.array(
                [
                    [
                        scaled.get(key, np.nan) if key else np.nan
                        for key in (
                            "lo95",
                            None,
                            "lo80",
                            "lo50",
                            "hi50",
                            "hi80",
                            None,
                            "hi95",
                        )
                    ]
                ]
            )
        )
        shares.append(interpolate_below_share(float(row.ask), scaled))
        unit_sds.append(found.get("unit_sd", np.nan))
        unit_ad_counts.append(int(found.get("unit_ads") or 0))
        previous.append(
            {
                "prev_ask": found.get("last_ask", np.nan),
                "prev_day": found.get("last_day"),
            }
        )
    return _table_from_rows(
        new,
        median=np.asarray(medians, float),
        q=np.concatenate(quantiles, axis=0),
        below_share=np.asarray(shares, float),
        unit_sd=np.asarray(unit_sds, float),
        unit_ads=np.asarray(unit_ad_counts, int),
        prev=previous,
    )


def _table_from_rows(
    rows: pd.DataFrame,
    *,
    median: np.ndarray,
    q: np.ndarray,
    below_share: np.ndarray,
    unit_sd: np.ndarray,
    unit_ads: np.ndarray,
    prev: list[dict],
) -> pd.DataFrame:
    """The site's Deals columns for one path's rows. `q` holds the eight quantiles of
    `drift_score.Q` (the 5% and 95% points are unread by the table)."""
    ask = rows.ask.to_numpy(float)
    out = pd.DataFrame(
        {
            "listing_id": rows.listing_id.astype(str),
            "url": "https://streeteasy.com/rental/" + rows.listing_id.astype(str),
            "building": rows.building.astype(str),
            "unit": [drift_deals.unit_label(p) for p in rows.page],
            "unit_id": rows.unit_id.astype(str),
            "neighbourhood": rows.neighbourhood.where(
                rows.neighbourhood.notna(), ""
            ).astype(str),
            "bedrooms": rows.bedrooms.to_numpy(float),
            "full_baths": rows.full_baths.to_numpy(float),
            "half_baths": rows.half_baths.to_numpy(float),
            "square_feet": rows.square_feet.to_numpy(float),
            "status": rows.status.astype(str),
            "ask": ask,
            "first_ask": rows.first_ask.to_numpy(float),
            "page_price": rows.page_price.to_numpy(float),
            "months_free": rows.months_free.to_numpy(float),
            "first_day": rows.first_day.dt.strftime("%Y-%m-%d").where(
                rows.first_day.notna(), None
            ),
            "days_on_market": rows.days_on_market.to_numpy(float),
            "prev_ask": [p["prev_ask"] for p in prev],
            "prev_day": [p["prev_day"] for p in prev],
            "model_median": np.round(median, 0),
            "model_lo50": np.round(q[:, 3], 0),
            "model_hi50": np.round(q[:, 4], 0),
            "model_lo80": np.round(q[:, 2], 0),
            "model_hi80": np.round(q[:, 5], 0),
            "model_lo95": np.round(q[:, 0], 0),
            "model_hi95": np.round(q[:, 7], 0),
            "discount_pct": np.round(100 * (median / ask - 1), 1),
            "below_share": np.round(below_share, 4),
            "unit_ads": unit_ads.astype(int),
            "unit_sd": np.round(unit_sd, 4),
        }
    )
    if "pet_policy" in rows:
        policy = rows.pet_policy.astype(object)
    else:
        policy = pd.Series([None] * len(rows), dtype=object)
    if "pet_policy_rows" in rows:
        rows_policy = rows.pet_policy_rows.astype(object)
        policy = policy.where(policy.notna(), rows_policy)
    out["pet_policy"] = [
        None
        if val is None or (isinstance(val, float) and math.isnan(val))
        else str(val).lower()
        for val in policy
    ]
    return out


def _enrich(table: pd.DataFrame, registry: Path) -> pd.DataFrame:
    reg = pd.read_parquet(
        registry,
        columns=_columns(registry, ["building", "label", "latitude", "longitude"]),
    ).drop_duplicates("building")
    reg = reg.set_index("building").reindex(table.building)
    table = table.copy()
    table["address"] = [drift_deals.title_address(v) for v in reg.label]
    table["latitude"] = pd.to_numeric(reg.latitude, errors="coerce").round(5).to_numpy()
    table["longitude"] = (
        pd.to_numeric(reg.longitude, errors="coerce").round(5).to_numpy()
    )
    return table


def _meta(
    base: Base,
    build: Build,
    table: pd.DataFrame,
    texts: pd.DataFrame,
    scoring_day: str,
    old_meta: dict,
    *,
    continued: int,
    new_units: int,
    dropped: int,
    changed: int,
    returning: int,
    unscored: int,
) -> dict:
    listed = table.cautions.explode().dropna()
    same = old_meta.get("run") == base.run
    gate = old_meta.get("gate") if same and old_meta.get("gate") else None
    if not gate:
        gate = {"market": drift_deals._gate(base.result)}
    meta = {
        "model": base.result["model"]["name"],
        "run": base.run,
        "gate": gate,
        "scoring_day": scoring_day,
        "ads": int(len(table)),
        "cautions": {
            "ads": int(table.cautions.map(bool).sum()),
            "by_code": {
                code: int((listed == code).sum()) for code in cautions_module.CODES
            },
            "ads_with_text": int(texts.description.notna().sum()),
            "ads_with_deposit": int(texts.deposit.notna().sum()),
        },
        "published": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backtest_run": (
            old_meta.get("backtest_run")
            if same
            else (
                base.run if base.result.get("split") in ("onefit", "unified") else None
            )
        ),
        "heldout": old_meta.get("heldout") if same else None,
        "daily_refresh": {
            "base_run": base.run,
            "fit_scoring_day": base.fit_day,
            "ads_sha256": build.ads_sha256,
            "rows_sha256": build.rows_sha256,
            "pipeline_built": build.built,
            "continued_ads": int(continued),
            "new_unit_ads": int(new_units),
            "dropped_ads": int(dropped),
            "unscored_changed_ads": changed,
            "unscored_returning_ads": returning,
            "unscored_new_units": int(unscored),
        },
    }
    return meta


def _write(out: Path, table: pd.DataFrame, meta: dict, validation: Path) -> None:
    """Write the four files into a staging folder, check them, then swap them into `out`
    with `meta.json` last."""
    if table.empty:
        raise SystemExit("the Deals table is empty")
    out.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging-", dir=out.parent))
    try:
        table.to_parquet(staging / "deals.parquet", index=False)
        text = table.to_json(orient="records")
        (staging / "deals.json").write_text(text)
        meta["deals_sha256"] = _sha_bytes(text.encode())
        if validation.exists():
            shutil.copy2(validation, staging / "validation.json")
            meta["validation_sha256"] = sha256(staging / "validation.json")
        else:
            meta["validation_sha256"] = None
        (staging / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        back = pd.read_parquet(staging / "deals.parquet")
        if back.empty:
            raise SystemExit("staged Deals table is empty")
        if sha256(staging / "deals.json") != meta["deals_sha256"]:
            raise SystemExit("staged deals.json does not match its recorded sha256")
        for name in ("deals.parquet", "deals.json", "validation.json"):
            source = staging / name
            if source.exists():
                os.replace(source, out / name)
            elif name == "validation.json":
                (out / name).unlink(missing_ok=True)
        os.replace(staging / "meta.json", out / "meta.json")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=("publish",))
    p.add_argument("--site-root", type=Path, default=SITE_ROOT)
    p.add_argument("--pipeline-catalog", type=Path, default=CATALOG)
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument(
        "--run", help="the base gate-passing run (default: the published meta's)"
    )
    p.add_argument("--runs-dir", type=Path, default=RUNS)
    p.add_argument("--out", type=Path)
    p.add_argument("--force", action="store_true", help="rewrite even when up to date")
    p.add_argument(
        "--workers",
        type=int,
        help="threads for the exact quantiles (default: up to eight)",
    )
    args = p.parse_args(argv)
    meta = publish(
        site_root=args.site_root,
        pipeline_catalog=args.pipeline_catalog,
        registry=args.registry,
        run=args.run,
        runs_dir=args.runs_dir,
        out=args.out,
        force=args.force,
        workers=args.workers,
    )
    if meta is not None:
        print(json.dumps(meta["daily_refresh"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
