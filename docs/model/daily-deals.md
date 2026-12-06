# The daily Deals refresh

The Deals page is ranked by a weekly fit. Between fits it used to freeze: a price cut, a
rented ad, a new listing or a fresh pet policy waited for the next `drift_deals publish`, up
to a week. `rentfrontier.drift_deals_daily` and `ops/deals-daily` now re-score the newest
pipeline build every morning with the same gate-passing fit, so the page is a morning old
rather than a week old.

## What it may and may not do

The base fit is the one `site/deals/meta.json` names (or `--run`). It must have passed the
convergence gate; a fit that missed it is refused, exactly as `drift_deals.publish` refuses
one. The refresher never fits anything, never reads a rent as a feature, and never invents a
number:

- **A continuing ad** (the fit held it out on its own scoring day) keeps the fit's exact
  predictive distribution for that ad. The walk is carried forward as `drift_today.walk`
  does: the mean moves `g` per week and the variance grows `tau^2` per week. The fresh ask is
  scored with `drift_score.score_rows(..., exact=True)`, so `below_share` and the quantiles
  are the same quantities the weekly table publishes.
- **A new ad in an apartment the fit knows** (`today.parquet`, written from the same base
  run) takes that apartment's published quantiles, scaled by the same walk. Its
  `below_share` is the probit/log-rent interpolation `apartments.site.lookup` uses, and
  `unit_ads`, `unit_sd`, `prev_ask` and `prev_day` come from the same row.
- **A new ad in an apartment the fit has never seen** is not scored. It is counted in
  `meta.json`'s `daily_refresh.unscored_new_units` until the next weekly refit scores it.

Only the boroughs the base fit trained on are kept. The served fit covers Manhattan, Brooklyn
and Queens (the `mbq` dataset), so a Bronx, Staten Island or New Jersey ad cannot enter a table
ranked by it. The borough is read from the building registry's BBL; without a registry `bbl`
the refresher falls back to the base dataset's neighbourhoods.

## The files

The four site files are written into a staging folder and swapped in:
`deals.parquet`, `deals.json`, `validation.json`, and `meta.json` **last**. The site trusts
`meta.json` only when its `deals_sha256` matches `deals.json`, so a reader never sees a table
and a hash that disagree. `validation.json` is carried over unchanged; the weekly fit's
backtest is still the validation of the model.

`meta.json` keeps the weekly fields (`model`, `run`, `gate`, `scoring_day`, `ads`, `cautions`,
`published`, `backtest_run`, `heldout`, `deals_sha256`, `validation_sha256`) and adds:

```json
"daily_refresh": {
  "base_run": "...",
  "fit_scoring_day": "2026-12-05",
  "ads_sha256": "...",
  "pipeline_built": "2026-12-06T12:15:53+00:00",
  "continued_ads": 9981,
  "new_unit_ads": 0,
  "dropped_ads": 0,
  "unscored_new_units": 0
}
```

The refresher is idempotent: when the newest build's ads file is the one the table was made
from it prints `already up to date for <sha12>` and exits 0 without touching a file.
`--force` rewrites anyway.

## Running it

```sh
ops/deals-daily
```

The wrapper holds `/data1/apartments/tmp/deals-daily.lock`, waits briefly while
`apartments-pipeline-build.service` or `apartments-registry-extend.service` is active, takes
the newest `external/registry/*-extend*/registry.parquet`, and runs the module from the master
checkout with `/data1/apartments/venvs/serve-frontier/bin/python` (or `uv run --locked`).
`ops/systemd/apartments-deals-daily.timer` runs it at 06:15 New York time, after the 05:35
StreetEasy top-up and its pipeline build.

A direct run stages anywhere:

```sh
python -m rentfrontier.drift_deals_daily publish \
    --site-root /data1/apartments/site \
    --pipeline-catalog /data1/apartments/pipeline/datasets/catalog.ndjson \
    --registry REGISTRY.parquet \
    --out /data1/apartments/tmp/deals-dry
```

The real run on 2026-12-06 re-scored 9,981 continuing ads in about two minutes and peaked at
3.7 GiB, so the service caps it at 5G with swap off. `drift_deals_daily.SCORE_CHUNK` (128
rows) and the four scoring threads are what keep the exact quantiles inside that cap.
