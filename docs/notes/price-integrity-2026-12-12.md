# Does the concession belong to the same listing episode?

## December 12, 2026. Design before confirmation

The [text offer review](concession-quality-2026-12-12.md) found that even
an explicit statement in the newest capture can disagree with a structured
entry. Investigate a narrower, chronological question using only the
listing's own recorded events. The target audit is kept apart from all
feature extraction. No price, ratio or finding from this study may enter
a predictor. Do not select rows from residuals.

The [price history model](../../pipeline/models/ads/kept_changes.sql)
discards late changes after an ad leaves the market, normally more than
seven days later. It has exceptions for ads returning to active status
and for the posting date. The [concession model](../../pipeline/models/analysis/concessions.sql)
chooses the first retained gross price that nets to within one dollar
of the recorded net. If none fits, it assumes the offer starts at the
last retained price. The latest terms can therefore travel backward
from a discarded event onto the earlier listing.

### Discovery

The [snapshot](price-integrity-2026-12-12/snapshot.py) covers all
2,867,342 fit-ready listings and reconciles the page price and valid
structured months against the raw records. There are 236,413 structured
offers. In discovery buildings, 834 of 119,472 net targets differ by
more than one dollar from the terminal net field. The terminal field
can be stale. Of the 834, 742 have a terminal price change over seven
days beyond the off-market date. Replaying the retained events narrows
this to 737 supported only by a discarded terminal price, including
706 whose earlier ask actually received a discount. The 31 other rows
include already-net protection. A discrepancy in isolation proves
neither figure correct.

### Scope and tests

Use the existing building hash split. In confirmation, count the terminal
matches, actual adjustments, elapsed times, and available earlier versions.
Independently compare source-level reconstruction to the pipeline rule.
Require exact agreement on flagged IDs, no alteration of active or
reopened ads, no removal where a retained or in-window price supports
the stated net, and no change to the ordinary unmatched fallback. Also
test missing net, an alternate page price, placeholder changes and the
configurable stale window on a fixture.

The candidate applies only when a closed ad's last price event matches
its page price, is beyond the configured cutoff, was actually discarded,
and matches the net field after applying the terms within one dollar.
No first, retained or in-window price may support that same net. Preserve
the on-day exception. Mark it for review. An experimental build may
withhold these terms to measure sensitivity. The presence or absence
of a historical concession is unobserved for most of these listings.
Do not silently substitute a new production target, apply a second
discount, or claim a model improvement by changing holdout outcomes.

## Findings

[Counts by snapshot and half of buildings](price-integrity-2026-12-12/counts.csv)
cover all listings, including open ads and ordinary offers. The flagged
rows were all closed.

| December 11 population | Discovery | Confirmation |
|---|---:|---:|
| Valid structured offers | 119,472 | 116,941 |
| Net field differs from target by over $1 | 834 | 767 |
| Only a discarded terminal price supports the net | 737 | 603 |
| Earlier gross ask actually discounted | 706 | 581 |
| Terminal change over 90 days late | 208 | 115 |
| Earlier capture found before the final price event | 8 | 4 |

This gives 1,340 review candidates across 533 buildings. The median
lag was 42 days, with a range of 8 to 3,012. Of these, 1,287 received
a discount with median size $449.17 a month. The remaining 53 already
matched the recorded net within $1 and were left alone. The December 5
snapshot has 1,338 candidates, 1,285 discounted. Neither figure measures
the prevalence of wrong rents.

The earlier records are thin. Of 12 available before the final event,
five already show the same months and lease length. One agrees with
both the terms and the earlier gross ask. Only one of the 12 was seen
by the original close date. The latest terms may still have been on
offer at the earlier price, so leave current training targets unchanged.

### Pipeline behavior

The [new indicator](../../pipeline/models/analysis/concessions.sql)
identifies this timing conflict. The build catalog counts it before
unit-month deduplication. The [read-only full replay](price-integrity-2026-12-12/validate.py)
found 1,343 such records among 237,636 pre-deduplication concessions.
Every pre-existing field matched the materialized table in both
directions. After the usual exclusions the 1,340 flagged IDs exactly
matched the raw payload analysis. All 2,867,342 current asks, gross
prices, terms and areas matched on the default path.

For isolated sensitivity analysis, set
`PIPELINE_WITHHOLD_STALE_CONCESSIONS=1` and pass separate `--state`
and `--out` directories to the build. It refuses the shared state
and output paths. The catalog records the choice. The observations
converter requires an explicit rows path to select that build.
Replaying the ledger SQL against the same retained IDs changed terms
on 1,340 rows and asks on 1,287. No other row, square footage or
gross price changed. This is a fixed-membership sensitivity check,
not a production rebuild. Ads retain their raw terms. Keep this
experimental output out of the live feed and all scoring comparisons.

To reproduce, prepare the matching identity snapshots first, then run
`snapshot.py`, `events.py` and `replay.py` in this folder with each
of `archive` and `fit`. Run `evidence.py` to compare earlier captures.
It uses the latest available earlier version by first observation date.
The independent payload replay orders changes by day and source index.
The full replay uses the pipeline's deduplicated timestamps and status
events. Run `validate.py PATH_TO_DECEMBER_11_DUCKDB` for the equality
checks and an ID-only review queue with lag, year and flags at
`output/prices/review.csv`. That database must represent this snapshot.

All 324 pipeline tests passed, including the two default path guards,
selection by explicit catalog line, replay of ordinary unmatched offers,
the seventh-day boundary, active and reopened ads, missing net, page
mismatch, a repeated placeholder and the extended 30-day window.
