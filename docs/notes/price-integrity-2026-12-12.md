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
