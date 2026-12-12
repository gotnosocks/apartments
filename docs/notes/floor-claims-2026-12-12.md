# Recover explicitly advertised floors for homes with missing floor data

## Before confirmation, December 12

The December 11 archive contains 2,867,342 rows. A floor inferred
from the unit label appears on 1,733,640 and an explicit source floor
on 25,177. The latter already includes several description patterns,
so agreement there would not give independent evidence. The remaining
1,108,525 consist of 982,648 unresolved or conflicting labels, 112,183
labels above the captured building height and 13,694 two-digit labels
without a recorded building height.

Aim to fill an unknown model input for this ad only. Never change a
known floor, infer physical height or change a building's estimated
height based on text. Restrict to unresolved labels, exclude names
that imply a garden, lower level or penthouse, and require a positive
captured building height at least as large as the claimed ordinal.
Use only statements about this unit. Do not infer floor from flights,
walk-up wording alone, views, amenities or top-floor marketing.

The [screen](floor-claims-2026-12-12/inventory.py) identified 139,339
unresolved labels with possible floor wording. In even-hash buildings,
prior ads of the same fitted unit with distinct long or short copy on
the same page agreed exactly on 92–93% of direct, subject and location
claims, compared to 86% for walk-ups. The initial discovery pass included
flights and unknown building heights. It misread “forty second floor”
as 2. Exclude those compound numbers, flights, and plural inventory
claims before testing on odd-hash buildings. Do not use prices or errors
for the decisions.

### Checks

Use the three remaining routes in [claims.py](floor-claims-2026-12-12/claims.py).
For each, require 95% agreement on a masked sample of 100 different
buildings with unknown floor. Both readers must give the claimed
ordinal for the advertised unit. Count ambiguity and disagreement as
failures. Include 60 comparison ads with other floor mentions. Use
direct descriptions of an apartment, statements about the subject's
floor and location phrases as separate groups. The extraction test
measures what the ad states. It cannot validate the broker's accuracy.

On the reserved archive half, compare each route against usable unit
label proxies and against earlier descriptions of the same apartment
on the same page with different copy. For label proxies require at
least 95% agreement within one floor. For prior descriptions require
at least 90% exact agreement and 97% within one floor. Report group
sizes. No physical-floor claims. A model trial requires at least 500
affected closed ads across the two halves of the alternate test draw
and at least 100 affected ground-floor or fifth-floor-and-up ads.
Keep scope to actual newly observed floors and the existing mean
columns. Predictions and design checks must precede any fit.

## Masked results and implementation

The [paired reads](floor-claims-2026-12-12/reviews.csv) rotate all three
pairings of Google, Anthropic and OpenAI across six shuffled packets.
Both readers matched the direct claim on 98 of 100 ads. One reader
abstained when an ad described its fourth floor as the top floor. In
another case a reader reported 6 for an explicit 7. Both remain failures.
On the 60 comparisons the readers agreed on an ordinal 32 times, both
abstained 24 times and disagreed four times. This is a conservative
screen that misses real statements.

Only the direct route passed [all checks](floor-claims-2026-12-12/checks.csv).
It matched 5,478 of 6,188 unit labels exactly and 5,979 within one.
Against earlier descriptions the corresponding counts were 780 and
824 of 835. Subject claims got unanimous readings but only 4,444 of
4,681 label comparisons within one, below 95%. Location phrases got
94 of 100 and 4,047 of 4,455 within one. Repeated wording, shared
templates, discrepancies between the marketed and physical floors
and a reused unit page can all distort these checks.

The [optional builder](../../frontier/src/rentfrontier/b0floorclaims.py)
replays the raw description screen on the last captured ad, independent
of all review decisions. It adds a nullable ordinal to the B0 frame.
It leaves the pipeline rows, observed floors, floor counts and history
untouched. An earlier description may have been different. There
are 11,057 additions before enforcing [history timing](ask-chronology-2026-12-12.md)
and 11,046 after. The [preflight](floor-claims-2026-12-12/trial.py)
found exact agreement with the original screen and no difference in
any existing field or row order. On the stricter draw 958 closed
and 44 open test ads have additions. Of the 958, 473 are in the
reserved building half and 371 are on the first or fifth and higher
floors. The [design replay](floor-claims-2026-12-12/design.py) checked
all 220,140 ads in those 6,527 buildings. Only the 11,046 selected rows
changed, in nine existing floor columns.

### Predictions before scoring

Applying mean coefficients from the previous fractional-bedroom fit
to these column changes gives a median absolute shift of .00256 log
points for the 958 closed ads. Only 82 shift by over .01 and just four
by over .02. Before spending on a full fit, score the test-only change
on the stricter chronology posterior if that fit passes diagnostics.
For each saved draw, add the change in the floor columns times that
draw's coefficients to the predicted location. Hold training and
uncertainty components fixed. Reproduce the unchanged density and CDF
first, use exact predictive medians in both arms and the same
building-clustered comparison. This tests the use of additional ad
information at prediction time. It cannot estimate what the training
changes would do.

Expect a small positive change of 0–10 nats on the 958 and under 2%
relative change in median absolute log error. Expect most movement in
elevator buildings. Report each building half, both elevator groups
and the 44 active ads separately. Proceed to a full comparison against
the same timing control only if closed ELPD improves by over two
building SE, the reserved half is positive, median absolute log error
does not increase, and central 80% coverage moves no more than one
point further from 80% on the 958. Keep the same coefficient set,
chain settings and split. This rule controls further spend. It does
not confer independent replication on a subsequent fit.

### Fixed-posterior decision

[Scoring](floor-claims-2026-12-12/fixed.py) reproduced the baseline
density and CDF to absolute tolerance 1e−10. The [paired measurements](floor-claims-2026-12-12/fixed.csv)
give +0.63 ± 3.39 nats across the 958 closed ads, with 478 improving.
Median absolute log error rose .38%, from .04123 to .04139. Central
coverage moved from 83.82% to 83.72%. Both forecasts for the aggregate
were in range. The 164 elevator cases gained 0.68 ± 3.22 nats and
the 794 others lost 0.05 ± 1.08. The elevator cases account for most
of the uncertainty. The reserved half gained 0.75 ± 2.00 nats and
the discovery half lost 0.12 ± 2.74. On 44 open ads the change was
−0.60 ± 0.46. The density and median error requirements both failed.
Leave the parser optional and skip the full fit.
