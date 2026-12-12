# Do discounts disappear when an ad closes?

The [frozen forecasts](frozen-market-2026-12-12.md) showed upward
revisions of net asks at unchanged gross. This study is about how
to label a past offer. No later data belongs in its predictors.

### Design before screening the archive

Use all December 11 listings captured both ACTIVE and subsequently
in a different status, with the corresponding December 5 study as
a stability check. Separate recent transitions from previously
observed ads. Compare the last active answer with the endpoint and
compare losses against ads that stayed active across different
successful fetches. In each comparison use one pair per listing and
require unchanged gross price. Count structured offers only when a
positive discount shorter than the lease reproduces the stated net
within one dollar. Loss requires all three structured fields empty.

For review only, narrow to an eligible ad with a terminal status,
unchanged identity, layout, gross and price history, a single
active span, no intervening pause, an exit within a week of the
observed offer and a pipeline net equal to the unchanged gross.
Check whether the ad's description still explicitly advertises that
concession. A deleted or rewritten description is different from
unchanged text that still advertises an incentive. Measure how much
these cases affect the frozen scores. This screen cannot establish
that the landlord would have honored the terms. Keep the two targets
separate. Do not overwrite asks or add discounts to training rows.

### Archive and consecutive-answer results

The [raw pair check](exit-terms-2026-12-12/audit.py) reused the
[matched captures](last-active-2026-12-12.md). In the
[results](exit-terms-2026-12-12/summary.csv) on December 5,
455 of 1,988 eligible transitions with stable gross and a verified
offer lost every structured term. On December 11 it was 540 of
2,474, including 84 of 500 newly observed cases. By comparison,
one of 2,033 eligible ads that stayed active across the last two
successful fetches lost its offer.

The new [response monitor](../../ops/pipeline/offer_changes.py)
uses the signed export and its pinned answers table. It agrees on
every non-active status count. It can look back past other statuses
to a prior active capture, hence three additional active controls
with intervening statuses. The [full breakdown](exit-terms-2026-12-12/monitor.json)
includes all 26,737 pairs. On consecutive answers **at most one
New York calendar day apart**, the loss counts on eligible rows
with verified offers at the same price were 64/211 RENTED,
49/193 DELISTED, 0/107 NO_LONGER_AVAILABLE and 1/2,032 ACTIVE.
Elapsed time alone does not explain the contrast. Differences in
buildings, agencies, status selection or advertising practices
could contribute.

Run `python ops/pipeline/offer_changes.py STATE.duckdb ADS.parquet --queue NEW.csv`
in the pipeline environment. The queue gives only the two response
IDs, listing, status, elapsed days and whether the successful
captures were consecutive. Recheck both responses before use. Of
541 December 11 queued cases, 540 moved out of ACTIVE. Neither
feed the queue to a design nor treat it as a list of corrections.

### Narrower evidence

The stricter rule selected 310 for review, including 200 RENTED,
103 DELISTED and seven NO_LONGER_AVAILABLE. Median elapsed time
from the active capture to the reported exit was two days, and
the median implied monthly difference was $388.15. 165 descriptions
were unchanged and nonempty. None met the earlier narrow net-language
parser's conditions. Text is not required for a structured offer.

The [packet](exit-terms-2026-12-12/packet.py) included all 134
pairs with a broad incentive keyword in either version and 25
random others. Two independent readers used a [masked rubric](exit-terms-2026-12-12/rubric.md).
The [checked votes](exit-terms-2026-12-12/votes.csv) agree on six
earlier offers, five omitted later and one still present. Neither
reader found an explicit withdrawal. A generic mention of specials
was a common source of ambiguity. Omitting terms from the latest
record need not imply a change in what a renter could negotiate.

### Prediction sensitivity

On the [three frozen fits](frozen-market-2026-12-12.md) compare
the identical prediction at the initial and later asks for members
of the private queues. The [narrow groups](exit-terms-2026-12-12/scores.csv)
lost 34.81, 37.08 and 49.55 nats for November 23, November 30 and
December 5 respectively. On December 5, 47 of 65 original asks
fell in the central 80% intervals but only 33 later asks did.
The earlier forecast might predate the last active capture, so
membership need not imply a raise from that forecast date.
This [sensitivity check](exit-terms-2026-12-12/impact.py) was
motivated by those same outcomes. It neither identifies the true
price nor estimates gains from a refit. Keep targets unchanged and
track both observations in subsequent evaluations.
