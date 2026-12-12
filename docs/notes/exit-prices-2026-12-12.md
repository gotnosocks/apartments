# When does a revised gross ask first appear?

### Protocol

The [frozen evaluation](frozen-market-2026-12-12.md) found increases
in gross asks as well as lost discounts. The pipeline allows a short
grace period for revisions, but an edit on the exit date need not
have been advertised while the apartment was still available.

Check all eligible listings with terminal statuses and a single
active spell on the original December 11 archive. Count where the
latest gross ask agrees with the final retained price change. Compare
that change's timestamp with the actual exit in the last reported
history, distinguishing exact ties, earlier and later on the same
New York day, earlier dates and later dates. Separate first entries,
unchanged prices, and increases and cuts from the preceding kept
price. Report ambiguous or missing evidence separately. Compare the
reported rented price where present without treating it as a lease.

Then check the three frozen forecast cohorts separately. For changed
gross asks, test whether the revised figure was present on the page
at the last observed ACTIVE capture before the terminal response.
Absence from those captures cannot show that the amount was never
advertised. Count how often the revision and exit share a timestamp.
Keep this evaluation retrospective and separate from the predictors.
Do not change any labels or the existing grace period on this evidence.

### Same-day follow-up plan

The initial [census](exit-prices-2026-12-12/archive.csv) found
87,512 increases earlier on the exit day, versus 5,957 exact ties.
Of the 144 raised net asks with changed gross prices in the
December 5 [frozen sample](exit-prices-2026-12-12/frozen.csv), 123
had an edit earlier that day. None of these 123 revised prices
appeared on any observed ACTIVE page between the two snapshots.
For comparison, 18 of the 21 with edits on an earlier date did.

Before looking at elapsed seconds, distinguish changes up to 60
seconds before exit, then up to five minutes, one hour, and the rest
of the day. Count exact ties separately. Check cuts alongside raises,
the status at exit, whether the new amount repeats an earlier price,
and whether the previous amount is consistent within a dollar with
one month free on a year at the final price. This arithmetic alone
cannot demonstrate that terms were offered. Quantify how often the
last active answer already carried the price in each group. Check
score sensitivity for revisions within a minute including ties, with
no revised ask observed in the available active captures. Compare
with outcomes outside this group. Report separately from the
study of offers disappearing at unchanged gross. Treat as exploratory.

### Verify advertised amounts

Before reading text, take the subset of the one-minute revisions
(including ties, both directions) whose last ACTIVE page price
matched the preceding retained price and was captured strictly
before the final edit. Use a different population of same-day
revisions more than an hour before exit as a comparison. Verify the
amounts, timestamps, statuses and last active page against actual
payloads. Look for both amounts in the ACTIVE text. Include all
exact numeric matches and random nonmatches. Substitute randomly
assigned tokens for the two amounts, mask contacts and other prices,
and use independent readers to classify the role of each token.
Avoid attributing a building-wide example or fee to this unit.
Silence is uninformative. This check cannot identify a signed rent.

### Findings from the time and text checks

All 2,867,342 rows are accounted for, including nonterminal and
reopened histories. For a comparable single-spell revision the final
kept event must explain the latest gross. Match by ordinal after
removing zero events and before dropping placeholders. Conflicting
status timestamps and ties at the final price are separate groups.
In this [comparison](exit-prices-2026-12-12/seconds.csv), 68,754
of 93,469 exit-day increases at or before closure fell in the last
minute, including ties. So did 9,770 of 35,804 cuts. These counts
use the same New York calendar day. For increases in the minute
strictly before exit, the median gap was five seconds and the median
increase was $300. Among 690 tied or last-minute increases with an
ACTIVE capture before exit, six last active pages carried the revised
price and 644 carried the preceding amount. Only a small, recent
subset of the archive has such captures. The source field for a
rented amount is too sparse for validation.

[Verified active text](exit-prices-2026-12-12/proof.py) covered 669
last-minute cases and 113 earlier controls whose last active page
carried the preceding price before the edit. A search for the exact
numbers, allowing commas and ordinary decimals, found matches on
24 and four ads respectively. It can miss abbreviated, rounded and
unusually punctuated amounts. Both readers assessed these 28 and
30 random nonmatches using the [same rubric](exit-prices-2026-12-12/rubric.md).
The [role comparison](exit-prices-2026-12-12/roles.csv) includes
one ad explicitly offering different prices for different durations.
Both readers marked both figures unclear on 14 shorthand ads. In
all 14, applying the intervening fraction as free months to the
later price [reproduces the preceding price](exit-prices-2026-12-12/arithmetic.csv)
within $1. Twelve used the same two-on-fourteen pattern. This
suggests an alternative explanation for some raises. No extrapolation
to ads without quoted numbers is warranted.

### Why separate the outcomes

[Rescoring the same predictions](exit-prices-2026-12-12/seconds.py)
on the [three dates](exit-prices-2026-12-12/scores.csv) showed a
large effect even though total differences were small on December 5.
Among 109 final-minute revisions with changed gross and no observed
revised price on an active page during follow-up, 106 net asks rose.
The later targets scored 52.92 nats higher. Across the remaining
1,274 outcomes the later targets lost 53.61 nats. The corresponding
pairs of changes for November 23 and 30 were +45.45 and −90.98, then
+60.96 and −31.09. Selection on price movement means these are
sensitivity checks. The better score cannot establish that a given
amount was available. Keep the two observations distinct.

### Check on existing model comparisons, specified before scoring

Apply the same monitor to the **December 5** original pipeline,
pinning the event tables from that day. Check how much of the
fractional-bedroom results in both comparisons comes from closed
test listings with a last-minute revision. Keep every training
history, model and prediction unchanged. Report affected and
remaining groups separately, including the primary sample, without
altering any prior decision or its criteria. No additional fits.

### Reusable review queue and existing scores

Run [exit_revisions.py](../../ops/pipeline/exit_revisions.py) with
`STATE.duckdb rows-HASH.parquet --queue NEW.csv` in the pipeline
environment. It checks the rows and ads exports and resolves the event
tables from their catalog. The private CSV has IDs, status, timing,
direction and seconds to exit. It omits rents and text. It drops
ambiguous prior prices, invalid amounts and exits later than the
capture, and counts across midnight. This gives 78,513 review cases
on [December 11](exit-prices-2026-12-12/monitor.json), including
two across midnight, versus 78,524 with the same-day study definition.
The command changes neither the source nor any training input.

The independent [December 5 queue](exit-prices-2026-12-12/fit.json)
identified 78,375 cases. [Checking the stored paired predictions](exit-prices-2026-12-12/sensitivity.py)
found one among the 185 primary fractional-bedroom ads in the
original test and three among 178 in the replication.
[The remaining ads](exit-prices-2026-12-12/sensitivity.csv)
contributed +21.42 ± 5.57 and +8.66 ± 4.46 nats respectively.
The first primary group includes open listings under the original
protocol. Both edited-closed groups remain positive when these
revisions are set aside. The first result still clears the original
threshold and the second still misses. This check only isolates the
test outcomes. It leaves training exposure unchanged.

Use the same [data root](frozen-market-2026-12-12.md) for
`frozen.py` and `seconds.py`. The [raw capture check](exit-prices-2026-12-12/proof.py)
uses the [last-active pairs](last-active-2026-12-12.md), and
[votes.py](exit-prices-2026-12-12/votes.py) uses the two masked
reader files in the local study directory. No body copy or reader
quotes are in these results.

### Relation to prior work

The [November timing study](closing-asks-2026-11-11.md) already
documented clustering of raises at closure. Its
[five-minute repricing experiment](deals-closingraise-2026-11-20.md)
found costs elsewhere in the market. The present one-minute measure
is a review flag, stricter on timing, covering both directions and
using the actual last exit of a single span. The paired ACTIVE
responses and original forecast scores add evidence on what was
observed in real time. These results provide no reason to adopt
blanket repricing.

### Elapsed seconds at a clock change

A seven-day synthetic capture near the spring clock change exposed
an extra hour in DuckDB's subtraction of two zoned timestamps in
a New York session. Measure the interval as the difference in UTC
microseconds, and keep New York time for date grouping. Tests cover
the 60 and 61 second boundaries across both clock changes and local
midnight. Both source audits and both private queues reproduced
byte for byte with the correction, including all 78,375 flagged
edits in the fitted source and 78,513 in the December 11 archive.
