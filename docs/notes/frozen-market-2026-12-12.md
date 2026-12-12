# Can the final archive reconstruct an earlier market?

### Protocol before comparing the snapshots

Use every available distinct scoring day with a five-borough market
dataset, November 9, 18, 20, 23, 30 and December 5. For November 23
use the latest rebuild on the same collection. Keep each historical
sample as built. Compare with a separate December 11 build from the
original catalog, before the staged exclusions and furnishing change.
Use historical scoring days, including the collection that ran
past midnight. Never equate the day with a known instant of capture.

Reproduce the [calendar rule](../../frontier/src/rentfrontier/market.py)
on December 11 for each earlier date. Tabulate the full intersection
and differences, separating new coverage from reclassification. Among
earlier open ads now assigned to training, measure how often the
latest ask or the ad's layout changed. Check if the error remains
when the ending date precedes the cutoff by more than one day. An
ad captured open on the scoring day could close later the same day.
This is a disagreement between two estimands, insufficient evidence
that dates were misrecorded. Quantify the amount of later information
on the other side too, including ads that first appeared after the
original collection but would have qualified historically.

Evaluate a stricter prospective alternative. Preserve the earlier
market's split, training set and features. Attach the later ask as a
separate outcome only to a unique earlier open listing with stable
identity and layout, later evidence of closure and a fresh response.
Do not take a future row as evidence of availability on the earlier
day. Keep unresolved, later missing, changed and reopened cases in the
accounting. Count the impact of eligibility decisions. A final
advertised ask is not a signed lease. Right censoring, edits and
listing reuse limit inferences, especially on the six-day sample.
No new fit, live data writes, rank selection or manual relabeling.

### Outcome rule before counting

Use an earlier ACTIVE answer collected on the scoring day or the
preceding New York day. Report paused and stale ads separately.
Require an unchanged, nonempty page, canonical unit, building and
first date, unchanged beds and baths, and no change between two
known areas. The later market must still include the ad. Require a
different response captured after the earlier scoring day, with
RENTED, NO_LONGER_AVAILABLE or DELISTED and a dated exit strictly
after that day. Require the most recent payload to agree with the
response time, listing and terminal status. Read its ordered status
changes and require a single active span, with no conflicting exit
or later return. An earlier paused ad never supplies a fresh active
forecast. Reject later asks dated past the exit and missing or
nonpositive prices. The outcome is the later market's net-effective
latest ask. Keep all earlier open rows in a separate evaluation
file and make the outcome missing on every rejection. These are
eligibility rules for evaluating later evidence, not training rules.

### Frozen prediction check

Three archived one-fit samples from before December 11 with saved
scores and passing diagnostics cover November 23 (five boroughs),
November 30 and December 5 (three boroughs). Exclude the November 30
five-borough run because it failed convergence. For November 23
use the actual fit's original collection b157a29 instead of the
6187fa6 rebuild used in the calendar check. Identify the cohort from
the full parent and prove its open fields agree with the fitted
subset. Require the held mask, listing order, dates, log asks, stored
posterior targets and re-evaluated log densities to agree.

On eligible ads compare the same predictions at the old and later
net asks. Count cuts and raises, median absolute log error, central
80% coverage and log score change. Expect moves down to outnumber
moves up and the later targets to differ most over the longest
horizon. The same ads can recur across dates, coverage changed and
closure selects a particular group. Do not pool results, tune the
model or infer the effect of switching models from this comparison.

Before attaching outcomes, additionally reject an ambiguous timestamp
with two distinct status claims and an earlier canonical unit and page
shared by multiple open listings. The latter avoids double weighting
an offer with two ad IDs. Strip exit dates as well as amounts from
every rejection. The ads export uses timestamp instants and the model
uses the net ask in the rows file. A capture outside the two allowed
New York dates is reported as `outside_capture_window`.

### Calendar reconstruction

We ran the unchanged calendar command on the original December 11
build for each scoring day. The [full sets](frozen-market-2026-12-12/membership.csv)
include both train and open rows. Each row of the table below is
one original open cohort divided into three disjoint destinations.

| Scoring day | Open then | Open in replay | Train in replay | Aside or absent |
| --- | ---: | ---: | ---: | ---: |
| Nov 9 | 6,774 | 3,651 | 948 | 2,175 |
| Nov 18 | 6,565 | 2,883 | 776 | 2,906 |
| Nov 20 | 6,502 | 2,637 | 750 | 3,115 |
| Nov 23 | 6,199 | 2,279 | 685 | 3,235 |
| Nov 30 | 10,159 | 2,423 | 2,000 | 5,736 |
| Dec 5 | 10,511 | 1,730 | 757 | 8,024 |

The replay can also add ads to the test. Of its 2,081 December 5
test listings, 333 were in the actual training set and 18 were
absent. Of the 1,730 shared test listings, 327 changed ask, and
four changed a layout field or building. Using a later target is the
point of this test. Using later features for it is avoidable when
a real snapshot exists.

The [status breakdown](frozen-market-2026-12-12/status.csv) and
[capture dates](frozen-market-2026-12-12/timing.csv) show why 757
moved into training. Of 515 recently captured ACTIVE listings,
436 later showed IN_CONTRACT and one was in review. All 437 lacked
a dated exit. The calendar code uses the last ask date in that
case. Of the remaining 78, the later end date was the capture
day for 70, before it for eight. The other 242 of 757 were
already paused, which the frozen market counts as open. Fourteen
of the 757 had changed asks. The proxy date is the later of
the exit and last ask date, using the ask alone where the exit is
missing. A proxy before the scoring day does not prove an exit.

November 30 has an additional problem. Of 2,000 reclassifications,
1,533 had earlier records at least two days old. Of 964 such
ACTIVE listings later showing a terminal status, 829 have a proxy
date *after* the old capture. There is no basis to call those cases
incorrect closures. Keep calendar tests labeled as retrospective,
and evaluate new data changes with frozen forecasts where available.

The [comparison](frozen-market-2026-12-12/compare.py) and
[date check](frozen-market-2026-12-12/disagreements.py) take a
directory with the unaltered December 11 NYC sample passed through
`rentfrontier.market` as `market/` and the six same-source
`--as-of` builds named for the dates in ISO format.

### What the final history missed

A [check against the pinned answer and episode tables](frozen-market-2026-12-12/crosscheck.py)
found that the [first pass](frozen-market-2026-12-12/first-pass.csv)
matched every final single-span history and both response IDs. Yet
one accepted December 5 listing had an observed terminal answer
and then an ACTIVE answer during follow-up. Other dates showed up
to two, and the December 5 group included ten ads seen paused.
The final history need not preserve what appeared between snapshots.

Before scoring, tighten the rule to abstain on any intervening
paused or terminal payload. Use the first and last capture of every
distinct payload, looking strictly between the two matched responses.
This conservative screen can exclude consistent confirmations of
a terminal status. It avoids interpreting a repeated or conflicting
exit as a new price observation. Require the independent answer-level
check to find no earlier terminal or paused captures among accepted
outcomes. Keep the earlier results as a sensitivity check only.

### Frozen outcomes and forecast results

Use [market_outcomes](../../frontier/src/rentfrontier/market_outcomes.py)
with the historical market directory, later current market directory
and a new local destination. Neither market is edited. Each result
includes one row per earlier open listing with a reason and response
references. Rejected rows have null exit dates and asks. The
[second check](frozen-market-2026-12-12/crosscheck.csv) matched all
accepted labels to the versioned database with no intervening observed
exit followed by activation, pause or earlier terminal reply. The
December 5 five-borough result retains 1,467 of 10,511, including
the 1,383 present in the corresponding three-borough fit. The earlier
rule would have retained twelve more across the five boroughs.

[Scoring](frozen-market-2026-12-12/score.py) used the same archived
prediction at both asks and reproduced the original log scores
and CDFs within 1e-6. Log scores are totals and errors are medians.
The two coverage columns give counts within the central 80% interval.

| Archive | Open | Eligible | Lower | Higher | Log score change | Error before → later | Covered before → later |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Nov 23](frozen-market-2026-12-12/score-b157a29.csv) | 6,200 | 1,896 | 252 | 300 | −45.54 | .04581 → .04539 | 1,431 → 1,427 |
| [Nov 30](frozen-market-2026-12-12/score-dc38d9c.csv) | 9,630 | 761 | 32 | 94 | +29.86 | .04774 → .04686 | 622 → 628 |
| [Dec 5](frozen-market-2026-12-12/score-46c28a7.csv) | 9,981 | 1,383 | 49 | 214 | −.68 | .04650 → .04622 | 1,088 → 1,102 |

My forecast that decreases would outnumber increases failed on every
date. The largest change share did occur on the longest horizon,
552 of 1,896. [Source accounting](frozen-market-2026-12-12/account.csv)
attributes 69 of the December 5 increases to disappearing concessions
at an unchanged gross ask. For these ads the median increase was
$409.54. A further 144 increases had changed gross asks, including
23 with changed terms, and one changed the concession at fixed gross.
The November 23 and November 30 groups also included 87 and 28
disappearing offers at fixed gross. These are endpoint comparisons,
not proof that a broker changed the offer while it was available.
See the [exit audit](exit-terms-2026-12-12.md).

To reproduce use the same directory structure as above. Store the
outcome directories as `y-` followed by the first seven characters
of the historical pipeline hash. Include both November 23 builds.
Run the answer crosscheck, score script and
[accounting](frozen-market-2026-12-12/account.py) with that root.
