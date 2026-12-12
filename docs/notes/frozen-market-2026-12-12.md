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
