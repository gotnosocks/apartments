# Restrict the predecessor's price history to dates before the successor

The [opening-only study](opening-ask-2026-12-12.md) restored useful
information with systematic overestimation and poor local coverage.
This follow-up asks whether the ad had already changed its price
before the next posting. It is a mechanism check using the same
targets and the same 1,447 restored training ads. The earlier results
informed this test. Neither the date cutoff nor the selection uses
the level of any held-out price.

### Before building

A preliminary count in the isolated December 5 pipeline state found
1,400 of 1,447 rows with a retained event from posting day through
the day before the first held-out posting. The last such event differs
from the opening price on 688 (593 lower, 95 higher). None lies
outside half to twice the opening ask. The median lead of the last
event was 19 days. The pipeline can consult statuses after the event
for its stale-price check. Independently reconstruct a prefix from
each ad's own record, with no consultation of successor prices,
current page prices, later events or status in choosing a price.

Use the latest change from the original posting date through the
UTC day before the earliest test posting in the same apartment.
Retain the opening ask if that prefix has no event or conflicting
prices at its latest timestamp. Require a finite positive price
within a factor of two of the unique opening ask. Keep the 67
concession cases out as before. Check choices against the isolated
pipeline's kept price changes and investigate discrepancies before
proceeding. Require at least 500 changes of training price. Confirm
the result is invariant to replacing prices after cutoff. No other
data, labels, peers, model features or model settings change.
The timing of record collection and of other fields is retrospective.

### Preflight and forecasts

The [event extraction](predecessor-cutoff-2026-12-12/events.py) uses
the original records digest and an isolated database with matching
records. The [selector](../../frontier/src/rentfrontier/price_prefix.py)
requires both the calendar date in the source and the UTC timestamp
to precede the test day. It compares instants in UTC, keeping the
reported date for the chosen change. Replacing every excluded later
price by .001 and reversing record order produced identical answers
for all 1,447 histories.

The [counts](predecessor-cutoff-2026-12-12/events.csv) include 47
empty prefixes and three ambiguous final instants, all staying at
the first ask. Seven choices differ from the pipeline's date-only
cutoff because a local evening change crossed the UTC date.
The other three differences are the three ties. The pipeline keeps
the original list order for those. Of 1,397 selected events, 685
change the training price (591 cuts, 94 increases) and 698 change
the training date relative to opening. No range fallback was needed.

The [build](predecessor-cutoff-2026-12-12/build.py) and
[comparison checks](predecessor-cutoff-2026-12-12/evaluate.py)
leave membership, ordering, all input snapshots and all non-target
fields unchanged. Observation hash is
`457945136a2390778d536181130fe497c34bcd6545b5cec4df65c3867ba61c92`.
The 685 revised prices touch 681 of the original 1,500 affected
test cases. Report 587 with cuts and 94 with increases separately.

Fit with the same model, fixed scales, 443 columns, four chains, seed 1,
150 warmup, 2,160 draws, stride 12 and carried test mask as the
opening-ask study (`ce84bc06`). The only intervention relative to
that study is moving from first to last eligible price events on
the same training ads. Compare to the strict withholding control
(`5bf51bd4`) for usability and to the late-price fit (`70a1658e`)
for context. Stop on R-hat above 1.01 or bulk ESS at most 400.

Predict +150 nats against opening and +400 against withholding across
all 1,500. Expect median absolute log error below .040, coverage
75–80%, a smaller absolute median signed error than opening and
improvement on both halves. For further use require more than two
building SE of gain against each of opening and strict, both halves
positive against strict, at least 10% lower median absolute log error
than strict and no worse affected coverage distance to 80% than strict.
Require closed ELPD at least −2 SE versus strict, relative closed
error growth under .5% and overall closed coverage at most .2 points
farther from nominal. Report both tails, eras, active ads and blind
misses. No deployment or inference about future performance.
