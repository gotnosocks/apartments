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
