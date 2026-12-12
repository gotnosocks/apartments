# Which capture supplies listing features?

The records export keeps one row per distinct payload. An ad can go
from payload A to B and back to A. Choosing the largest first-seen
timestamp will select B. The current text readers and the pipeline
use the last capture. Listing codes and the direct dishwasher and
gym readers use the first capture. A scan of all records found 8
disagreements on December 5 and 101 on December 11, without any
same-listing ties at the effective capture time.

Check how often the difference changes an actual code, count or source
type, including ineligible listings in the denominator. Compare both
choices with the delivered December 5 feature file. Check eligible
rows and open ads separately. Use no rents or model errors. Require
consistent latest-capture semantics in the cached, uncached and
direct readers, including old exports without a last capture,
missing dates, reordered row groups, ties and invalid JSON. Preserve
existing snapshots. Treat an unchanged feature vector separately
from a changed timestamp. A payload change alone is no evidence for
a rent correction.

### Results and change

The [two exports](recaptured-records-2026-12-12/audit.csv) had
3,220,834 and 3,223,561 listing IDs before eligibility checks.
The shipped December 5 codes used the maximum first capture on every
listing. Switching clocks updates 719 timestamps there and 1,311 on
December 11. None of the eight December 5 selections that switched
payload was eligible. On December 11, 74 of the 101 were eligible,
including 44 open. Neither snapshot changed a single code, count or
source type on these rows. No model gain is claimed.

The cached and direct listing-code, gym and dishwasher readers now
use the latest available fetch. Tests cover a real feature change in a
synthetic A to B to A sequence, reversed row groups, missing dates,
old single-date exports and a newer invalid payload. At equal times
they retain the first valid record in file order, matching the text
readers. A future tie could require another key. Neither export had
one. Uncached reads share the timestamp selection and skip the cache
index pass when caching is disabled.
