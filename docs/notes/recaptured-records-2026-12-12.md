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

### Full reader replay and memory limit

The first uncached replay and an early cache run exceeded the 6 GiB
job limit. Smaller batches alone did not fix the problem. In a
controlled scan of the first 85 row groups under PyArrow 25.0.1,
the default buffered read still held 1,162 MiB in Arrow allocations
after 200 batches of 4,096 records. With pre-buffering disabled,
the same step held 50 MiB. The raw readers now disable pre-buffering.
The cache reads and writes batches, and the listing-code reader keeps
nested lists serialized until assigning their bit masks. Earlier
winning records still establish code order. An invalid later payload
still falls back to the full record walk.

Three complete December 5 runs under a 6 GiB limit, with no swap,
wrote byte-identical listing codes with SHA-256
`18e869ab8582be219800b52d0ca42773554698d1e1424b0dbc07aa0e96210621`.
Uncached, cold and warm runs took 243, 203 and 61 seconds respectively.
Maximum resident sizes of the main processes were 2.24, 3.81 and
3.65 GiB. These are local observations, with no repeated timing runs.
The [reader tests](../../frontier/tests/test_textcache.py) include
repairing a damaged entry and preserving a code found only on an
earlier record. The full replay independently checked all 3,220,834
timestamps against the maximum available capture. All 60 other columns
matched the original feature file in order, including the listing IDs.
