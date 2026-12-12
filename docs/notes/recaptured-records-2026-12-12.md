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
