# A second closed holdout for the bedroom-history test

## Before outcomes

The original test revealed a lost layout warning. Its
[corrected version](layout-history-2026-12-12.md) reuses those ads.
If that version passes the stated criteria, test it again on disjoint
closed histories. Do not fund another pair if the correction fails.
The original onefit split and all default launch settings stay untouched.

The [draw](history-replication-2026-12-12/draw.py) uses the earlier
fractional control's listing IDs and boolean membership, never a rent,
score or review label. Start with the control's original histories.
Use only closed repeats with a unique latest ad at least 365 days
before the final day. Exclude every unit with any original held-out
ad. From 226,091 eligible histories, sort by the MD5 of a fixed salt
and audit ID, resolving ties by ID. Take 216,339 latest ads. Add back
the original 9,981 open ads. The same mask is stored as a boolean
`carried_heldout` column on both datasets for the existing research
split `--split carried`. Keep this cohort outside site publishing.

The [assignment hashes](history-replication-2026-12-12/assignment.json)
cover the sorted IDs and ordered mask. The [preflight](history-replication-2026-12-12/preflight.py)
checks hashes, identity of masks, intersection exactly equal to open
membership, matching model inputs, and strictly earlier training days
for every test history in both arms. Of 216,339 closed ads, 2,849
have the primary one-bedroom change with previously missing size,
1,420 and 1,429 by building half. There are 5,502 with any earlier
bedroom disagreement. The open ads include 141 such cases and are
reported separately. No outcomes in this second closed sample were
scored to select it.

This is a replication on the same archive. Earlier training cases now
become test cases and vice versa. Both arms relearn all their fitted
parameters on the same updated training set. The original hyperparameter
calibration, buildings, some other histories from the same pages and
all open ads can recur. It cannot demonstrate forward performance.

### Fit predictions

Use the same four-chain, 150 warmup, 1,500 sampling sweeps, every 12th
draw, seed 1 and fixed-scale specification as before. The control uses
the fractional input unchanged except for the frozen test mask. The
candidate changes only history membership by the corrected rule. No
comparison of scores between different holdout draws.

* Control forecast for all 216,339 closed ads is mean ELPD between
  1.22 and 1.37, median absolute log error .035 to .042 and central
  80% coverage 79–81%. Expect primary error .070 to .085.
* Predict +500 nats on the 2,849 primary closed ads and at least
  15% lower median absolute log error, with at least five percentage
  points higher central 80% coverage. Predict +800 nats across all
  closed ads. Expect both halves and each fitted borough to have
  positive primary deltas. Expect stable open scores within two SE.
* Require convergence on each fit (maximum split R-hat ≤1.01 and
  minimum bulk ESS >400), identical held-out dates, targets and full
  index, at least two building-clustered SE of ELPD gain and at least
  10% lower median absolute log error on primary closed cases. On
  all closed ads require ELPD change ≥−2 SE, relative error growth
  <0.5% and central coverage no farther from nominal by over 0.2
  percentage points. Report both tails and open ads. Do not count
  open gains twice. Inspect misses with prices and ranks masked.

## Pre-fit amendment for price isolation

Before either second-draw fit, the [price audit](peer-integrity-2026-12-12.md)
found that seven training price decisions changed when withheld peers
were removed. Withhold all 14 potentially sensitive training labels
from both arms. The [protected files](history-replication-2026-12-12/protected.json)
contain 2,492,884 training and 226,320 original test cases each.
The two masks are byte-identical. No test gross choice or route differs
when calculated with other training ads alone. Every retained source
field is unchanged. The protected build uses no reviewer choices.
The initial masks and registered subgroups are frozen before removing
14 rows. Eleven closed test ads have a removed training neighbor and
nine lose their only earlier training history. Report those separately.
The comparison continues to use the original predictions and thresholds
above. Only the protected datasets may be used for the new comparison.

## Disposition

The corrected grouping failed convergence on the original draw.
No replication pair was run. The [outcome checker](history-replication-2026-12-12/measure.py)
passed its pre-fit checks for protected file hashes, holdout mask and
subgroup counts. The split remains available as a research control for
distinct, separately registered tests.
