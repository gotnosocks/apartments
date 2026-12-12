# Washer and dryer evidence in historical ads

The opening-ask miss review suggested checking private laundry.
The estimation already distinguishes in-unit, in-building and unstated.
The working question is narrower than an extra mention flag or carrying
amenities across years. Do unambiguous same-ad placements identify
missing in-unit observations? The existing extractor recognizes some
word orders and misses others. No absence is evidence of no laundry.

Use the December 11 archive and repeat on December 5 for exposure.
Use one building half for phrasing only. A broad screen can accidentally
link “private balcony” or “private gym” with a later laundry mention.
Require a direct placement with at most two equipment modifiers.
Veto conflicts across captures, negation, options, hookups, shared
facilities and selected-home caveats. Inspect current coded provenance
before considering an overwrite. Keep the two incumbent states separate.

In the other building half, take 120 unique buildings per incumbent
state and 60 controls with excluded or less specific claims. Mask rent,
building keys, structured fields and arm. Ask two independent readers
per ad for the location. Require at least 118 of 120 dual private
verdicts per proposed change, with no definite shared-only or excluded
case. Count ambiguity against the rule. This tests what the offer
states, not the presence or condition of real machines. Investigate
the model inputs separately. Require evidence of improved held-out
density and absolute error on the exposed group before a paid fit.
No change to the served model.

### Frozen posterior screen specified before scoring

After verifying against the unit-feature snapshot use only one distinct
record per ad, so there is no ambiguity about the active-record cutoff.
The December 5 timing control includes 17,491 candidate changes, 1,578
closed held-out ads and 16 active ones. Screen only the two direct
laundry columns in the conditional mean of the held-out ads. Freeze
training unit means, histories, unit effects and variance, including
the attribute-change markers. This isolates the marginal value of
replacing the current listing's code. It does not replay changes in
training or claim to be the effect of a refit. One same-unit history
can change several features.

The stored direct coefficient means imply log increases of .0074
from unstated and .0067 from building. Expect +4 to +15 nats on the
1,578 and lower median error. Require over two building SE gain,
positive in both halves and lower median error in a group passing the
reader gate before pursuing training and scale effects. Separate the
two incumbent codes, always show control scores, and preserve the
outcome and split. No fees or rents enter candidate selection.

### Masked findings

Two readers agreed on private laundry for 117/120 unstated and
116/120 in-building cases. Both groups failed the evidentiary
threshold. [Reconciled votes](laundry-evidence-2026-12-12/reads.csv)
use a replacement independent read for the last 200 because the
initial second read used a single generic reason for 178 private
calls. Each replacement rationale was verified as a literal, case
sensitive 5–18 word extract from its own ad.

Two hard failures in the unset group were plumbing only (w047)
and an option to add equipment for a monthly charge (w107). Two
in the building group joined one amenity to another across a lost
boundary, as in “AC in unit Laundry in building” (w058) and water
heater controls followed by W/D in the building (w130). Other
uncertainties included “avail”, “most residences” and a contradictory
location. Of the controls, both readers chose private on 14/30
vetoed and 14/30 loosely matched ads. Vetoes cost recall.

Leave the shared parser and training snapshots unchanged. No paid
trial. The conditional mean calculation remains a diagnostic on
the whole prespecified set, with the exceptions left in.

### Frozen score

The [fixed draw comparison](laundry-evidence-2026-12-12/fixed.csv)
reproduced baseline density and CDF at 1e−10 tolerance. The joint
gain of 5.93 ± 5.87 nats on 1,578 closed listings failed the threshold.
Median absolute log error fell 2.31%, with 80% coverage moving
79.34% to 79.28%. There was little evidence for replacing a building
code (−1.64 ± 5.10 on 1,112). Filling only the 466 unstated claims
gained 7.57 ± 2.55, positive on both halves, with median absolute log
error down .58%. Low and high extremes went from 7 and 10 to 9 and 10.
Keep this as a lead. The original rule still fails its evidence gate.
Investigate a stricter [unstated-only rule](laundry-fill-2026-12-12.md)
with fresh reviews and the full location contribution, including the
current ad in the historical mean.
