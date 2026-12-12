# When the roof deck is furnished

## Protocol before checking reserved buildings

The historical data chain and API pipeline exclude a listing if any
valid capture has a furnished feature, a positive furnished rent, or a
positive description match. The last check treats “fully furnished
roof deck” the same as “fully furnished apartment”. The November 21
text screen tested a flag on *kept* records. This study starts with
all 3,223,561 exported ads, including those never seen by a fit.

On December 11 there were 110,361 furnishing flags. Of these, 21,049
depended on text alone. For 20,435 the ad had a usable identity and
no other exclusion reason at this stage. This does not guarantee
eligibility after unit-month selection or other checks. The
[capture census](furnishing-2026-12-12/excluded.py) finds some
differences between the exported distinct payload count and the
table's record count. Resolve these against the pipeline before
counting actual recovered rows.

The even-hash discovery buildings have 5,721 candidates in 233
buildings under the [frozen rule](furnishing-2026-12-12/rules.py).
Ignore “fully furnished” immediately modifying a specific outdoor
amenity only if no other furnishing signal survives in that description.
Preserve the usual trigger for every other record. Require no structured
flag, including furnished rent, on any record. Also look in the opposite
direction at retained ads which say “furnished only” or similar. They
will need their own evidence before any change.

### Masked confirmation

Use odd-hash buildings and two independent readers per ad, blind to
price, cohorts and decisions. Read every distinct capture text for
each sampled excluded listing. Draw 150 different buildings, one
candidate each with distinct copy. Then sample 50 more candidates
uniformly by ad among the rest to represent common templates. Mix in
up to 80 retained ads with possible mandatory furnishing and enough
other excluded text matches to reach 300. Do not select on rents,
ranks, confidence, model errors or simulation results.

For a change to the positive text rule require at least 98% paired
agreement with amenity-only on each of the two candidate groups and
zero readers finding explicit mandatory furnishing of the apartment.
Treat uncertainty as a failure. Check the opposite direction only as
a separate diagnostic, with 98% of double reads requiring the home to
be furnished before considering a general rule. The control group is
not a random sample of all exclusions. This is evidence about text,
not the property's furniture inventory.

If eligible, run the real parser and pipeline checks in isolation.
Report direct transitions, collisions, changed histories, geographic
concentration and model reach before deciding on a paid fit. Avoid
counting gains from changed test labels or evaluating on ads added by
the rule. Never change the running service or shared pipeline tables.

### Confirmation and capture audit

The [masked reads](furnishing-2026-12-12/reads.csv) agreed on amenity
only for 150/150 different buildings and 50/50 additional ads. Each
pair came from two of OpenAI, Google and Anthropic. Across the other
20 excluded controls, five more were classified as amenity by both
readers. The screened rule sacrifices recall. On the 80 retained ads,
both readers found mandatory furnishing in 74. For example, “the only
furnished apartment” does not rule out an unfurnished lease. Keep the
reverse change out.

The [capture audit](furnishing-2026-12-12/captures.py) reproduced all
110,361 flagged ads directly from distinct record hashes, checked for
the requested ad ID and valid parsed details. The number of distinct
records through the last active observation matched the attributes
table exactly. The number over the entire history matched the export
for each ad. They differ on 776 ads because the pipeline takes the
layout only through the last active capture but the furnishing flag
over all captures. All 8,713 candidates (439 buildings) have the
outdoor-only interpretation on every capture. On the December 5
snapshot there were 8,710 candidates.

The new [shared parser](../../src/apartments/historical_dataset.py) keeps
the old interpretation when there is any further furnishing signal.
The pipeline fingerprints that module as a projection input. A clean
rebuild is important because cached projections predate the correction.
The [export helper](furnishing-2026-12-12/freeze.py) selects manifest
entries matching the old catalog, pointing at the original files and
using separate database, cache and output paths. The pipeline rechecks
the export digests. Keep the published fit and original build intact.

### Replayed archive and safe training cohort

The [full December 11 rebuild](furnishing-2026-12-12/impact-archive.csv)
keeps identity assignments and the raw records digest unchanged.
It removes 8,878 furnished flags, including 165 ads that still fail
other criteria. The 8,713 eligible changes reproduce the source screen
exactly. Of those, 8,484 reach the rows file in 433 buildings, 35
active. At the unit-month step, 173 were superseded and 35 had layout
conflicts. At the label-month step, 17 were superseded and four had
layout conflicts. The [paired replay](furnishing-2026-12-12/diff.py)
also finds one indirect addition, 109 displaced rows and 929 changed
survivors. All survivor changes were in relist, label or split unit
IDs. Among the surviving ads, 21 old pairs no longer share a history
piece and 34 pairs begin to share one. The net gain is 8,376 rows.
Among all 8,485 additions, Williamsburg accounts for 2,013, Bushwick
1,129 and Crown Heights 623. This is a geographically concentrated
change. A blanket rebuild would change both cases and labels.

Before the December 5 replay finishes, define a narrower training
test. Use the stricter [timing](ask-chronology-2026-12-12.md)
dataset as the comparison. Only take ads directly returned by the
outdoor correction. Require a building already in the model. Refuse
additions touching an old or new unit ID involved in a change or
loss, including label or relist aliases. Keep original ads, prices,
held-out mask, inputs and history IDs intact. Restrict to closed
observations in the existing date range. Require dates strictly
before the earliest same-history test posting, also checking raw
pages and earlier unit IDs. Forbid additions that need a building
price comparison, and check for changes to existing price choices.
Treat active, temporary and draft ads as ineligible. Apply the same
B0 text, date, bedroom and unit features to the additions and verify
unchanged control ads against the original observations. Check price
chronology again on the completed dataset.

Consider a fit only with at least 200 closed test cases in 30 or more
buildings with a new same-unit predecessor. Specify final predictions
and thresholds with the new mask before starting. No accuracy claims
on the new ads themselves.
