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

### Fit-date recovery

The isolated [December 5 replay](furnishing-2026-12-12/impact-fit.csv)
used the exact original source files and reproduced the records hash
`70586b3678ef518d` (prefix). Of 8,710 eligible changes, 8,481 reach
the new rows file. Displacements and other row changes match the
December 11 totals. The new pipeline dataset includes 2,873,227 rows.
Neither pipeline replay touched the shared database or snapshots.

The [model projection](furnishing-2026-12-12/project.py) limits the
source files to 8,426 direct additions in existing model buildings
and up to five unchanged closed ads per building. Keep all their
captures, the full pipeline state and the normal B0 pricing, market,
bedroom, text and fractional-bedroom steps. All 1,994 incumbent
controls reproduce every model field. Of the direct additions, 36
are unavailable for closed training, 839 share a page or identity
with a changed or displaced row, and 246 fail the same-history date
test. Every remaining addition passes the price-range checks. The
[peer replay](furnishing-2026-12-12/peers_recovery.py) changes no
price or route for 5,029 existing training and 352 test price checks.

The [training cohort](furnishing-2026-12-12/cohort.csv) comprises
7,305 additions across 399 buildings. [Append](furnishing-2026-12-12/restore.py)
them in listing order to the existing observations, pipeline rows
and unit features, in a separate dataset. The original listing
codes and amenities cover all additions. Each incumbent stays in
its original position, unchanged. Laundry and dishwasher, the two
fields read from unit features by this design, also agree on
recomputation for 67,805 incumbent rows. The model computes size
fills and building attributes anew from the training split in both
arms. The archive is still retrospective. Any change in later
inferences from these earlier ads is part of the test.

The [preflight](furnishing-2026-12-12/measure.py) verifies the input
paths, digests, original observations, chronology and carried mask.
The new observations hash is
`789427d4bf1d093797a1924f50a3ce6019b45d0d4ac15e4a4cf627a368eddbd6`.
There are 311 closed test cases gaining a same-unit predecessor,
across 99 buildings. These [cases](furnishing-2026-12-12/exposed.csv)
split 152 and 159 between the building halves. All had some history
already. Exactly 122 had only one prior and 85 gain multiple priors.
There are 4,959 more closed test ads in exposed buildings. Of 254
open ads in exposed buildings, 15 gain a predecessor and five of
those now have a first prior.

### Predictions before the controlled fit

Fit the restored data against the stricter timing control at
`5bf51bd4`, with all 226,320 held-out cases frozen. Use the same
443 mean columns, fixed scales, four chains, seed 1, 150 warmup and
2,160 draws with stride 12. Use neither the heat term nor the
opening-ask treatment. Require maximum split R-hat at most 1.01
and minimum bulk ESS over 400. No scoring on gate failure.

Predict +20 nats in total log density on the 311 primary ads,
5% lower median absolute log error, a larger gain per case on the
122 with one prior, positive changes on both halves and +30 nats
on all 5,270 exposed closed ads. Report extreme tails, the other
buildings and both open groups. For further use require a primary
gain over two building-clustered SE, both halves positive, lower
primary median error and primary 80% coverage no more than two
percentage points farther from nominal. Require exposed closed and
overall closed ELPD changes of at least −2 SE, overall relative
median error growth under .5% and overall coverage no more than .2
percentage points farther from nominal. Review blind misses. Judge
the training use of these additions separately from the evidence
that an ad's furniture mention describes an amenity.

### Incremental safety

For the pipeline trial, run `ops/pipeline/build.py` with
`PIPELINE_OUTDOOR_FURNITURE=1` and separate `--state` and `--out` paths.
The scheduled pipeline retains its original rule. Switching the trial on
in scratch state invalidates the prior attribute readings.

A [pipeline regression](../../pipeline/tests/test_build.py) now takes
three active offers through a full build, another capture and a top-up.
Removing the text on the second capture keeps the roof-only offer
eligible for the furnishing check and preserves a genuine furnished
apartment flag from the first capture. A new structured furniture
flag on the third home overrides roof-only prose. The final ads and
rows hashes matched a rebuild from scratch. The shared parser is in
the projection fingerprint, so a code change invalidates cached
attribute readings.

### Controlled fit

Run `160356f9` cost $3.32. Maximum split R-hat was 1.004985 and
minimum bulk ESS 1,220. The [paired check](furnishing-2026-12-12/paired.csv)
matched all 226,320 outcomes. Among the 311 closed ads gaining
earlier listings, 190 improved. The total gain was 13.47 ± 7.75
nats. Both halves gained (7.81 and 5.66), as did the group with
a single earlier observation (8.77 in 122, more per ad than 4.71
in the other 189). Median absolute log error fell 9.40%, from
.03754 to .03401, driven by 2023 onward. Coverage moved from 79.10%
to 78.14% and low/high 1% tails went from 6/2 to 5/3.

All 5,270 closed ads at exposed sites gained 19.25 ± 13.76 nats,
but elsewhere 211,069 ads lost 45.68 ± 18.73. Across all closed ads
the change was −26.42 ± 23.24, with median error down .03% and
coverage moving from 80.18% to 80.19%. The 9,981 active ads changed
by −1.08 ± 9.17. Fifteen active ads with added history gained
.93 ± 1.41 while all 254 active ads at exposed sites lost 6.39 ±
7.64 and their median error rose 9.58%.

The expected direction on the primary group held, but the primary
gain missed two building SE and fell short of the forecast. This
fit does not qualify for use. The evidence for distinguishing furniture
in common or outdoor spaces from a furnished home still holds. Keep
the parser correction and evaluate future builds on their own merits.

### Blind read after the fit

A reader reviewed three shuffled groups of 20 including 14 images
across three ads. One set showed only exteriors. [Trait counts](furnishing-2026-12-12/trial-traits.csv)
put in-unit laundry at 4 low, 4 control and 10 high. Two records had
conflicting laundry claims. The broader [text check](furnishing-2026-12-12/trial-followup.csv)
in other buildings found laundry wording in 163/923 high misses
and 8,990/49,960 controls, almost identical shares. Descriptions of
at most 20 characters were more common among high misses (106/923)
than controls (1,667/49,960) or low misses (43/1,142). Short copy can
flag missing details. Substitution from earlier copy remains unsafe
given the [version audit](description-availability-2026-12-12.md).
These are exploratory comparisons, with no new fit or row edits.
