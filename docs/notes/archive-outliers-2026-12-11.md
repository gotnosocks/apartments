# Historical outliers, December 11, 2026

## Predictions before the refit

The discovery population is the December 11 historical pipeline. Rank each
listing against other buildings in its neighborhood, year and bedroom group,
using midpoint ranks for ties. Keep thin groups (under 100 peers) separate.
Also sample extreme errors in both directions and central controls from the
December 5 model. Split by `md5_number_lower(building) % 2` before opening
descriptions, with zero for discovery and one for confirmation.

Two blind readers independently flagged 12 of 180 discovery ads, nine about
bedrooms. Three advertised a half bedroom below the structured count. All
three lacked the model's smaller-layout mark. Some other disagreements were
already captured. A paid refit is conditional on both confirmation readers
supporting at least 95 of 100 flagged source claims, counting abstentions
against precision. Shuffle 40 near-misses into that packet. This tests the
advertised description. A half bedroom is not a verified physical room count.

Change just one feature source in the December 5 MBQ production model
`drift-building-phase-unitkn-ablate-b0-onefit-be73acf1-mbq-live-1205`.
For previously unflagged ads with no extracted size in bedrooms, record
an unambiguous 1.5, 2.5, 3.5 or 4.5 bedroom claim exactly half a bedroom
below the coded count. Set the existing `bed_text_fewer` flag. The existing
model uses that flag for the listing and in the training history of its unit.
Preserve every bedroom count, rent, historical identity and split. No bedroom
or other ledger overrides. No pricing information enters the rule. Use the
listing's own latest text even for held-out rows, as the existing extractor
does. This is retrospective, with no claim about information at first listing.

The frozen treatment contains 4,766 claims including 354 held-out ads. The
primary check is the 185 directly flagged holdouts in confirmation buildings.
The other half informed candidate discovery. The broader December 5 evaluation
includes 216,339 closed and 9,981 open ads, 226,320 total. Repeat the baseline
sampling configuration, four H200 chains, seed 1, 150 warmup sweeps, 1,500
sampling sweeps keeping every twelfth, and the same ordered variants, fixed
scales and level degrees of freedom. Use one Modal fit, expected under $6
against the $40 allowance including the earlier $2.80 bathroom run.

1. Predict a pass at split R-hat at most 1.01 and minimum bulk ESS above 400.
   Do not retry on a different seed.
2. Predict positive change in paired log predictive density, lower median
   absolute log error and a reduction in negative median signed error on the
   185. Require at least two building-clustered standard errors of improvement
   on the primary log score for promotion, plus non-worsening median error.
3. Predict overall closed log score change per ad within 0.002, median error
   within 0.0005 and 80% coverage within 0.2 percentage points. Report both
   extreme tails, periods and boroughs, including the complete open set.
4. Expect at least 95 unchanged members of the default Deals top 100 under
   fixed December 5 support, peers and no user tags. Treat this as secondary.

Rebuild with the scripts in the [experiment directory](archive-outliers-2026-12-11/).
The dataset hash is `55c73ef319c422d42dc66ed6faa5f615bdfa10d0445c2a35c49d75cda8672b75`.

## How much history the screen covers

The December 11 [pipeline counts](archive-outliers-2026-12-11/coverage.csv)
account for 3,223,561 ads. Of these, 202,928 never reached the unit-month
check, 120,718 were superseded, 29,100 had conflicts within a unit or label
month, and 3,473 more had ledger entries and dropped out. We screened the
remaining **2,867,342 fit-ready ads** in 157,427 buildings from 2010 to 2026.
The [year totals](archive-outliers-2026-12-11/years.csv) show how little
support exists before 2014. The 2010–12 years together have only 21 rows.

* 2,628,051 ads had at least 100 outside-building comparisons. Of those,
  31,282 were below the first percentile and 39,251 above the 99th. Removing
  each building separately and using midpoint ranks means the fractions
  need not equal 1%. Another 239,291 ads had fewer peers. Keep them visible.
* A same-unit check across **all** strata found 45,495 ads with at least one
  layout change, including 4,207 in sparse strata. Compare consecutive,
  uniquely dated records. Count a full-bath change only at equal bedrooms
  and an area change only at a ratio of at least 1.3 between positive sizes.
  [Screen totals](archive-outliers-2026-12-11/archive.csv) overlap.
* The separate [December 5 check](archive-outliers-2026-12-11/model.csv)
  uses actual predictive percentiles in Manhattan, Brooklyn and Queens.
  The 4,830 extreme misses comprise 2,685 below and 2,145 above. Of these,
  2,841 precede 2024. Only 454 had a layout change against earlier training
  ads or an existing bedroom-text or flex signal. The split favors repeats.
  Income restrictions were present in 58 misses out of 582 restricted ads.
  Eligibility and other real market differences can explain extreme asks.
  Do not add these counts to the December 11 screen or use ranks as features.

### Blind evidence

Sample without replacement by a seeded hash within each discovery stratum.
Shuffle and mask prices, scores, and group assignments. Show the latest
active capture when available, otherwise the latest capture, and an earlier
same-unit history where available (training only for model cases). A hundred
ads had a prior. The 180 spanned 14 years and 82 neighborhoods. There were
36 asks below $2,000, 90 from $2,000 to below $4,000, and 54 higher.
Only one had stored photos, showing an open sleeping loft. None had stored
plans. The [rubric](archive-outliers-2026-12-11/rubric.md) distinguishes
source discrepancies, unusual rentals, insufficient evidence and ordinary ads.

| Discovery stratum | Pool | Read | Both original readers flagged | All three flagged |
|---|---:|---:|---:|---:|
| Low peer rank | 15,664 | 30 | 6 | 3 |
| High peer rank | 18,782 | 30 | 2 | 1 |
| Other supported | 1,279,622 | 30 | 1 | 1 |
| Sparse | 121,230 | 30 | 2 | 1 |
| Low model percentile | 1,366 | 20 | 1 | 1 |
| High model percentile | 1,052 | 20 | 0 | 0 |
| Middle model half | 58,608 | 20 | 0 | 0 |

Claude Haiku and Gemini Hydrogen agreed on the verdict for 145/180 ads.
They both flagged nine bedroom discrepancies, two missing concession terms
and one half bath. The Claude review reused a generic reason for ordinary
ads after a failed export. An independent OpenAI read agreed on seven of the
12, including all three fractional examples, and agreed with Gemini on two
more low model misses. [Individual votes](archive-outliers-2026-12-11/discovery.csv)
are evidence about the source, with no guarantee of physical layout or rent.

Weighting the first four rates by their discovery populations gives **3.84%**
flagged by the original pair. Recoding the single ordinary-stratum finding
as unresolved would give **0.87%**. That finding concerns missing free-month
metadata. Do not extrapolate a count of incorrect rents from this sample.
The model sample omits intermediate percentiles and has no full-population estimate.

### Which repair earned the refit

1. **Bedroom wording** was both common among the discrepancies and testable
   without changing the underlying record. Ads 3679131, 1744087 and 1286598
   advertised 2½, 3½ and 1½ bedrooms while coded 3, 4 and 2. The
   [whole-archive scan](archive-outliers-2026-12-11/fractional-years.csv)
   found 4,843 unmarked claims. Of them 207 were low, 16 high, 351 sparse
   and **4,269 ordinary**. Restricting repairs to outliers would miss most.
   This count and the 4,766 on the frozen model differ in date and coverage.
2. **Interior area** came close enough to test, but carries a higher risk of
   adding wrong numbers. The strict parser found 4,940 missing areas. In
   confirmation buildings, 13,159 of 13,359 known values agreed within 10%.
   On missing values with an earlier same-unit reference, agreement fell to
   608/684. Twelve differed by over 30%. Earlier measures are imperfect
   proxies. Leave missing fields intact.
3. **Concessions** have high potential impact and serious double-counting
   risk. In December 11 discovery buildings, 55,213 descriptions mentioned
   one to three months free without a structured value. Of 40 records with
   terms and equal latest ask and gross, 37 had a page price within $2 of
   grossing the ask back up. The pipeline already guards against a second
   discount in analysis.ledger_rows. Separately, on the December 5 parent
   rows, three strict gross/net examples with matching term arithmetic and
   first ask equal to gross all had a net latest ask. These are leads for
   metadata recovery. None warrants automatically changing the target.
4. **Other products** were less common. In the same December 11 discovery
   half, 530 descriptions matched furnishing phrases, 363 matched temporary
   lease phrases and 237 matched room phrases. Respectively 28, 17 and 44
   were in a peer tail. A living room can trigger a room phrase.

The confirmation readers, OpenAI and Gemini, independently supported
[97/100 flagged claims](archive-outliers-2026-12-11/confirmation.csv)
drawn from 2,468 positives in other buildings. Three were ambiguous.
The Wilson 95% interval for the two-reader rate is approximately 91.5–99.0%
assuming independent ads. Among 40 drawn from 6,547 unmarked near-matches,
both readers supported four additional claims and rejected 34, with two
unresolved. This is a hard-negative check. It cannot measure recall on all
descriptions. The broad raw-text prefilter can miss HTML entities and some
punctuation even where the parser alone would succeed.

Of 4,766 changed model rows in 2,824 buildings, 4,412 were training rows and
354 were held out, including five open ads. The stated counts were 1½ on
3,648, 2½ on 754, 3½ on 342 and 4½ on 22. The integrity pass compared every
field in all 2,719,218 rows and the pinned input map. Only the two designated
text fields changed. A clean rebuild of the extraction reproduced the
treatment checksum and both blinded packets byte for byte.

### Room-only offers

After choosing the bedroom experiment, we checked all **239** broad room
matches in confirmation buildings in the December 11 signal cache. The
[reviewers](archive-outliers-2026-12-11/rooms.csv) saw rent-masked ad text
and bedroom and bath counts with no indication of price rank or rule output.
OpenAI and Gemini agreed on 68 individual-room or shared-facility offers,
152 whole apartments and six ambiguous ads. Thirteen verdicts differed.

Of the 68, 14 were outside the December 5 model, 17 already had its shared
space flag and **37 lacked it**. All 37 descriptions matched the original
model snapshot exactly. Their December 11 ranks were low for 19, ordinary
for 12 and sparse for six. Only one was held out and none open. These
[review leads](archive-outliers-2026-12-11/room-queue.csv) deserve inspection
before another fit. Selection on the newer snapshot and the thin holdout
preclude an accuracy claim. Keep the held-out row out of training decisions.

A narrower wording rule in [rooms.py](archive-outliers-2026-12-11/rooms.py)
caught 35 of the 68, but also three whole apartments and two disputed cases.
Among its 17 hits lacking the existing flag in the baseline, only 12 were
agreed room offers. A broad ban risks suppressing legitimate deals. No new
filter or ledger edit was enabled.

## Reproduction

From the repo root use the project Python environment with
`PYTHONPATH=frontier/src:src`. For a fresh surveillance report use
`python -m rentfrontier.archive_screen NEW_OUTPUT_DIRECTORY`. The command
verifies the newest clean catalog entry's ads and rows, reconciles IDs and
writes one record per fit-ready ad, annual counts, upstream coverage and
a manifest. Price ranks belong in review only. For the historical study
use the December 11 snapshot in the [scripts](archive-outliers-2026-12-11/)
and the December 5 baseline above. Use an empty output workspace.

1. Run `audit.py`, `sample.py` and `extract.py`. The two local text caches
   use pipeline rows, including the parent rows of the December 5 model.
   `signals.py` and `area_scan.py FOLD archive` reproduce the wording and
   area screens for folds 0 and 1. Keep the masked packets apart from keys.
2. Run `half.py` and `verify.py` to generate the frozen change list and
   masked confirmation packet, then `rebuild.py NEW_DATASET` and
   `integrity.py NEW_DATASET`. The rebuild checks the change-list hash.
   The separate `half.py --archive` and `rooms.py draw` use the surveillance
   output at `output/archive-audit/current` for the December 11 snapshot.
   Run `reviews.py` and `rooms.py report` to recount the committed votes.
   With the local raw reviews present, `reviews.py --redact`, `rooms.py combine`
   and `room_queue.py` recreate those tables and review leads.
3. The registered code is commit `bc41e4b1`. The first Modal job omitted a
   required pipeline path and stopped during design construction, before
   sampling, at $0.25. The corrected command staged the verified original
   file explicitly, keeping every sampling and data choice fixed. The
   command below records the invocation. Running it incurs cost and requires
   a new run name and an approved budget.

```sh
ops/modal-fit --outside-budget --gpu H200 --large --lean \
  --dataset /data1/apartments/frontier/datasets/b0-46c28a792e87f72e-mbq-fractional-1211 \
  --input /data1/apartments/pipeline/datasets/rows-46c28a792e87f72e.parquet \
  --split onefit --baseline drift-building-phase-unitkn-ablate-b0-onefit-be73acf1-mbq-live-1205 \
  "$(git rev-parse bc41e4b1)" mbq-frac-1211b drift-building-phase-unitkn-ablate b0 4 150 1500 12 \
  --seed 1 --level-dof 4 \
  --variant layrng,size,sv_gp_mo,marks,seg_add,floor_poly,ad_core,scalar_sigma,biweekly_walk,attr_changes,bld_monthly,textflags_v2,mbq_zones,slow_trim,seg_slow \
  --scales-fixed mbq-c2mo-all --budget-seconds 2600 --no-summary --no-loo --no-heldout
```

4. Score both runs using `rentfrontier.drift_score`. Run
   `compare.py output/archive-audit/paired.csv`. It verifies the split,
   sampler, model settings, targets, listing IDs, days and buildings, and
   computes paired standard errors clustered by building. Positive log
   score change is better. Signed error is log ask minus predicted log
   median. Generate exact Deals quantiles using `rentfrontier.drift_deals deals`
   and the December 5 ads, texts and registry into `output/archive-audit/after`.
   Run `ranking.py` with the site package on the path. It verifies fixed
   asks and layouts and uses the earlier blind reviews for identical ads.

## Results and decision

The fractional-bedroom feature **passed the registered promotion test**.
Use it in the next candidate build. Its value is concentrated in listings
that describe a smaller layout, especially older Brooklyn inventory. The
study does not show a broad improvement in current deal rankings. No live
dataset, listing count, ledger, or served fit was replaced.

The fit `drift-building-phase-unitkn-ablate-b0-onefit-bc41e4b1-mbq-frac-1211b`
passed with maximum split R-hat 1.00900 and minimum bulk ESS 871.98.
The successful fit cost $2.85. With the $0.25 staging failure the archive
work cost $3.10 on Modal, bringing both sprints to $5.90 of the approved $40.

[All paired results](archive-outliers-2026-12-11/paired.csv) include period,
borough and bedroom slices. Error below means median absolute log error.
The ± column gives one building-clustered standard error of the total change
in log predictive density, in nats. Groups overlap.

| Group | Ads | Δ log score ± SE | Error before → after | 80% coverage before → after | Low / high before → after |
|---|---:|---:|---:|---:|---:|
| Confirmation claims | 185 | +21.38 ± 5.57 | .05105 → .03819 | 75.68% → 81.08% | 2 / 0 → 1 / 0 |
| Discovery claims | 169 | +16.27 ± 4.93 | .04926 → .04237 | 76.92% → 78.11% | 4 / 0 → 3 / 1 |
| All flagged | 354 | +37.65 ± 7.43 | .04989 → .04048 | 76.27% → 79.66% | 6 / 0 → 4 / 1 |
| Other ads | 225,966 | −4.12 ± 9.37 | .03884 → .03884 | 79.85% → 79.84% | 2,679 / 2,145 → 2,686 / 2,152 |
| Closed | 216,339 | +31.89 ± 11.95 | .03853 → .03852 | 79.93% → 79.93% | 2,619 / 1,921 → 2,626 / 1,929 |
| Open | 9,981 | +1.63 ± 2.45 | .04670 → .04674 | 77.94% → 77.93% | 66 / 224 → 64 / 224 |
| All holdouts | 226,320 | +33.52 ± 12.21 | .03885 → .03885 | 79.84% → 79.84% | 2,685 / 2,145 → 2,690 / 2,153 |

On the primary 185 ads in 166 buildings the log score improved on 124.
A post-fit check found gains in 113 of 166 buildings. Dropping the five
largest building gains still left +15.15 nats. Across all holdouts, 34
entered the lower tail while 29 left, and 24 entered the upper tail while
16 left. The primary gain was 3.84 standard errors, absolute error fell
25.2%, and signed
median error moved from −.03466 to −.01368, reducing overprediction.
Closed log score rose .000147 per ad. All three overall guardrails held.
The aggregate median changed by less than .000004. Extreme misses increased
by 13. Uncertainty covers sampling across buildings, excluding variation
from a different sampler run and reviewer error.

Brooklyn accounted for 313 of the 354 flagged holdouts and gained
35.66 ± 6.84 nats on them. The 19 Manhattan and 22 Queens cases cannot
support separate deployment claims. Flagged ads through 2019 gained
23.38 ± 5.80, 2020–22 gained 8.59 ± 3.06 and those from 2023 gained
5.68 ± 3.50. Only five of the flagged holdouts were open.

The [default Deals replay](archive-outliers-2026-12-11/ranking.csv) verified
all 9,981 IDs, asks and bedroom and bath counts. It retained **100/100**
members, passing the stability prediction. Forty-eight moved within the list
by at most ten positions. Both versions had 82 ordinary, 14 misleading and
four unclear ads under the same blind labels. No ordinary ads were displaced
and no misleading ones were removed.

### Using the feature

Run `python -m rentfrontier.b0fractional SRC OUT` on a dataset with
`b0bedtext` already applied. The optional builder verifies the rows and
records against the manifest and creates a new directory. It reads the
latest dated description for each ID, with the larger response ID breaking
ties. Neither study labels nor prices enter the rule. It leaves existing
counts and flags untouched when they already describe the layout. On a fresh
copy of the original model input, the builder reproduced the registered
rows and input map byte for byte. Its metadata records the parser, builder
and source hashes. The comparison table also reproduced identically with
one and multiple BLAS threads.

The [interactive summary](archive-outliers-2026-12-11/report.html) switches
between the reserved buildings, discovery buildings, open and closed ads,
periods and boroughs. The 291 targeted tests cover archive ranks, history
ties, snapshot integrity, the new builder, existing text and bath checks,
weekly and daily Deals, site filtering and refresh.

### Blind read after convergence

Use the [miss sampler](bath-history-2026-12-11/misses.py) with seed 20261211
on the new run. Reserve half the held-out buildings for a separate check.
From the read half, omit open listings, marked lease concessions, shared,
short-term and income-restricted offers and existing room-count conflicts.
Draw 20 low misses, 20 central controls and 20 high misses in distinct
buildings. One Claude Haiku reader read the [60 masked ads](archive-outliers-2026-12-11/misses.csv)
and all 12 stored images for two listings. We dropped an unverified staging
inference for 4401215. Recount with `miss_read.py`.

* Loft layouts appeared in 5/20 low, 0/20 middle and 4/20 high. The separate
  Wilson 95% intervals are 11–47%, 0–16% and 8–42%.
* Renovation claims appeared in 11, 5 and 10 respectively, with intervals
  of 34–74%, 11–47% and 30–70%. Large rooms split 10, 5 and 7. In-unit
  laundry split 5, 5 and 5. Several traits recur in both tails.

The [unread-building check](archive-outliers-2026-12-11/followup.py)
used 95,928 other eligible ads in 26,861 buildings. It coded the latest
text independently of price. For each phrase test, predict log residuals
with two group means in five folds by building and compare with a training
mean. Repeat for absolute residuals. These are exploratory comparisons
against 199 ad-level shuffles, with no adjustment for trying several terms.
The shuffles do not preserve within-building correlation. This is a check
on a follow-up hypothesis, separate from the main model experiment.

| Phrase | Ads | Signed residual R² | Shuffle 95th | Absolute residual R² | Shuffle 95th |
|---|---:|---:|---:|---:|---:|
| Loft without the existing loft code | 3,517 | .000271 | .000021 | .002159 | .000012 |
| Renovated, renovation or remodeled | 30,737 | .000715 | .000020 | −.000022 | .000019 |

Only 48 of 1,165 low misses and 37 of 848 high misses carried the new loft
signal, versus 1,736 of 49,816 controls. The small read exaggerated its
concentration. The larger screen suggests checking uncertainty in unusual
lofts before adding a price adjustment. No further paid fits or production
changes followed. An additional 92 tests passed in the frontier environment
for text flags, bedroom design, scoring, rescoring and market inputs.
