# Bathroom histories and daily apartment matching, December 11

**Decision.** Keep the existing rent model. The controlled refit passed convergence
but lost predictive accuracy on the bathroom-flip group and removed no misleading
listings from the weekly top 100. The 104 proposed corrections are staged for
review outside the active ledger. The separate daily replay removed 99 scores
influenced by the listing’s own training ask. See the [refit results](#refit-results-and-decision)
and [daily replay](#december-11-daily-replay).

## Before the fit

The experiment changes one input, full bath counts on reviewed training ads. The
control is the December 5 Manhattan, Brooklyn and Queens run
`drift-building-phase-unitkn-ablate-b0-onefit-be73acf1-mbq-live-1205`.
Keep its 2,719,218 rows in order, its asks, its open flags, every unit assignment,
every other feature source and its 226,320 held-out IDs. Rebuild the fit rows and
the pipeline features from the same frozen snapshot. Only the ledger batch under
review may change their full-bath field. No change to half baths, unit identities,
model terms or sampling schedule. No corrections from evaluating the Deals lists.

Use the existing `onefit` split, the original variant list in the same order, four
chains, 150 warmup and 1,500 sampling sweeps, keep every 12th, seed 1, level dof 4,
and `mbq-c2mo-all` held scales. Use a single lean H200 via `ops/modal-fit`.
The sprint budget is $40. The control cost $2.86. Expected cost is under $6 for this fit.

### Predictions and decision criteria

1. The fit passes with maximum split R-hat at most 1.01 and minimum bulk ESS above
   400 for every monitored scalar and coefficient. No retry on another seed.
2. On the same 216,339 closed holdouts, absolute change in ELPD per row stays
   below 0.002, the median absolute log error moves less than 0.0005, and coverage
   of the 80% interval changes less than 0.2 percentage points.
3. For a closed or open holdout with at least one corrected earlier training ad in
   its fitted apartment, I expect a positive paired change in ELPD and a lower
   median error. Report both even if very few rows intersect. Also report the
   original 3,537 closed same-bedroom, one versus two full bath flips, keeping
   the baseline definition fixed. This slice prompted the work and is exploratory.
4. At least 95 of the default top 100 remain in the same set. I expect at most one
   fewer visibly misleading result. The comparison uses the site's default cautious
   savings order with fixed December 5 support and peer evidence, excluding private
   tags. Review the union with asks, order and membership hidden. Count the same ad
   once and reuse its classification on both sides. Do not infer precision of a
   data correction from an ad's rent or its movement in the ranking.

A better sample score alone cannot justify a release. Report the paired uncertainty
by building, disclose unresolved cases and keep the experiment separate from the
live fit and the daily refresh. Assess the daily matching change in its own replay
on December 11 with the original weekly fit, never as part of the model treatment.

### Frozen treatment

Of the original 167 prioritized pairs, 110 later ads have a correction (101 to two
full baths, nine to one). Both independent readers supported each of the 110.
The [review table](bath-history-2026-12-11/review.csv) records every decision.
Require two earlier training records with the same bedrooms and the proposed
full bath count, no half baths on all three, and agreement in both ads' text.
Hold out ambiguous language, inconsistent earlier layouts and differing page
labels unless an [inspected plan](bath-history-2026-12-11/plan-review.csv) resolves
them. A plan from another unit or a conflicting address vetoes the correction.
The plans were fetched for review on December 11 from keys on the frozen ads.
This is retrospective data repair. No held-out outcomes informed selection.

Rebuild with `.venv/bin/python docs/notes/bath-history-2026-12-11/rebuild.py OUT`.
The dataset is `b0-46c28a792e87f72e-mbq-bath-history-1211-v2` under the local
frontier datasets directory. It contains the updated model rows and the pipeline
projection pinned by inputs.json. The production catalog is untouched.

## Evidence and checks

A file comparison across all 2,719,218 model rows and 2,864,854 pipeline rows
found the expected 110 full-bath changes in each file. Everything else, including
row order and targets, matched. All 110 ledger conditions still match the December
11 clean rows file (`909cb2223723d2e6`). A future pipeline rebuild can recompute
unit assignments. The isolated experiment keeps those fixed.

Claude and Gemini independently read the same 167 rent-masked pairs. They agreed
on 161 verdicts, including 157 proposed changes. Repeated ad copy can mislead
both readers. Of 30 inspected plans, 25 supported the proposed count, including
one with a different address that we rejected. Three showed another apartment,
one was unreadable for this purpose, and one showed only one bath despite two
descriptions saying two (3357878). Of the 110 accepted edits, 24 have a supporting
plan and 86 rely on ads and consistent histories. A matching plan resolved one
case where the text detector abstained (3382243).

A [separate stratified read](bath-history-2026-12-11/secondary.csv) covered 15
pairs apiece outside the shortlist of 167 from prior-supported, later-supported,
half-bath and ambiguous ads. The reader judged 31 coding errors, 12 unclear,
11 alternate ways to count baths, five identity conflicts and one apparent real
change. Only 15 supported correcting the later full count. Sampling was deliberately
uneven relative to the inventory. These numbers do not estimate market prevalence.

### Why the detector queues cases for review

The final [screen](../data/standing-screens.md) identified 14,335 training flips
after removing all 226,320 holdouts. Text supported the prior count in 545,
the later count in 504 and neither conclusively in 13,286. Of 171 priority hits,
150 were in the original review. The two readers endorsed 148 of those 150.
The 21 additional hits were mixed with 21 random cases whose text supported
the later count (seed 12112026). A separate reader saw no group labels or asks.
The [blind validation](bath-history-2026-12-11/validation.csv) supported 19 of
21 proposed fixes and 19 of 21 keeps. The other four were unresolved. Among
the priority hits, 4283446 names a different apartment and 3662173 may have a
half bath downstairs. At 90.5% support counting abstentions against the rule,
the new cases fail the 95% threshold. Support is an evidence check, and physical
accuracy remains unverified. No new edits came from either supplemental read.

On the December 11 whole build, 2,867,342 rows yielded 18,666 flips and 216
priority cases in 48 seconds at 1.44 GiB peak RSS. This queue includes evaluation
ads and must stay out of selection for the paired experiment. The build wrapper
writes a fresh queue after each successful build and never changes a row.

## December 11 daily replay

This replay used the unchanged December 5 weekly model and Today's apartment
quantiles with the December 11 ads (`890e28b70fe742ba`), rows
(`909cb2223723d2e6`) and registry (`20261211-d43f2a3-extend`). The comparison
used the site's default order, support, peers and the same local tag settings.
All output went to a separate staging directory.

| Check | Current daily table | With matching changes |
|---|---:|---:|
| Scored listings | 8,694 | 8,752 |
| Scored listings whose own asks were in training | 99 | 0 |
| Continuing listings scored with changed fields | 7 | 0 |
| Listings eligible in the default view | 5,872 | 5,764 |
| Ordinary / unclear / misleading in the first 100 | 90 / 6 / 4 | 91 / 5 / 4 |

Among new listings, matching recovered 164 through their split or alias and
15 through renamed keys. Of 121 removed scores, 99 reused training ads,
12 had incompatible or unknown layouts, three lacked unambiguous links, and
seven continuing ads lost a bath field. Three retained new ads changed which
apartment supplied their prediction. All 7,550 remaining continuing listings
kept their scores and cautions. Of 1,023 new ads scored in both tables, 128
gained their first caution.

The [blind daily review](bath-history-2026-12-11/daily-review.csv) covered all
116 ads in the union. The default top 100 retained 84. Eight entrants gained
scores through the new match. Newly applied building or layout cautions displaced
16 listings, 14 classified ordinary and two unclear. All four misleading ads
survived. Three concern bedrooms (an unbuilt divider, a conversion and an office)
and one has inconsistent bath text. The replay supports the leakage fix. It
provides no evidence of fewer misleading deals and shows a cost to broad cautions.
The final replay took 103 seconds and peaked at 2.91 GiB.

## Reproducing the comparison

The treatment run is
`drift-building-phase-unitkn-ablate-b0-onefit-11bcb306-mbq-bath-1211`.
After scoring both runs with `rentfrontier.drift_score`, run
`.venv/bin/python docs/notes/bath-history-2026-12-11/compare.py`.
[The comparison](bath-history-2026-12-11/compare.py) verifies model settings,
listing order, buildings, days, targets and held-out membership. It uses the
predictive CDF at the actual ask for 80% coverage (0.1 through 0.9) to avoid
sampling error at the interval endpoints. Median errors use the scorer's
seeded draws. Per-building sums of the paired log score differences, centered
by the overall mean per row, give the cluster standard error of the total.
A replay of the first 250 control rows with the current scorer matched stored
quantiles and medians exactly and CDF and log scores to within 2e-15.

The frozen masks contain 23 later holdouts from 23 apartments in different
buildings with at least one edited predecessor. All are closed. None is an open
ad. The prior ad used to identify the 3,537 flips is the last training listing
by strictly earlier price time, with descending listing ID as a tie breaker.

For a passing fit, [the miss sample](bath-history-2026-12-11/misses.py) uses
seed 20261211, reserves half the buildings, and draws 20 closed listings per
tail (CDF below 0.01 and above 0.99) and 20 controls (0.25 to 0.75) from the
read half, one ad per building. Exclude known concessions, short terms,
income-restricted or shared ads and text-flagged bedroom conflicts. Shuffle
before review. Keep the reader blind to the group, ask and prediction.

## Final ledger decision before seeing the refit

The frozen experiment has 110 edits. **The proposed ledger retains
104** (96 to two full baths, eight to one). The `decision` column of the
[review table](bath-history-2026-12-11/review.csv) records the frozen experiment.
Its `ledger` column gives the final disposition, including the six vetoes below.

A reviewer who did not know the proposed counts examined [16 plans from older
training ads](bath-history-2026-12-11/prior-plans.csv) for 11 of the 86 cases
without a plan on the edited listing. Ten drawings showed two full baths, four
depicted another apartment and two were unclear. Some repeat the same drawing.
Two cases lost the support of an immediate predecessor. The prior ad for
2914527 showed 5B instead of 4B. Both preceding ads for 4866504 appear to show
the same 3C plan on a 2B page. In contrast, 4070313 has an identifiable 5A
plan from the second predecessor despite older unrelated drawings.

A further scan of *later training ads only* for these apartments found conflicting
text for 2255299, 2312267 and 3951110, and eight later one-bath records for
1669783. Changes over time are possible. Withhold all six conservatively. No
holdout scores or asks entered these decisions. Neither batch is read by the
pipeline ledger. The [deferred entries](bath-history-2026-12-11/deferred.ndjson)
only reconstruct the frozen experiment, whose original batch hash is checked.
Pass `--candidate` to the rebuild script for the smaller batch. Report the refit's
scores as evidence about the original 110 edits only.

## Refit results and decision

**Keep the current fit.** The [104 proposed ledger entries](bath-history-2026-12-11/candidate.ndjson)
remain outside `pipeline/ledger`. Both the proposed batch and the full 110 pass
the ledger reader alongside the existing entries. Rebuilding the experimental
files reproduced both original SHA-256 digests. The proposed batch also builds
successfully. It has no separate refit.

1. **Convergence passed.** Maximum split R-hat was 1.00858 and minimum bulk ESS
   was 895.53. The Modal ledger settled at $2.80 of the $40 sprint allowance.
2. **Overall stability passed.** On closed ads the paired ELPD change per row
   was +0.00001087, median absolute log error moved by −0.00001057 and coverage
   by −0.0088 percentage points. All three changes were within the planned bounds.
3. **Targeted improvement failed.** Ten of the 23 directly affected predictions
   had a better log score. Median error increased. None of the open holdouts
   had a corrected earlier ad in the same fitted apartment. The exploratory
   flip group lost log score and its intervals still covered only about 70%.

| Held-out slice | Ads | Paired ELPD change ± building SE | Median absolute log error, before → after | 80% coverage, before → after |
|---|---:|---:|---:|---:|
| Closed | 216,339 | +2.35 ± 8.45 | 0.038535 → 0.038524 | 79.932% → 79.924% |
| Open | 9,981 | +1.39 ± 3.10 | 0.046698 → 0.046669 | 77.938% → 77.898% |
| Closed flips | 3,537 | −4.76 ± 1.69 | 0.065226 → 0.065532 | 70.059% → 70.144% |
| Edited predecessor | 23 | −1.28 ± 1.60 | 0.042438 → 0.060038 | 73.913% → 73.913% |

See [full results](bath-history-2026-12-11/results.json). Higher ELPD is better.
Slices overlap. As a post hoc check, 3,480 flip ads in buildings with no edits
account for −4.44 of the −4.76. Small shared changes in the fitted model can
move many rows together. The building standard errors do not measure sampler
variation across refits. This comparison cannot attribute the loss to any
individual correction. The existing model recomputed bath-history flags and
size estimates as intended. Its line-based size fill uses full-bath count and
nine more training rows received an imputed size.

### Weekly ranking and prediction 4

The [weekly review](bath-history-2026-12-11/weekly-review.csv) retained 99 of
100 listings, meeting the stability prediction. The default list moved from
82 ordinary, 14 misleading and four unclear to 83 ordinary, 14 misleading and
three unclear. The predicted range of zero to one fewer misleading ads held,
but the goal of reducing misleading results failed. All 9,981 open IDs, asks
and room counts matched across versions. The default view had 6,531 eligible
ads on each side.

For each run, stage the output of `rentfrontier.drift_deals deals` using
the same December 5 ads table, registry and open-ad texts, with exact quantiles.
Use `apartments.site.deals.load_rows` with the December 5 diagnostics and peers,
then `deals.choose` with its defaults and no personal tags. The reader saw masked
ads in shuffled groups, including distractors. Use one verdict per ID in the
101-ad union. An ordinary rating means no clear mismatch in the evidence.
A misleading rating requires a clear contradiction or an offer that does not
match the coded product. Unresolved cases are unclear. None of these labels
establishes fair market value.

### Blind miss read and next test

One reader examined [60 masked listings](bath-history-2026-12-11/misses.csv)
in groups of 20, including all seven locally stored images for two ads.
The count of explicit net offers was two in the low tail, zero in the middle
and one in the high tail, despite the recorded concession screen. The three
possible room-count conflicts split one, two and zero. Large-room claims
split ten, ten and nine. Private outdoor space appeared in one low, one
middle and six high ads. These small groups and the many traits inspected
make this a source of hypotheses only. No new model term is justified here.

The stronger lead for Deals is bedroom wording. Nine of 14 weekly misleading
ads and three of four daily ones involve bedrooms. Check future ads for an
unbuilt divider, an office counted as a bedroom, or advertised flexibility
being recorded as existing rooms. Test any proposed caution against an
independent, rent-masked sample of ordinary ads and a fresh default top 100.
Track ordinary ads displaced as well as misleading ones removed.

## Verification

The detector, weekly and daily Deals, caution, site and refresh tests passed
(205 tests). The pipeline ledger and build wrapper passed another 88 tests.
Both reconstruction modes ran locally and the paired score report reproduced
exactly. No source catalog, served fit, site files or running service changed.
