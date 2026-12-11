# Bathroom histories and daily apartment matching, December 11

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
