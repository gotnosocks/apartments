# How much recovered history can precede a test ask?

### Plan before counting

Use the December 11 [protected archive](protected-archive-2026-12-12.md).
Ask what the comparison could measure if a future fit changes only
the training membership. Count across Manhattan, Brooklyn and Queens.
Leave prices, feature values, grouping and the published model alone.
The archive includes market snapshots and retrospective revisions.
This check cannot establish when a broker first disclosed a claim.

Draw the ordinary one-fit evaluation once, on the original market
after applying the 325 reviewed exclusions and before admitting any
recovered ads. Freeze the IDs for all comparisons. Retain all test
rows and report any test prices needing independent peer review.
An additional open ad is outside this test, never a training case.
Track differences between the unfiltered archive, the market sample,
training eligibility and exposure of individual test histories.

For both incumbent and recovered training rows, require the original
posting and dated price to fall strictly before the earliest held-out
posting day in the same building and fitted history. Use the original
posting in the pipeline export even for open ads, whose model date
moves to the scoring day. Also enforce that cutoff on the page,
canonical unit and label unit. Report separately how many the extra
checks remove. Do not use the price-derived relist key as a clock.
For the price chooser set aside any training row that can reach the
large-ratio or digit branch of the gross-price rule. This can set
aside valid asks too. Count affected held-out rows without removing
them or changing their values.

Compare including eligible restorations to withholding the 809
flagged additions. Keep incumbents unchanged across these variants.
Measure how many closed and open test ads gain earlier observations,
how many get their first prior, and the concentration by building.
Verify the split with the repository implementation and independently
check every training cutoff, the frozen IDs and both nesting relations.
Keep private IDs out of version control. This is an assignment for
a retrospective experiment, with no fit, prediction or publication.

### Test-price check before comparing the peer pools

For every test case flagged by the price screen, first require exact
reproduction of the original gross ask and decision path with the
original unrestricted peers. Then run the identical chooser using
only the final incumbent training members. Check both recovery arms
too. A recovered listing cannot be allowed to change its own
evaluation target. Use a common target definition across all arms.
Keep a private queue of disagreements about prices or paths and flag
whether any involve concessions or manual edits. No amount inferred
from other ads will overwrite a source or be used as a predictor.
A discrepancy blocks use of the affected target until resolved.

### Follow-up on shared identifiers

The first pass set aside 27,467 incumbent training ads only under
the broader identity cutoffs. The fitted ID can split one page into
several time series by bedroom count. Consequently, a later row on
that page need not read any held-out ask. Count the underlying pairs,
distinct test ads, dates and sources of overlap. Separate simultaneous
or earlier posts with a late update from subsequent postings. Measure
how many test histories lose their last remaining training example
due solely to those broader checks. Distinguish this group from ads
that were already outside the same fitted history. Check actual lease
terms and model features separately. These are sensitivity exclusions,
not findings that a home was misidentified.

### Replayed assignments

The [draw](recovery-cutoff-2026-12-12/cohort.py) started with
2,721,219 eligible Manhattan, Brooklyn and Queens rows after excluding
the reviewed non-home offers. It froze **216,989 closed and 9,780
open** test ads. For 9,734 of those open ads, the original posting
predates the model's scoring date. Among the remaining records, the
following counts are mutually exclusive in order. The first two
timing rows look only at the posting day and the date assigned to
the prior ask. Cases flagged for multiple reasons appear once.

| Treatment | Existing ads | Recovered ads |
| --- | ---: | ---: |
| Outside these three boroughs or market eligibility | — | 17 |
| Open, outside frozen test cohort | 0 | 35 |
| Ask too late within fitted history | 1,453 | 212 |
| Ask too late on another matching identifier | 27,467 | 46 |
| Gross choice could use peer prices | 1,022 | 0 |
| Eligible training rows | 2,464,508 | 7,330 |

The [counts](recovery-cutoff-2026-12-12/counts.json) imply three
nested training sets on these same targets. The control uses incumbent
training ads alone. Including all 7,330 eligible additions gives
2,471,838 training rows. The stricter arm holds back 747 of them
and uses 2,471,091. The other 62 flagged additions had already
failed an earlier check. For comparisons use only rows marked
`role=train` and keep every `role=test` row. Do not train on an open
listing or expose the review columns to the design.

| Test ads gaining an earlier ad | Closed | Open | Open gaining a first prior |
| --- | ---: | ---: | ---: |
| All eligible additions | 296 in 97 buildings | 14 in 10 | 5 |
| Stricter additions | 222 in 89 buildings | 14 in 10 | 5 |

No closed target gains a first prior. The largest building contributes
14 of the 296 or 11 of the 222. This is a small direct comparison
despite thousands of recovered listings. The stricter group preserves
all 14 open exposures by count. No ranking gain follows from a count.

The [independent replay](recovery-cutoff-2026-12-12/verify.py)
used SQL windows and the registered random seed to reproduce all
test IDs. It searched every matching pair independently of the
minimum-date calculations. It checked the actual price branches and
the exposure counts. A second build matched both files byte for byte.
The [price replay](recovery-cutoff-2026-12-12/targets.py) reconstructed
59 flagged test cases. With the other held-out ads removed and each
of the three training pools used as peers, every gross amount and
path still matched the [original](recovery-cutoff-2026-12-12/prices.json).
This guards one mechanism under fixed observations and identifiers.
The upstream selection and regrouping are retrospective, including
a price-dependent relist identifier in the original component screen.

### Cost of the broader cutoff

The [witness pairs](recovery-cutoff-2026-12-12/shared.json) connect
the 27,467 withheld incumbent training ads to 16,375 test ads through
27,781 pairs. Of those, 26,376 share page, canonical unit and label,
yet all are in different fitted histories. In 22,089 pairs the
bedroom count changes by one. The model's [history rule](../../pipeline/models/analysis/history_splits.py)
deliberately separates some such cases. The [phase clock](../../frontier/src/rentfrontier/drift_building_phase.py)
uses the fitted identifier, so a date conflict across pieces is
insufficient evidence of a leaking price.

One withheld training ad can fall after a test in a different piece
but before a second test in its own piece. Relative to enforcing only
the fitted-history and price rules, the broader cutoff removes usable
prior ads for 2,004 closed and 101 open targets. **1,505 closed and
65 open targets lose all their remaining priors**. This cost is
shared across comparison arms. Do not ship this conservative cutoff
as a change to the standard fit. The [pair check](recovery-cutoff-2026-12-12/shared.py)
keeps the status and timing strata separate.

Run from the repository root with `PYTHONPATH=frontier/src`, DuckDB
1.5.5 and both pinned state files available. In this note's companion
directory the commands are `cohort.py DEST`, `verify.py DEST`,
`targets.py DEST NEW_DIR`, and `shared.py DEST`. Use fresh directories.
Only the role table and private diagnostics contain IDs. Neither a
new feature matrix nor a fit was built from these assignments.
