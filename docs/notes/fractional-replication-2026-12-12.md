# Do fractional-bedroom descriptions help on a second set of histories?

The [original test](archive-outliers-2026-12-11.md) gave a clear
improvement in the directly affected listings. The smaller count
describes what the ad claims, never a change to the apartment's
recorded bedroom count. Before carrying this step into future
candidate builds, check it once on the [second sample](history-replication-2026-12-12.md).
This is a replication of the fractional claim feature, independent
of the abandoned bedroom-history regrouping.

### Design and predictions before fitting

Use the existing strict timing fit `5bf51bd4` as the arm **with**
the feature. It has already been examined for other questions. Use
one new fit to take the feature away. Report changes throughout as
**with minus without**. No search among alternative parsers, seeds,
or samples. The comparison is on the same frozen archive, with
different held-out closed histories and the same open listings.
The two training samples overlap. Buildings recur. Earlier model
work used both sets. This is no prospective validation.

Check the prior edit list digest and all 4,766 changes against the
unmodified December 5 bedtext and textflags file. Exactly 4,759
survive the timing and peer masks. Reverse only those changes to
`bed_text` and `bed_text_fewer`. Verify all other fields, the whole
test membership and feature input paths, including strict timing.
Require unchanged targets and ordering. Verify every closed test
history is outside the first held-out histories. Keep the same model,
443 columns, scales, four chains, seed 1, 150 warmup, 2,160 sampling
sweeps with stride 12. Stop on maximum split R-hat above 1.01 or
minimum bulk ESS at most 400. No rerun.

The main comparison is 178 directly changed closed listings from 161
buildings in the original confirmation half. Expect +16 nats and a
15% reduction in median absolute log error. Require at least two
building-clustered standard errors of gain and no worse median
absolute error, plus a positive gain in the other 168 closed cases.
Expect positive results across all 346, strongest in earlier years.
Report interval coverage, both extreme tails, boroughs, periods,
untouched cases and all 9,981 open ads. Only five edited open ads
recur. They do not count as replication. Expect little overall change.
Require no closed score loss over two building SE, median error growth
under .0005 and 80% coverage within .2 percentage points of the
unmodified fit. A failure would leave the feature in research pending
further evidence. Nothing in this test publishes a fit.

### Input checks

The [reversal](fractional-replication-2026-12-12/build.py) restores both
text fields to the original values on all 2,717,690 retained rows,
including all 4,759 original edits still present. Every other column
compared equal in order. The new rows digest is
`82812124f158205d7bd6cffbef0cd5673999d7f5860894e8f19e48d268b6aeea`.
The [assignment check](fractional-replication-2026-12-12/evaluate.py)
verified the carried mask and 9,981 common open ads. The changed closed
group includes 311 Brooklyn, 14 Manhattan and 21 Queens ads. Its 170
pre-2020, 107 in 2020–22 and 69 more recent cases limit the precision
of contemporary conclusions.

### Fit check

The reversal fit `56ffd866` completed on one H200 for $3.29.
Four chains with 150 warmup and 2,160 sampling sweeps each, keeping
every twelfth sweep, passed with maximum split R-hat 1.00559 and
minimum bulk ESS 1,339.49. This establishes sampler convergence only.

### Replication decision

The [paired scores](fractional-replication-2026-12-12/paired.csv)
compare the same 226,320 targets and posting dates. The primary
178 changed ads in reserved buildings gained **8.9337 ± 4.4890
nats**. That is 1.990 standard errors, just below the predeclared
two-SE minimum of 8.9781. Median absolute log error fell from
.04314 to .03704 (14.13%). This fell slightly short of both forecasts.
Median signed error shifted from −.01464 to +.00247. The central
80% interval covered 80.90% without the feature and 84.83% with it.
The low and high extreme counts went from three and one to one and two.

The other 168 changed closed ads gained 17.19 ± 4.69 nats. Together
the 346 gained 26.12 ± 6.50 and median absolute error fell 12.26%.
The interval covered 84.39% against 80.35% before. The counts in
the two extreme tails went from three and two to one and four.
The largest gain came through 2019 (+19.06 ± 5.10), followed by
2020–22 (+4.10 ± 3.40) and recent years (+2.96 ± 2.07). Brooklyn
accounted for 311 of the 346 and 22.56 nats of the gain. There were
only 14 in Manhattan and 21 in Queens. Both had positive estimates.

All 216,339 closed ads gained 36.48 ± 10.78 nats. The unchanged
215,993 gained 10.36 ± 8.51. Closed median error fell .05%, interval
coverage moved from 80.17% to 80.18%, and low and high extremes went
from 2,499 and 2,003 to 2,494 and 2,004. The same 9,981 open ads
gained 3.20 ± 2.35, with coverage moving from 77.89% to 77.92%.
Only five had a direct edit. No new claim about live performance
follows from their smaller error.

The overall safeguards passed. The primary comparison missed the
threshold, even though the improvement in direction and size is
consistent with the earlier study. Keep the optional step available
for research. Do not round the result up, pool the training samples
as independent experiments or adopt a default change on this evidence.

### Blind check of the arm without the feature

The reader examined the 60 masked ads and 13 stored image files
for five listings. On checking the three floor-plan files directly,
two were versions of the same plan and both showed the WD label.
The other was a different plan in a photo directory. Count these as
two distinct plans. Photo-only quality judgments remain uncertain.

In the [blind counts](fractional-replication-2026-12-12/trial-traits.csv)
in-unit laundry appeared in 11 low-tail, four control and four
high-tail ads. A gym appeared in nine, four and two. The
[follow-up](fractional-replication-2026-12-12/trial-followup.csv)
used a different set of buildings and the same 14 text screens as
before. Laundry wording appeared in 177/1,158 low-tail cases (15.3%)
and 8,989/50,030 controls (18.0%). A separate
[gym check](fractional-replication-2026-12-12/gym.csv) using
`gym`, `fitness room`, `fitness center` or `fitness centre` found
196/1,158 (16.9%) and 9,236/50,030 (18.5%). Neither difference
supports the initial pattern. Very short text again appeared often in
the high tail (105/921 compared with 1,668/50,030 controls). These
screens are exploratory and overlap earlier studies. The [prior
matched analysis](description-availability-2026-12-12.md) found no
clear residual coverage problem after adjusting for observed differences.
