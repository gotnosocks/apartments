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
