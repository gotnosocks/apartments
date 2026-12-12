# What does a missing description tell us?

The blinded [timing read](ask-chronology-2026-12-12.md) found sparse
copy on 14 of 40 extreme misses and none of 20 controls. Past work
considered description length for new units (November 11) and tested
a sparse-photo uncertainty term on a smaller fit (November 24).
Check whether the extraction pipeline loses useful text, then test
how much uncertainty remains after a full fit with the existing ad
and history terms. Sparse listings can be legitimate rentals.

### Before measuring model errors in this group

Use the existing B0 flag `description_known`. This requires over 20
characters in the latest record. A false flag means other text
extractors may have little to read. Length includes punctuation,
formatting and spaces. A true flag does not guarantee informative
text. Use no price, inferred condition, new reviewer label or ranking
to assign it. Check the flag against the original captures. Count
prior long descriptions for short final versions separately and
check for changes between December 5 and 11. Do not backfill from
another apartment, another ad or a later record.

The strict [timing fit](ask-chronology-2026-12-12.md) contains
86,812 short or missing training ads. Of all held-out cases,
7,223 closed and 77 open ads meet this criterion. Use the closed
sample to check central 80% coverage, tail frequencies, density and
median absolute log error, separately for each building half, era,
and availability of photos and same-unit history. Compare short
and long copy within building, era, bedroom band, history and photo
availability to reduce confounding by property type and marketing.
Report how many ads have a comparator. Use building-clustered SE.
Count prior training data without any price threshold.

For a paid test of a single multiplicative uncertainty factor on
these listings, require under 77% central coverage in **each**
building half, a deficit of over three points and two building SE
relative to the within-cell comparisons, and at least 500 matched
ads. Fix thresholds before seeing density effects. Only consider
the original flag. Check capture timing and concentration before
spending. A change in assigned uncertainty cannot make missing
fields correct. This study is exploratory on the timing split.

### Availability and uncertainty

The [inventory](description-availability-2026-12-12/inventory.py)
reproduced every flag on the 2,717,690 observations. The December 11
archive includes 97,721 short descriptions. Of these 16,707 are
blank after trimming, 37,912 have no photos and only 1,205 have an
earlier version above 20 characters. Across 2,864,793 common IDs from
December 5 and 11, two changed from short to long and 168 from long
to short. This is a small but directional loss of evidence.

Closed [scores](description-availability-2026-12-12/scores.csv) give
76.52% central coverage on short descriptions against 80.30% on the
others. This ranges from 72.44% in 2020–22 to 79.39% before 2020.
Only 34 short closed cases lack previous training history. The two
halves show 75.88% and 77.15%. Short active cases have 66.23%
coverage on 77 observations. There is substantial selection by year,
history and photo availability.

The [matched comparison](description-availability-2026-12-12/matched.csv)
uses the exact building, bedroom count capped at four, era, presence
of photos and prior training history. Each of 2,321 matched short ads
gets equal weight, with the 4,267 other ads weighted to match the cell
frequencies. Under these comparisons the coverage difference shrinks to
−.37 ± 1.26 percentage points. The deficit fails the predeclared
criteria. Skip a variance fit. The mean signed log error difference
is +.0100 ± .0023, positive on both halves. A directional difference
requires further investigation of the source of missingness.

### Older evidence, before seeing reviewer judgments

Of 1,198 ads with at least 150 characters in a previous version,
the [version audit](description-availability-2026-12-12/versions.py)
checks the most recent such version and all intervening records for
a stable listing, building, property, page, on-market timestamp,
address, layout, price, concession and fee fields. Require IDs, address,
bed and bath fields, price, and an active earlier version. This leaves
654 cases. A [masked sample](description-availability-2026-12-12/sample.py)
takes 120 different buildings and distinct texts. Require two readers
to agree on compatibility for 98% and no explicit conflicts from
either reader before considering any automated use of earlier text.
Failing this, keep the version trail for review only. Never replace
the current description or infer continuing terms from it.

### Review decision

Of the 120, both readers found 107 compatible and five in conflict.
One called eight unclear and the other two. The conflicts were the
same five cases, including a different apartment number, a studio
listed as one bedroom and an optional conversion counted as a bedroom.
Stable structured metadata can accompany incorrect prose. Leave the
source alone. The version check can recover pointers to earlier
captures for manual review only.
