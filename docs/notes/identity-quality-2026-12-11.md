# Apartment history integrity, December 11–12, 2026

## Decision rules before confirmation

The full December 11 archive contains 2,867,342 fit-ready listings. Study
consecutive, strictly dated ads within a building and label history. Keep
earlier and later unit labels, layout, dates and latest source evidence.
Do not use a rent, price rank, error, or previous human verdict in any
candidate assignment. This is a retrospective audit. Archived captures do
not establish which words a broker used on the first day.

Use the same hash split as the archive study. Buildings with
`md5_number_lower(building) % 2 = 0` are for discovery. The complementary
buildings are reserved for this study's confirmation. They were used in
earlier work on different questions. The pricing control is the fractional
bedroom run `drift-building-phase-unitkn-ablate-b0-onefit-bc41e4b1-mbq-frac-1211b`.

### Study design

The pipeline's [current rule](../../pipeline/models/analysis/history_splits.py)
can keep two bedroom counts together when the new ad adds a previously
missing size. This occurred 14,723 times in 9,410 buildings. In discovery
buildings, comparing each held-out ad to the most recent strictly earlier
training ad in its fitted unit, 77/1,459 with that pattern were extreme
errors, versus 197/8,581 with the same transition from missing to stated
area and unchanged bedroom count. A pattern against a training predecessor
does not prove the rule fired on that pair. These are unadjusted rates.

The [first packet](identity-quality-2026-12-11/evidence.py) samples 300 pairs
in seven strata. Two readers see shuffled, price-masked ads for each pair.
Count uncertainty and disagreement against precision. We test separately
whether we can safely separate two homes and whether we can reconnect one
home recorded in separate histories. The existing rules already handle
many labeling variants. No broad overrides on count changes alone.

The [confirmation rules](identity-quality-2026-12-11/candidates.py) are fixed
before further review. In the other half of the archive there are 80 candidate
separations in 26 buildings and 1,283 candidate reconnections in 821 buildings.
Read every separation, a random 100 reconnections, 25 near misses, 50 cases
of the missing-size exception and 25 ordinary controls. Each pair must
have support from both readers for the proposed identity action. Require
at least 95% pair agreement in the proposed direction per rule before
considering automatic repairs. Inspect concentration by building, generic
templates and contradictions. Both readers see common source evidence,
so agreement measures support, not verified physical identity.

* Separate only distinct, floor-specific labels supported by both display
  units and floor fields, without substantial common media or identical copy.
* Reconnect only when the same page, display unit, property, bath counts,
  compatible size, floor and timing support it, with at least five shared
  photo keys and a shared plan, matching long copy or matching plausible
  room count. Reused stock media and recycled labels remain risks.

An experimental change to how histories share model information may also
be tested in isolation. A statistical grouping does not assert a physical
move and cannot write ledger changes. Freeze the original onefit assignment
before changing groupings. Require exactly the same 226,320 held-out rows,
dates, buildings and targets and forbid introducing later training
observations into held-out histories. Require convergence, at least two
building-clustered standard errors of positive paired score change and
a 10% drop in median absolute log error in affected confirmation cases
for adoption. Check the full sample, both tails, periods, boroughs and
default Deals secondarily. Record fit-specific predictions before launch.

### Limits

The continuous work window starts at 23:58:25 UTC on December 11 and ends
at 11:58:25 UTC December 12. The $40 Modal allowance includes $5.90 spent
on the preceding work. Count each outstanding reservation and every settled
charge once. Do not use a failed convergence gate as a reason to resample.

## Onefit test of bedroom-specific histories

Use the unchanged fractional-bedroom control above. The [builder](../../frontier/src/rentfrontier/b0history.py)
subdivides a model history by the bedroom count on that row, so A → B → A
retains the earlier A. No model formula or source value changes. The
[full preflight](identity-quality-2026-12-11/verify.py) checked all 2,719,218
rows, every original column and the original holdout assignment. Unit
groups increase from 1,447,257 to 1,461,360. Trial rows SHA-256 is
`e6b082718f0c25af6b2faf2309527a6208cfc08eae5c001f7ec287626a62bd59`.

Before launch, the primary group is 1,409 confirmation holdouts where the
latest strictly earlier training row in the control history differs by
one bedroom and the current ad supplies previously missing area. Count
the other 1,459 in discovery separately. Also report all holdouts with
a different bedroom count anywhere in their earlier training history
(2,749 confirmation and 2,863 discovery). No prediction changes have
been viewed. The holdout hash and training population stay fixed.

I expect losing the earlier signal to hurt when a broker simply markets
a room differently. I predict a negative primary log score change of
about 100 nats, a 5% increase in median absolute log error, and wider
intervals with at least a one point increase in central 80% coverage.
I expect fewer than ten changes to the top 100 open Deals. Score all
predictions even if the sign is wrong. Require the primary thresholds
above, overall score no worse than minus two clustered standard errors,
overall median absolute error increase below 0.5% relative and coverage
no further from nominal by more than 0.2 percentage points. Check both
tails. Use four chains, 150 warmup, 1,500 draws, keep every 12th, seed 1
and the control's exact model settings. No publication.

## What the readers found

Two independent readers classified each pair. Across the three discovery
packets, the first used OpenAI and Google and the other two used OpenAI
and Anthropic. An initial read of packet two missed the text fields.
It was discarded and replaced before joining any votes. Of 600 ad slots
597 had nonempty text. No photos or plans were available on disk for
these samples. The [rubric](identity-quality-2026-12-11/rubric.md)
describes the limits of stored media identifiers. The reviewers used the
same source ads and are language models, so these are corroboration rates
and cannot establish title or physical identity.

[Discovery votes](identity-quality-2026-12-11/discovery.csv) by stratum

| Pairs | Read | Both same | Both different | Both unsure | One unsure | Opposed |
|---|---:|---:|---:|---:|---:|---:|
| Missing area becomes stated, bedroom count changes | 120 | 91 | 3 | 9 | 15 | 2 |
| Floor disagreement on different pages | 45 | 3 | 30 | 0 | 11 | 1 |
| Other aliases | 25 | 10 | 0 | 6 | 7 | 2 |
| Other bedroom change | 15 | 13 | 0 | 1 | 1 | 0 |
| Large area change | 25 | 24 | 0 | 0 | 1 | 0 |
| Different existing pieces | 35 | 21 | 1 | 3 | 10 | 0 |
| Same bedroom control | 35 | 31 | 0 | 1 | 3 | 0 |

On this evidence, a size change is a weak reason to separate homes. The
bedroom exception often appears to preserve the right history. Distinct
unit claims on different floors are worth inspection. The sample sizes
are allocated by stratum and must not be pooled to estimate an error rate.

### Recurring review

From the checkout, with the frontier dependencies installed, run

```sh
PYTHONPATH=frontier/src .venv/bin/python -m rentfrontier.history_screen \
  --catalog /data1/apartments/pipeline/datasets output/history-review-DATE
```

The [screen](../../frontier/src/rentfrontier/history_screen.py) verifies
catalog hashes and writes a new folder with a manifest and pairs.csv.
Review the two response IDs in each row against both original descriptions,
the displayed units and any available media. Entries are review requests
only. Never apply them automatically or choose holdout edits from the
queue. It reads the newest clean catalog entry, skips tied days, counts
distinct matching media keys, and takes the last capture of compacted
records. It omits rents and descriptions from the output. No scheduled
job or change to ledger rules is installed.

On the December 11 build the output matched the independently materialized
research pairs in both directions by later ID, earlier ID and rule, with
zero differences. The 159 possible separations represent just 65 distinct
unordered label pairs in 50 buildings. The 2,523 possible reconnections
span 1,589 buildings. Repeated pairs within a building are dependent.

### Confirmation

The [independent confirmation votes](identity-quality-2026-12-11/confirmation.csv)
cover 280 pairs. OpenAI and Google read packet one, OpenAI and Anthropic
read packet two, and Google and Anthropic read packet three. One of the
560 ad slots had no text. All vote keys and codes passed validation. The
local reason strings for 46 votes exceeded the requested word count.
These votes remain in the denominator. The final Anthropic reader
reported rechecking eight cases, including three changes of verdict, before
returning the file. No reviewer had the price or sampling key.

| Group | Read | Both same | Both different | Both unsure | One unsure | Opposed |
|---|---:|---:|---:|---:|---:|---:|
| Proposed separation | 80 | 0 | 78 | 0 | 2 | 0 |
| Proposed reconnection | 100 | 87 | 0 | 4 | 9 | 0 |
| Less shared evidence | 25 | 17 | 0 | 1 | 7 | 0 |
| Missing area exception | 50 | 34 | 0 | 5 | 10 | 1 |
| Same bedroom control | 25 | 21 | 0 | 1 | 3 | 0 |

**Reject automatic reconnection.** Support was 87%, including unanimous
support on every sampled pair in 74 of 86 buildings. Counting buildings
equally gives 86.6%. Even five common photos can be a template.

**Investigate separations individually.** The 97.5% pair support clears
the screening threshold. All sampled pairs had support in 25 of 26
buildings. Weighting buildings equally gives 98.5%. The two uncertain
pairs both concern the same 2A and 4A pages, with little unit-specific
copy. Each positive relied primarily on the unit or floor. Those fields
can share a single source. Physical identity is less certain than the raw
agreement suggests. A limited follow-up checks every ad in histories
with exactly two page labels using a [stronger rubric](identity-quality-2026-12-11/families.md).

The same candidate rule applied separately to the December 5 snapshot
touches 465 model rows in 56 histories. Just 23 are holdouts, six in
confirmation, none open. That sample cannot credibly support a dedicated
refit. This is distinct from the broad statistical sharing test above.

### Testing the whole proposed split

A correct judgment on an adjacent pair does not guarantee the other ads
on either page belong together. The screen finds 56 affected histories.
Of these, 39 have exactly two labels, with 304 ads. Re-read those complete
histories with two readers per history. Keep the 17 histories with more
labels out of a binary repair. Across 39 histories, both readers supported
**only three** complete partitions, both saw conflicts in eight, both
abstained on 17 and the remaining 11 had mixed votes. This is a stronger
question than whether an individual pair appears different. Reused plans,
inconsistent floor claims and generic ads matter.

[Complete-history decisions](identity-quality-2026-12-11/family-votes.csv)
and [three staged ledger proposals](identity-quality-2026-12-11/2026-12-11-separations.ndjson)
are available for review. These entries are outside the active ledger.
They would separate 41K from 28B at 15 William Street, 4J from 2I at
The Jefferson, and the two 6F listings from 7F at One Essex Crossing.
The first two have corroborating size and bath differences. The last
has explicit unit names, repeated distinct plan identifiers and a terrace
claim. A property ID is reused in the latter two buildings.

[The dry run](identity-quality-2026-12-11/check_proposals.py) uses the real
ledger parser alongside all existing entries and replays the unit status
and placement SQL with the exported page keys, stubbing unused columns.
Both pinned builds recognize all three proposals and change exactly four
ad keys. An intentionally changed page makes its entry stale. This is
a check of the proposed keys, not a rebuild of historical model rows.
One related 28B ad belongs to the frozen test set. The proposals cover
specific listing IDs and would require checking new ads on these pages.
Do not infer a model gain or apply a blanket label rule from this test.

## Results of the first history test

**Reject the first implementation.** Run
`drift-building-phase-unitkn-ablate-b0-onefit-56930cef-mbq-hist-1212`
cost $2.90. Maximum split R-hat was 1.00667, minimum bulk ESS 823.
The [paired scores](identity-quality-2026-12-11/paired.csv) match every
listing ID, building, day, outcome and split position. The [comparison](identity-quality-2026-12-11/compare.py)
explicitly checks the four omitted bedroom coefficients explained below.

| Population | Ads | ELPD change ± building SE | Median absolute log error | Central 80% coverage |
|---|---:|---:|---:|---:|
| Primary, reserved buildings | 1,409 | +387.2 ± 32.1 | .07570 → .05813 | 66.50% → 76.93% |
| Same rule, discovery buildings | 1,459 | +367.5 ± 36.9 | .07711 → .06133 | 65.04% → 75.46% |
| All with different earlier bedroom count | 5,612 | +1,086.3 ± 60.8 | .06280 → .05069 | 71.20% → 76.55% |
| All held-out ads | 226,320 | +1,353.7 ± 99.5 | .03885 → .03855 | 79.84% → 79.48% |
| Open ads | 9,981 | −0.8 ± 18.7 | .04674 → .04654 | 77.93% → 77.59% |

Both primary point forecasts had the wrong sign. Median absolute log
error fell 23.2%. The interval coverage prediction cleared its one-point
threshold. There were gains in 715 of 1,197 primary buildings and +358.7
nats remained after removing the five largest building gains. Primary
1% tails fell from 29 low and 35 high to 16 and 18. Overall, the tails
grew from 2,690 low and 2,153 high to 2,948 and 2,324. Overall coverage
drifted 0.36 points farther from nominal against a 0.2 point limit.

The [secondary replay](identity-quality-2026-12-11/ranking.csv) displaced
13 of 100 listings, missing the stability forecast. The same frozen
support, inclusion filters, fields and ranking code were used. One
additional reader saw 13 new entrants shuffled with 20 other ads.
Two entrants required conversion to reach their coded bedroom counts.
The departing ads included one misleading case. Counts went from 14
to 15 misleading and four to two unclear. These are small, partly
single-reader changes.

### Why uncertainty changed elsewhere

The original model looks back through numeric history pieces such as
`~1` when measuring changes in an apartment's advertised layout. The
trial appended a nonnumeric bedroom suffix to every unit. It broke that
lookup, including for many apartments whose training histories stayed
intact. The previous and range indicators for bedrooms became constant
and dropped out of the design. The total number of ads carrying a
count-change warning fell from 313,681 to 48,777.

The [noise comparison](identity-quality-2026-12-11/scales.py) verifies
identical fixed factor names and values. Of 26,526 predictions with
lower noise, 23,721 changed by exactly the reciprocal of the 1.547816
count-change multiplier. In the lower-noise group, extreme tails rose
from 464 to 910. Among 199,182 with the same multiplier, the count
went from 4,344 to 4,351. The remaining 612 went from 35 to 11. The
first test changed two things in effect. The [follow-up](layout-history-2026-12-12.md)
keeps the whole-unit lookup intact.

### Blind miss review

[One reader](identity-quality-2026-12-11/misses.csv) saw 20 low, 20
central and 20 high closed ads in distinct discovery buildings in shuffled
order, with the score key and rents masked. The reader inspected all ten
locally stored images for two of the ads. The packet excludes marked
shared, subsidized, short-term, concession and bedroom-conflict ads.
The many free-form labels are exploratory. No-fee wording appeared in
3, 10 and 3 ads respectively. Dishwashers split 7, 8 and 0, luxury
0, 3 and 5, renovation 8, 4 and 9.

[A separate phrase check](identity-quality-2026-12-11/followup.csv)
uses 95,976 eligible ads in 26,738 other buildings. Dishwasher mentions
accounted for 27.6% of high misses and 27.5% of central ads. Luxury
was also nearly even. No-fee wording was present on 11.8% of low,
15.3% of central and 13.5% of high ads. The mean absolute log error
was .00458 lower (building SE .00058) with that wording, but this
binary term explained only .090% of absolute residual variance in five
folds by building. Renovation wording explained .074% of signed residual
variance. These are correlations on a rejected fit. They neither
establish a missing fee amount nor identify a particular lease as wrong.
The [earlier fee study](causal-screens-2026-11-13.md) also found small
and time-varying differences. No blanket price or amenity correction.

For local replay, run the [snapshot](identity-quality-2026-12-11/snapshot.py)
for archive and fit, then the pairing and evidence programs in this
folder. The original command for the first grouping is
`python -m rentfrontier.b0history SRC OUT` without the layout option.
Run `verify.py` in the frontier environment. Given the two stored
`pred_scores.npz` files, run `compare.py output/identity/paired.csv` and
`scales.py`. The site replay needs the same local December 5 support
files and `PYTHONPATH=src:frontier/src`. Use `ranking.py` for that check.
The [blind sampler](bath-history-2026-12-11/misses.py) used
`--discovery-only --seed 20261212`. The order and review reasons stay
local. Run `miss_read.py` without arguments for the published counts and
`followup.py` for the building comparison.
