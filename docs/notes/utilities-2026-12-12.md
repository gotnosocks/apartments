# What does monthly rent include?

## Protocol before review of utility statements

The [timing control](ask-chronology-2026-12-12.md) found a small
negative association between heat-included copy and residuals on
odd-hash buildings. Older models have a broad text match for utilities.
It can fire on “no utilities included”. The current MBQ model has no
such term. Distinguish the services a renter would have to pay for
separately. Do not estimate a bill, convert rents, or assume who pays
when an ad is silent.

Scan the last description of each of the 2,867,342 archived ads. Of
these, 681,699 have some combination of a service and possible payment
language. In even-hash buildings an initial pass found 140,273 stating
heat is included, 14,647 saying electricity or all utilities are included,
and 4,265 saying no utilities are included or all are tenant-paid.
Of the last group 1,277 also match the old positive phrase. This is a
comparison to a regular expression, not a claim that all those records
received a positive coefficient. On inspection some ads have extra
power charges, exclusions or an electric appliance. Add vetoes before
freezing [the recognizer](utilities-2026-12-12/claims.py).

Sample 90 different odd-hash buildings per class with distinct text,
plus 30 unresolved ads matching the legacy expression. Show all 300
masked full ads to two independent readers per case with no coded
fields, group, price, date, prediction or rank. Require at least 86
of 90 in each class to receive that class from both readers. Count
disagreements and ambiguity against the result. Keep unsupported
classes unknown. Retain the raw scan as part of the parser's scope.
Check only what was advertised, not whether a future lease honors it.

### Screening for potential value

Separate measurement from the decision to pay for a fit. Use the
earlier fractional control's closed test ads, which are disjoint from
the timing trial's closed test ads. Neither buildings nor training sets
are fully independent. Check for residual shifts on both halves and
compare each class with unmarked ads within building, bedroom count
and calendar periods through 2019, 2020–22 and 2023 onward. Use only
cells with both kinds. Weight by number of marked rows and cluster
by building. No other text terms or subgroup fishing. Expect power
to be positive, separate negative and heat weakly negative. These
associations can reflect differences in buildings, quality and brokers.
A trial needs at least one supported class with 500 exposed closed
ads, a consistent direction in both halves, a within-cell difference
of at least .004 log points and over three building SE from zero.
If a trial is justified, freeze the term set and predictions before
fitting. The timing test ads have already informed discovery of the
heat signal. They are unsuitable for claiming independent replication.

## Results before the fit

The final archive screen found 275,806 heat claims, 28,345 power or
all-utility claims and 8,246 tenant-paid claims. The [double reads](utilities-2026-12-12/reads.csv)
confirmed 90, 89 and 90 of 90 respectively. The error in the power
class came from “tenants pay gas and electric” followed by a comma and
a statement that heat was included. Ambiguous lists should be left
unmarked for heat. The comparison cases included 18 missed heat claims,
three tenant-paid and one power claim agreed upon by both readers.
Precision in these samples does not establish recall.

The [within-cell analysis](utilities-2026-12-12/contrasts.csv) used 5,426
of 21,750 marked closed test ads for heat. There were 2,991 buildings
with an eligible comparison. Their average log residual difference was
−.00540 ± .00144, split −.00532 and −.00550 across the two halves.
Neither power (+.00336 ± .00535, 766 matched) nor separate (+.00164 ±
.00513, 184 matched) cleared the effect or sign requirements.
Only heat is eligible. The direction could reflect the buildings and
ads that mention heat. It does not imply that heating lowers rent.

### One-column comparison

Use [b0heat](../../frontier/src/rentfrontier/b0heat.py) on the
[chronology](ask-chronology-2026-12-12.md) dataset with late
predecessors withheld. Its [parser](../../frontier/src/rentfrontier/heat_claims.py)
detects an explicit statement about included heat in the absence of
power or all-utilities inclusion, subject to the frozen vetoes. False
means no such signal. It is not evidence that heat costs extra. The
[preflight](utilities-2026-12-12/measure.py) matched all 266,259 marked
observations against the original screen, with all original fields and
row order preserved. Hash of the new file is
`f2f6f817200f0c852c58f624f72319e65704741d18bd06f069e02c485e225eb2`.

Proceed only on control convergence. Append one mean indicator
`ad:includes_heat` after the existing 443 columns with variant
`heat_text`, leaving historical averages, variance factors and all
other choices alone. Compare against the protected timing fit on
exactly 226,320 scoring targets with the same fixed scales, four
chains, 150 warmup, 2,160 draws, stride 12 and seed 1. Stop if any
split R-hat exceeds 1.01 or bulk ESS is at most 400.

I predict a coefficient between −.009 and −.002, +35 nats with lower
median absolute log error on 21,766 marked closed ads, positive
changes in density on both building halves and +25 nats across all
closed ads. Report all 583 marked open ads separately. For further
use require at least two building-clustered SE of improvement on
marked closed ads, improvement on both halves, lower marked median
error, no overall closed loss exceeding two SE, under .5% relative
growth in closed median error, and closed central 80% coverage no
more than .2 percentage points farther from nominal. Check blind
misses, control prevalence, eras and tail counts. No publication.

### Results

Run `c19b2f9f` cost $3.46. Maximum split R-hat was 1.005496 and
minimum bulk ESS 1,348. The comparison initially stopped because
it expected the ad group membership to stay fixed. Verified that
the only change was the registered indicator appended to that group
and made the checker enforce the exact expanded list. No fit or
score changed. The coefficient was −.004826 (posterior SD .000214).

[Paired scores](utilities-2026-12-12/paired.csv) show +62.2 ± 6.1 nats
on 21,766 marked closed ads, ahead of the forecast. Median absolute log
error fell .41%, from .03631 to .03616, and 80% coverage rose from
82.84% to 82.93%. The extreme low and high counts went from 239 and
122 to 228 and 129. The two building halves gained 35.8 and 26.4 nats.
All three eras gained density, although median error rose slightly in
the latest era.

The unmarked closed ads lost 49.2 ± 7.6 nats. Across all 216,339
closed ads the gain of 13.0 ± 9.7 was smaller than forecast, with
.02% lower median error and 80.17% coverage. All open ads gained
2.6 ± 1.6 nats but the 583 marked open ads lost 3.0 ± .95, with
3.30% higher median error and six low and 14 high extreme cases
unchanged. The term met the predeclared criteria for further study.
The losses elsewhere and on current marked listings argue for a
separate time comparison before any use for Deals. Leave it opt-in.

The [blind read](utilities-2026-12-12/trial-traits.csv) used 60 ads,
including 22 archived images on four. Renovation appeared on 7 low,
9 control and 3 high cases, and in-unit laundry on 3, 4 and 7.
One space offered for retail, restaurant or office use had escaped
the earlier product screen. In [other buildings](utilities-2026-12-12/trial-followup.csv)
the broad commercial language check found 108 hits among 96,312
ordinary ads. Only one was in the high tail. These phrases include
homes near shops. Inspect the [uses](alternative-uses-2026-12-12.md)
across the archive before staging any exclusions. Short non-null
copy appeared in 11.4% of high cases versus 3.3% of central cases.
The more complete [availability check](description-availability-2026-12-12.md)
includes nulls and comparisons within buildings.
