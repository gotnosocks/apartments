# Were previous asks available when the next listing began?

## Design before either fit, December 12

The site uses a descriptive model. It may learn a market level from
other apartments listed later. That is a different question from
whether an earlier ad for the same apartment already showed its final
ask when a test listing began. The history split orders postings by
`price_at`, but B0 places the final ask on `latest_day`. The
[November repost study](outlier-sprint-2026-11-11.md) considered
renamed listings. Here the starting point is the model's existing
unit ID and a timing test. No inference about why an ad ended, and
no merging of units based on similar prices.

The [archive census](ask-chronology-2026-12-12/census.py) checks
2,867,342 rows from December 11. Of 1,327,664 consecutive postings in
a fitted history piece, 34,546 have an earlier off-market date after
the next post. For 11,187, the earlier ad's last retained price event
comes after the next posting. A retained event need not provide the
chosen target. These are screening counts.

Use the [price-protected alternate split](history-replication-2026-12-12.md)
as a new control. Both arms use the original fractional bedroom rules
and original history pieces. Neither uses the rejected bedroom regrouping.
The different closed draw was frozen without reference to outcomes.
No scores for these held-out rows were examined to select this rule.

### Intervention

On the same 226,320 targets, withhold any training ad whose own
`latest_day` is on or after the UTC posting day of a test ad for
its building and fitted unit. Test every predecessor, including
nonadjacent ones. Do not use the held-out price, day of final price,
or model errors to select rows. Same-day evidence has no intraday
ordering. Keep all other inputs including training targets, the
14 previously withheld price-sensitive cases and the exact order
of the retained rows fixed. There are 1,514 training ads to withhold,
all closed. The ordered ID file has SHA-256
`da50834dcb755f377d5ed44ab964226f8ce4d485f42ced2e7f4364d705ace767`.

[All predecessor comparisons](ask-chronology-2026-12-12/exposure.py)
give [1,500 affected closed ads](ask-chronology-2026-12-12/exposure.csv)
in 1,409 buildings. Of these, 788 lose all earlier training observations,
1,163 have a prior ask that reaches the test ask date, and 609 have a
prior ask over seven days later. No open test ad loses a training
neighbor. A tie between two open test ads is not training evidence.
This estimates the effect of withholding entire rows. It cannot separate
the value of legitimate earlier information from the effect of later
updates, nor does it make the entire model a forward backtest.

### Predictions and decision

Run a paired sensitivity test on the carried mask, each fit using four
chains, 150 warmup, 2,160 sampling sweeps, stride 12 and seed 1. Use the
same fixed-scale model as the fractional study. The longer chain length
addresses the recurring [segment diagnostic](layout-history-2026-12-12.md)
in planning this new comparison. Require split R-hat at most 1.01 and
bulk ESS above 400 on every monitored quantity before scoring each.
Stop if the control fails. Check both inputs and every target before
making any paired claim. Review masked misses and controls after each
successful fit. No site changes.

* For the control, predict mean ELPD 1.22–1.37, median absolute log
  error .035–.042 and central 80% coverage 79–81% on closed ads.
  Predict median absolute log error under .035 on affected ads.
* For the version with late prices withheld, predict a drop of 250 nats
  and at least 20% higher median absolute log error on the 1,500 affected
  ads. Predict larger error growth among the 788 losing all history,
  additional uncertainty bringing affected coverage within five points
  of 80%, and a decline in ELPD on both building halves. Predict
  unaffected closed ELPD within two building SE and median error growth
  under 0.5%. Report open scores separately.
* Count timing as material if the absolute affected ELPD difference
  exceeds two building-clustered SE and affected median error changes
  at least 10% in either direction. Always separate the evidence by
  availability for a claim about prediction at listing time. A change
  in score alone cannot justify deleting earlier ads from production.

### Verification before the second fit

The [optional builder](../../frontier/src/rentfrontier/b0availability.py)
prints an audit when called with just the source directory. With an unused
destination, it writes a new research dataset. It checks a nonempty
carried test mask and rejects duplicate listings, missing keys, and
training postings that are not strictly before the test posting. It
does not inspect any price to select exclusions. The first posting day
of each test history is the cutoff. Its 1,514 removals agree with the
independent query. Output rows SHA-256 is
`2d2eb47afcfa22e018da2af202d908569cc0211667b5cfa998ee9fece641db32`.

The [preflight](ask-chronology-2026-12-12/measure.py) found 2,491,370
remaining training ads, identical retained fields in identical order,
no same-unit late evidence, and every test row intact. The source
manifest's top-level row and flag counts were inherited from an
earlier build. Use the hashed observation file and actual masks for
sample sizes. The builder refreshes those counts, as does the corrected
protection script for subsequent builds. No existing fit inputs were
edited. A [separate replay](ask-chronology-2026-12-12/peers.py)
of the source price chooser on reduced training pools found no change
of gross ask or route for 5,029 remaining training and 352 held-out ads
eligible for the large discrepancy or digit checks.

### Mechanism check before scoring

Describe the affected cases using the most recent earlier posting with
a late update. Compare to other test histories with an earlier posting
within 90 days and no late update, matched on borough, year group,
bedroom count and coarse posting gap. Compare the same property key,
display label, exact long text, shared photos, simultaneous time on
the market and equality of the two net asks. Report price equality
only as an outcome after fixing both inputs and groups. No matching on
prices, shared media or posterior values. These patterns can distinguish
some duplicated copy from less similar overlaps. They cannot establish
that one ad borrowed a price from another. Also tabulate the 1,500 by
how the matched training ad was dated.

### What the overlapping ads share

Of the 1,500 selected earlier ads, 1,495 have an ordinary price-change
date, four use an off-market date and one an earlier change. For the
1,495 the median time between postings is 31 days. The older posting's
selected price arrives a median ten days after the newer posting begins.

[Matching](ask-chronology-2026-12-12/mechanism.py) uses 1–14, 15–30,
31–60 and 61–90 day posting gaps and calendar periods through 2019,
2020–22 and since 2023. Of the affected ads, 1,329 have controls with
matching borough, bedroom count, gap bin and era. The 17,854 eligible
controls are weighted to match their distribution across cells.
[The comparison](ask-chronology-2026-12-12/mechanism.csv) finds identical
net asks in 31.6% of affected pairs versus 36.3% of controls. At least
five photo keys repeat in 8.7% versus 18.9% and long copy in 5.6%
versus 12.6%. Concurrent advertising is more common, 87.5% versus 15.2%,
as expected given the selection. Missing keys give no positive evidence.
A late price update by itself is a poor reason to merge or discard an
offer as a duplicate.

### Control results

The control at commit `70a1658e` cost $3.55 and passed with maximum
split R-hat 1.005925 and minimum bulk ESS 1,151. On 216,339 closed ads
the [scores](ask-chronology-2026-12-12/control.csv) give mean log density
1.2955, median absolute log error .03836 and central 80% coverage 80.18%.
Affected ads have .02933 median error but only 74.73% coverage. The four
control forecasts were in range. The companion fit started after this
fit passed diagnostics and before control scoring finished.

The [masked read](ask-chronology-2026-12-12/base-traits.csv) covered 20
in each tail and 20 central controls, shuffled together. The reader read
them in sequence, with 23 stored images on four ads. Heat included
occurred on 2, 7 and 1 low, control and high ads, high ceilings on 7,
2 and 3, and prewar on 4, 0 and 0. Thin evidence and disagreements
between copy and coded address or level remain. The sample alone
establishes no reliable predictor.

A [separate screen](ask-chronology-2026-12-12/base-followup.csv) of
96,312 qualifying closed observations in 26,655 opposite-half buildings
finds 7,769 with heat included in the text. Their signed log errors
average .00713 lower (building SE .00091), with .00254 lower absolute
errors. A five-fold building split gives just .062% of signed error
variance explained. Loft copy has .01216 higher absolute error but
almost no predictive value for its direction. These are unadjusted
exploratory comparisons. Neither shows what any service costs. The
same nine phrases are fixed for the companion fit.

### Paired results

The stricter fit at commit `5bf51bd4` cost $3.42. Maximum split R-hat
was 1.005238 and minimum bulk ESS 1,386. After checking target, mask
and source integrity, the [paired comparison](ask-chronology-2026-12-12/paired.csv)
found −657 ± 39 building-clustered SE in total log predictive density
on 1,500 affected closed ads. This loss was over twice the forecast.
Median absolute log error rose 72.5%, from .02933 to .05060. Central
80% coverage rose from 74.73% to 76.87%. There were 39 extreme misses
against 44 previously. The two building halves lost 328.6 and 328.4
nats. Median error almost doubled for the 788 losing all history
(+98%), against +50% for those retaining another prior.

For the 214,839 other closed ads, −32 ± 23 nats and +.075% in median
error both met the stability forecasts. All closed ads lost 689 ± 49
nats with virtually unchanged coverage at 80.18%. The 9,981 open ads
gained 2 ± 5 nats. Across all closed listings the median error rose
.39%. This average conceals the local change.

Timing is material under both criteria. Use the stricter fit as the
reference for subsequent tests. Suppressing history also removes valid
evidence about the apartment. A separate comparison can recover each
ad's dated opening ask without using the later change. The stricter fit
still has retrospective descriptions and market information, so none of
these numbers measures a fully historical forecast.

### Blind review of the stricter fit

The [trial read](ask-chronology-2026-12-12/trial-traits.csv) again
covered 20 low, 20 central and 20 high cases in three shuffled batches,
with seven images on two ads. Renovation appeared 11, 6 and 3 times.
Sparse descriptions appeared 4, 0 and 10 times. Heat appeared 3, 4
and 4 times. One ad had conflicting laundry evidence and one mentioned
a share. A photograph suggesting an extra room could show another unit.

The [nine independent-building checks](ask-chronology-2026-12-12/trial-followup.csv)
on the same 96,312 ordinary closed ads show +.00367 ± .00058 higher
signed log errors for renovation language despite its prominence among
the 20 low cases. Heat remains at −.00723 ± .00091. Loft copy is
associated with +.01215 ± .00120 higher absolute error. The small
review counts cannot identify the direction of a useful correction.
Check short or missing copy separately, including its availability
across different snapshots and the model's current information flags.
