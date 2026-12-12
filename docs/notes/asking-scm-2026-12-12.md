# Asking rents in three boroughs, December 12, 2026

## Before estimation

Use the December 12 SQLMesh export e6deb79ae55ebdd2 and its records.
The target is the opening monthly asking rent on an observed ad. The pipeline
already selects, reconciles identities and edits some fields retrospectively.
The 2,722,210 rows in the three boroughs span 1,448,402 split units.
An informational or policy intervention holds the apartment and its listing
opportunity fixed. There is no observation of rent paid, demand or unlisted stock.

* Freeze the evaluation before fitting. Estimate the price function on dates
  through 2025, calibrate on early 2026, use late spring 2026 for development.
  Judge once on July through November 2026. Reveal opening prices to the history
  process only after the period being predicted. Keep December for subsequent use.
  Predict below 5% median absolute percentage error with 78–82% inclusion in an
  80% interval overall. Expect much larger misses on first appearances than
  repeats. Report both, each borough, other coverages, bias, log score in log
  dollars, and simple baselines. Measure the contribution of retrospective ad
  details. No current price, concessions, markdowns, broker language, duration
  or unrestricted description embeddings as pricing inputs.
* Estimate a relative FARE Act contrast using buildings with at least four
  substantial 2022–23 descriptions, comparing zero no-fee mentions with at
  least half. I expect a rise of 1–5% in the first group relative to the
  second. Contrast July 2025–June 2026 with July–October 2024, allow for
  anticipation, omit June 2025. Use unit effects and local time controls,
  check an earlier placebo, changes in listing counts and stricter exposure.
  Silence does not establish a tenant fee. No untreated city is observed.
* For ads with a prior in-building laundry report, contrast switching to
  in-unit laundry with continuing to report in-building laundry. I expect a
  positive 2–6% same-apartment contrast, smaller among units without renovation
  language. Account for building and timing, require stable layout, look for
  prior differences, reverse switches and signs of bundled improvements.
  Missing means unknown. Do not equate a reporting switch with installing a
  machine.
* Keep parameter uncertainty distinct from uncertainty about an individual
  price. Check estimators against simulated data, including a failure under
  hidden confounding. Report sensitivity to nonparallel trends and unmeasured
  improvements. Event estimates are conditional scenarios if the data undermine
  identifying assumptions. Use no results, features or fits from the earlier
  pricing models.

The predictions above were recorded after counting coverage and non-price text
flags, before estimating outcomes by exposure or fitting a model.

## Target clarification before seeing effect estimates

Tracing the export through `ops/pipeline/observations.py` confirms that
`observations.jsonl` maps asking rent to the *latest net* column. Use this
as the primary target, keep the opening ask as its own outcome, and use
the gross column to separate later repricing from recorded concessions.
Score both endpoints without giving either current ask to the predictor.
Apply the same error and coverage goals to both. Report July–September as
a maturity check since newer listings may still change price. The initial
projection solver stopped on its convergence check without returning estimates.

## Additional location test before fitting that contrast

The first two designs rely on language or amenity coding. Add a comparison
whose assignment uses neither. Measure how much the three new Second Avenue
Subway stations shortened straight-line distance to a station on the Upper
East Side. Use the MTA stop coordinates and January 1, 2017 opening. Select
the corridor within 750 m across and −1,450 to +1,220 m along the avenue
from 86 St. Use 2014–19, unit effects, quarter by cross-street band and
quarter by bedroom controls. I expect a positive relative change of 1–4%
for a 400 m distance gain. Check earlier years, whether it survives removing
apartments near construction and whether it also appears away from the line.
These are changes at opening, possibly including removal of construction
nuisance, anticipation and local spillovers. The fixed site and the change
in service are separate causes.

## Second prediction experiment

The detailed model on 23,813 settled May–June ads gives 3.84% median
absolute percentage error and 79.7% coverage. Omitting the detailed fields
gives 3.90% and 79.5%. The largest problem is unseen buildings (7.70%
with details). The score improved from 300 to 500 to 750 trees.
Test an online latent-state filter, including fine spatial cells, against
the detailed fit at the same 750 rounds. I expect at least 0.01 nats per
ad in mean log score and below 7.6% median error at unseen buildings. Also
evaluate a longer fit on the development months only. For the joint law,
estimate the probability the price stays unchanged without looking at
either opening or latest price. Compare its Brier score with the calibration
period base rate. No test results have been read.

## More direct exposure check

A check of the text found that generic “fee applies” can refer to bicycle
storage. Narrow the *explicit* sensitivity flag to broker language. The
main analysis still uses only baseline no-fee mentions. Before scoring on
the reserved months, also specify a separate replication. For each of
July–October 2025 and 2026, take the apartments also listed July–October
2024, one observation per apartment per window. Compare growth within
neighborhood and bedroom count where both exposure groups are present.
I expect the explicit broker marker contrast to remain positive, larger
than the zero-mention contrast. Check 2023 to 2024 for a pre-existing
difference using a disjoint 2021–22 assignment window. This tests
persistence and timing. It cannot establish actual fees paid.

## Final checks to make before opening the test months

Repeat the main laundry design using only second ads in the five test
months. Expect a positive but noisy coefficient given the recent 1.05
log-point estimate. Use aggregate building resampling for pricing metrics.
The late prices of July–November ads are evaluated as observed by December
12, including ads still listed. The separate maturity cut is July–September.
Check high and low misses by traits coded without consulting the price.

## Freeze for the chronological test

Select the state model at 1,800 trees for both outcomes. On 23,813 settled
validation ads its net error was 3.77% and its mean log density 1.279.
At 750 rounds, the gain over the detailed model was 0.016 nats (met).
On 525 ads with no building history in ten years, median error went up to
7.97% (missed). Keep this result as a separate slice. The change classifier
beat the constant Brier score, 0.157 to 0.204. Residual rank correlation
overpredicted mean absolute log revisions in simulation (0.030 vs 0.020).
Fit the dependence parameter by matching the April movement moment instead.
This yields 0.023 on the same validation sample. The movement simulation
remains approximate. Freeze the hashes in rent_scm/results/validation.json.
Score all models once in the July–November replay, including still-open ads.

## Final results

On the same 81,050 held-out ads in all fits, the selected model achieved
3.96% median absolute percentage error and 78.75% coverage for latest net
asks. Opening figures were 3.56% and 79.19%. Both passed the prespecified
targets. The net log score was 100,453 compared with 98,220 for the
detailed model and 95,343 with reduced attributes. The apartment-history
hypothesis held, 3.66% error on repeats and 4.58% on first appearances.
Buildings without ads in the preceding ten years remained difficult at
7.82%. The ad-history clock check reproduced all five raw model outputs on
839 first-day test rows with all current and future prices withheld.

The mean log revision magnitude on the joint simulation check was 0.0288
compared with 0.0300 observed. Brier score for an unchanged ask was 0.184
against 0.237 from the April mean. In the 1% most overpriced by the model,
11.0% mentioned restrictions or affordable housing versus 3.3% overall.
The 1% most underpriced had duplex, townhouse or brownstone language in
21.0% versus 8.5% overall. The held-out sample remains frozen.

The opening-price hypotheses were partly borne out. The broad fee proxy
gave 1.22% greater opening growth but only 0.87% net. The explicit subgroup
gave 4.21% net and its matched same-season replication gave 3.63% in 2026.
The 2024 placebo was −0.04%. This says little about citywide incidence.
The laundry opening contrast was 1.58%, below the forecast. The net
contrast of 1.54% shrank to 0.38% without renovation language. The
held-out net contrast was positive at 2.42% and again accompanied by
a jump in dishwasher reports. The subway contrast of 2.15% fell to 0.39%
allowing differential trends. The prior trend and poorly supported western
placebo make a simple opening interpretation unconvincing.

See the self-contained rent_scm/report.html, rent_scm/README.md and
rent_scm/results/ for exact specifications, uncertainty and diagnostics.

## Follow-up, before extracting the event paths

Keep the first replay and its weights unchanged. Its late-2026 scores and the subgroup
patterns above have already been seen. Do not present a reanalysis of those ads as a
new blind test. The first eleven days and partial twelfth day of December have not been
scored in the report. They can test openings, but are small and too recent for reliable
final observations.

The explicit historical broker marker predicts higher growth on units returning in
later years. Check a different margin with no return requirement. Reconstruct the gross
price at the end of June 10, 2025 for ads first appearing in the prior 60 days that are
still ACTIVE in the archive's dated status log. Follow those same ads for seven days
including the effective day, through the first exit, keeping the last advertised price
if they leave. The primary outcome is the within-ad log change capped at ±log(1.25).
Record exits separately, along with increases, decreases, day one, days 14 and 28, the
uncapped result and the previous week. Current ad wording cannot assign exposure.
Use the explicit 2022–23 marker and the original high no-fee comparison buildings.
Compare within neighborhood and 0–1 vs 2+ bedrooms with all six groups represented,
using common harmonic-mean counts and neighborhood uncertainty. Subtract the mean
of gaps 52 weeks earlier and later, which land on the same weekday. Also report each
year, the broader proxy, and neighboring placebo dates. Expect a positive excess
seven-day change below 2%, smaller than on re-entry, and more upward revisions.
The recorded pipeline cohort can itself depend on eventual price or status. This
diagnostic cannot recover omitted listings, identify fees paid, or rule out anticipation.
Measure entries including buildings with zero new ads over the four weeks before
and after the same dates. I expect some displacement of entry before the change.

## Prediction follow-up before fitting on disjoint buildings

The natural cold sample is small. Remove every historical ad from 20% of buildings by
a deterministic hash of bid before refitting the reference, history, location, scales
and calibration. Assign one half of that 20% to development and the other half to
evaluation. Only introduce those buildings on their first day observed in May–June
and July–November 2026 respectively, retaining all simultaneous ads and no subsequent
ones. Their prices cannot inform their own forecasts. Earlier test days may inform
future market states. Fit and calibrate on the remaining 80% with the original timing.
Remove development-only buildings from the evaluation stream. Compare on identical
ads to an independent refit of the state model under this mask. No challenge building
was in that fit. These are new information sets for old dates and ads, not new dates.
Report the genuine first-building subset separately. Also evaluate against the
original model on the complete history, clearly labeled as a retrospective reanalysis.
Reserve the unseen December openings as a short chronological check of any winner.
Only first appearances after 10 years there may be too rare for conclusions.

Try the following increments, each with an ablation. First use lot and street-block
physical attributes from the last PLUTO release published before 2026, matching by
borough, normalized address and proximity and flagging uncertain links. Second add
a fixed, price-blind set of interior, layout and quality details from the earliest
answer, including explicit indicators for whole-house and garden use and physical
features of high-end homes. No monetary text, availability terms or unrestricted
text model. Third test local peers from other buildings, adjusting for differences
in time, type and layout. My forecast is the first two changes together improve
unseen-building net median error by 0.3 points and log score by 0.02 nats per ad.
I expect about 0.005 nats more from the third. Choose on the development set using
net log score with an error and 80% coverage check. Report opening results,
uncertainty by building and the calibration of the no-change probability. More
experiments require a separate note before fitting. The blind December sample
remains sealed through development.

## The within-ad test and timing checks before extending it

Linking the last fetch gave a price and status history on every panel ad. The primary
overlap comprised 2,299 ads in 30 neighborhoods, including 177 exposed and 560 control
ads in 2025. The one-week excess was 1.217 log points (0.488 to 1.946), as predicted.
The difference in the frequency of upward revisions was 12.75 percentage points.
The day-one price difference was 1.08 log points, compared with a range of −0.45 to
0.27 for the sixteen seven-day date placebos. The broad proxy had a 0.41 point change.
New entries fell by a relative 0.054 per exposed building on four-week windows,
but with substantial uncertainty. The study provides little evidence for displacement.

Three warnings qualify the contrast. Removing the cap gives 0.88 points with an
interval spanning zero. Matching on age in addition gives 0.94 with an interval
spanning zero. The previous week among ads old enough to measure it shows an excess
of 1.65 points. Those are survivors of that week, so measure the previous week again
on a risk set actually drawn before it. Check daily windows from four weeks before
through two weeks after June 11. I expect a positive difference starting in the
final week before June 11 with the largest daily gap on the 11th itself. Also take
the entire ad set at the start of June 4, carry exits through to June 17, and
report both the seven days before and seven days after on that same risk set,
including the sum. Examine the timing of exits, whether single records or implausible
prices drive that result, and whether patterns hold at addresses without frequent
automatic repricing. Treat these as exploratory analyses after the first result.

## Timing results and a new dynamic experiment before fitting

On independently drawn daily risk sets, the largest explicit one-day difference was
June 11, 1.08 log points. June 10 gave 0.81 and June 12 gave 0.41. In the June 4
cohort the prior week showed 0.59, and the next week 0.70 including earlier exits,
as anticipated. The two-week total of 1.29 (0.70 to 1.88) shrank to 0.96 (−0.02 to
1.93) uncapped. The excess fraction leaving in the first week was 11.0 percentage
points. That matters for interpreting the original midnight June 11 sample.
The broader exposure gives only 0.20 log points on the fixed two-week comparison.
Do not add estimates from different risk sets or equate the contrasts with citywide
effects. The historical marker may pick out very different landlord practices.

The price model needed a user-supplied response of latest net to setting an opening
ask. Estimate a related response more directly from dated **gross** asks. Start at
midnight following the opening day among ads still active with a usable posted price.
Stop on first exit from ACTIVE. Within each of four weeks jointly generate exit,
whether the posted price changed before exit, its direction and absolute log size.
Carry the last advertising price after exit. Cap a weekly movement at ±log(1.25).
The order of draws within a week is a factorization, not a claim about event order.
These are offers and ad withdrawals. No inference about a signed lease.

Use a fresh reference for measuring pressure, learned on openings before 2023.
Build subsequent features on the same event clocks. Estimate transitions on 2023
through November 2025, calibrate using January–April 2026 and check May–June.
Use only outcomes matured by each information cutoff. Lock choices before
checking July–October 2026 openings on their four-week paths. The earlier benchmark
already examined their opening and latest asks, not their paths. The event studies
above also examined subsets of dated outcomes.

My prediction is that the opening premium relative to a price-blind forecast
improves the held-out joint log probability of exit and price direction by at least
0.003 nats per ad-week over an identical model without that signal. Check marginal
withdrawal and change calibration and four-week rollouts. Given a 5% increase I
expect more cuts, fewer exits and a positive final price shift smaller than 5%
under the full conditional response. Reuse exactly the same shocks in both worlds.
Vary how much of the hypothetical shift acts on the fitted response from none to
all. These mechanisms agree observationally. Neither the independence of residual
pricing from hidden quality and urgency nor a causal price elasticity follows
from forecast accuracy. Check overlap, restrict the simulation to modest changes,
and keep this intervention distinct from the policy price shift.

## Building challenge development results and a scale correction to test

The first three fits were compared on 1,230 settled net outcomes from the withheld
buildings in May–June. Median absolute percentage errors were 8.50%, 8.36% and
8.00% for the baseline, then adding parcel data and then interior details. The
combined 0.045 gain in mean log score (building bootstrap 0.022 to 0.066) and
0.50 point change in median error exceeded the initial predictions. The interior
arm's opening error was 8.00% across 1,799 ads. Its 80% net interval covered only
76.10%, with 14.63% below the band. The peer fit is running, its score unseen.

Try a separate calibration for ads with no prior property ad in 3,650 days.
Keep location and scale trees fixed. Estimate a common additive standardized
residual shift and a multiplicative spread adjustment from the median and
10–90 percentiles. Pool half the shift and one quarter of the spread back toward
the current estimates. For the artificial masking evaluate a deterministic split
by building within the development fold before freezing a correction. For full
history learn it only from natural cold cases in April–June and net labels
released before July. Check both directions in the tails. Expect coverage to
improve at least one point and median error to be within 0.2 points. Retain
the correction on the challenge if it improves log score and coverage and
does not worsen median error by more than 0.2 points in that check.

## Freeze the removed-building test

At 1,230 settled development rows the peer fit gained 0.0035 nats over the
interior fit, slightly below the 0.005 forecast. Its 7.98% raw median error and
74.23% coverage became 7.91% and 78.54% under five-fold out-of-building
recalibration. The corrected opening median error was 7.62%, coverage 79.04%.
It has the best cross-fitted log score for both targets. Freeze this fit with
its separate calibration for no building history. Compare to the masked state
baseline once on the reserved buildings' first July–November day. My prediction
is a gain of at least 0.02 nats per net ask with 76–83% coverage. Also fit the
peer specification on the full history. I expect a smaller net gain there and
an improvement in opening errors on the incomplete December window. A full
refit uses the same calibration rule but only natural cold cases. The code
uses the same signal and the same row ordering after the move to batched
attachment. Check the feature values against the original development file.

## Dynamic development findings and next falsification

On 15,991 May ads followed for four weeks, the weekly log score for exit and
direction improved by 0.0114 (0.0091–0.0136) when including the initial premium,
passing the planned threshold. In 3,000 simulated ads, 85.3% left within four weeks
against 86.2% observed. At least one weekly decline was forecast on 14.2% compared
with 12.1% observed. A 5% increase at full response gave a 3.47 point reduction in
exit, 4.16 points more cuts and 0.0452 higher final log offers on the supported
subset. These simulations condition on the first night, so they need not agree
with a hypothetical shift in both unconditional price margins. Freeze the current
model before scoring July–October paths.

Separately challenge the interpretation of the price signal. For apartments in
consecutive stable-layout pairs at least 180 days apart, compare how a higher
opening premium predicts the *change* in four-week exit and cut incidence.
Control for location and both listing months. Check whether the later premium
also predicts *past* marketing outcomes conditional on the earlier premium.
I expect a negative exit and positive cut association for a 5% higher premium,
and a smaller but nonzero reverse-time relationship. Prior outcomes can
influence current strategy. A nonzero reverse association is a warning
against equating the forecast response with a causal elasticity, not a way
of adjusting it away.

## Prior-export check, specified before any December scores

The immutable snapshot used for the first experiments combines histories and later
edits. Test the chosen peer specification on six later dates using earlier exports.
Rebuild the fit inputs from rows-46c28a792e87f72e (available on December 5).
For each day December 6–11 use only its ads in the next morning's export. Use the
first archived answer only when its content is verified available by that export.
Freeze historical price and closing information from the base archive. Accept no
subsequent edits to forecasts or to the labels used for performance. The later
December 12 panel may be used for an audit of overlap and revisions *after* the
prior-export evaluation. Compare opening performance on the common ads, and
report the selection differences. I expect the six-day performance to be within
0.5 percentage points in median error of the ordinary December replay and to
achieve 75–85% coverage. This is a retrospective test of data vintages. The
records are already public when an offer is replayed. There was no sealed
real-time deployment. Keep watching for changes in ad attributes and unit keys.

## Full-history development result and model-combination check

On settled May–June net outcomes the full peer model changed median error from
3.768% to 3.769% and log score from 1.27932 to 1.27812. Opening score increased
by only 0.00168. The data refute my forecast of an overall net improvement at
this stage. The natural cold adjustment under five-fold building splitting did
improve coverage from 76.0% to 78.6% for net and 73.8% to 78.4% for opening asks,
with tiny improvements in both scores and errors. Freeze the full peer fit with
those adjustments. Evaluate it as planned regardless of the next check.

Test whether the models make complementary errors on buildings with history.
For those rows average both log locations, use the mean squared scales plus
the between-location variance as the new squared scale, and average change
probabilities. For buildings with no ad in 3,650 days take the peer fit. Fit
its own residual and joint calibration using April, preserving the frozen peer
cold calibration. Compare to using the original fit everywhere that history
exists and the peer fit elsewhere. I expect the combination to gain at least
0.003 nats in mean log score and to maintain 78–82% net coverage. Choose using
settled May–June log score at buildings with history. The December price labels
are still sealed. The earlier-export experiment remains a check of the peer
model alone, specified before this experiment.

## Selection and weekly test results

On the May–June development months with building history, averaging improved
net log score by 0.00471 nats (forecast 0.003) and coverage was 79.97%.
Median error went from 3.7145% to 3.6851%. Choose equal weighting at these
addresses and full peer weighting with no building history. Lock the fitted
components, residual and joint calibration in results/blend_fit.json.
Keep the original benchmark and the building removal test distinct.

The trajectory test had 68,753 usable first nights from 70,937 openings.
Adding the price signal improved joint exit and direction log score by
0.01060 nats per at-risk week (0.00929–0.01190) with a gain in each borough.
In 3,000 sampled trajectories predicted 28-day exit was 82.65% against
84.43% observed. At least one weekly decline was forecast on 18.54% vs
17.63% observed. Among 2,638 ads within the price support check, at full
response the 5% posted increase generated 4.62 points more declines and
3.25 points fewer exits by four weeks. The mean log gross difference was
0.04457 or 4.56% at the geometric mean. These signs agree with the forecast.
There is no control for a change in urgency or unrecorded quality. The
simulation is a comparison of assumptions, with a mechanical 5% response and
zero extra exits or declines at zero price sensitivity.

## Frozen prediction tests and the reverse-time result

Removing all history for 2,446 buildings left 2,660 ads from their first
July–November day. The combined measurements and revised calibration gained
0.0552 nats in net log score (paired building interval 0.0396 to 0.0730),
above the 0.02 forecast. Net coverage reached 80.41% versus 76.17%. Median
net error went from 7.74% to 7.50%, a change of −0.24 percentage points
(−0.57 to +0.006). Opening error changed from 8.38% to 7.73% (difference
−0.98 to −0.38 points), with 79.92% coverage. This test measures transfer
after removing addresses, not the mix of actual first appearances.

With full history the peer fit alone fell short of the net score forecast,
losing 0.00012 nats against the original state fit. It improved opening score
by 0.00189. The frozen combination gained 0.00675 nats on the net ask and
0.00810 on opening. Median errors were 3.924% and 3.537%, with 78.72% and
79.20% coverage. These 81,050 ads were already scored in the first study.
With no building ad in the preceding 3,650 days, net median error was
7.62% versus 7.82% before. The archive flag join agreed exactly in 151
columns on 2,104,736 development rows.

December 1–12 was the reserved opening test. There were 4,862 asks, some
still active. The peer specification alone went from 3.656% to 3.625%.
The frozen combination gave 3.580% (3.431–3.767%) and 80.44% coverage,
with a 0.00811 gain in mean log score (0.00303–0.01421). No later net
price is scored in this window. Keep the model fixed after seeing it.

For 116,504 stable pairs the 5% higher relative first-night offer predicted
5.03 percentage points more declines and 3.33 points fewer exits by day 28.
The future premium conditional on the earlier one predicted 2.04 points
fewer earlier declines and 1.26 points more earlier exits. The signs and
smaller reverse dependence met the forecast. Learning from earlier marketing
and common hidden causes are both plausible. Avoid interpreting the
conditional response law as an estimated causal price elasticity.

## Selection follow-up before estimating an observation mechanism

An ad price exists only if the unit is advertised. Extend the previous
same-season comparison beyond the selected pairs. Use the same July–October
2024 baseline cohort and report 2025, then 2026, with 2023→24 as a pre-law
check. For each baseline apartment keep the next summer's first recorded
ad only when the apartment, building and layout match. A missing match
is a zero return. The main groups use explicit broker language and high
no-fee incidence from the two pre-baseline years. Repeat with the broad
definition. No policy group is unexposed to the citywide rule.

Model separately the chance of an observed return R and the subsequent
change G in log net ask, clipped to ±log(1.25). Report three exhaustive
events among all eligible apartments. They are no return, a return with
growth of less than 5%, and a return with growth of 5% or more. A missing
return always gives zero contribution to both of the latter events, without
imputing a price. Contrast both rates and growth among observed returns
after standardizing to areas of covariate overlap. Include gross opening
growth, uncapped net growth and the original unadjusted numbers as checks.

Use baseline location, layout, amenities, listing month and building
characteristics, including pre-baseline ad count, with an additional check
conditioning on baseline log net ask. Exclude the marketing indicators that
define group membership. Cross-fit nuisance functions in five building
folds. Use the overlap target e(X)(1−e(X)) with an influence correction
for estimating e. Check balance, effective sample size and calibration.
Cluster at neighborhood level and check the building grouping. Report a
simpler propensity-weighted contrast alongside the augmented one. Treat
these as sensitivity analyses of the earlier results, not new sealed data.

Finally ask what if all baseline apartments could be advertised. For that
hypothetical only, use a second model assuming observed and missing changes
have equal conditional means, with the estimated return probability floored
at 0.02 for the residual correction. Report the result under deviations from
this assumption, including the discrepancy between non-returners needed to
erase the contrast and worst-case bounds with only the clipping restriction.
Point identification requires untestable extrapolation. A nonreturn can mean
an unmatched unit or an ad on another platform. It need not mean renewal.

Based on the results above I expect a lower 2025 observed return rate for
the explicit group by at least one percentage point, and over two log
points higher adjusted net growth among its returners. I expect the
difference in unconditional incidence of a return with a 5% increase to
be smaller than two percentage points in magnitude, and a differential
selection departure under six log points to be enough to erase the
all-return contrast. Expect weaker growth in the broad comparison. A
placebo of similar size to the main contrast will be treated as evidence
against the interpretation as a policy effect.

## Results on the earlier exports and combined model failures

All 2,557 ads in the six-day cohort had an identical first response in their
own export and the cache. Median opening error was 3.517% with 80.33%
coverage. The final export had 2,544 ads on these dates, including 2,534
also in the earlier replays. None of those changed opening price, building
or date. Their median errors were 3.508% with earlier data and 3.449% with
the final export (difference −0.084 to +0.206 percentage points). This
meets both forecasts. The median absolute change in the predicted median
was 0.64%, 95th percentile 2.44%. The change also includes retraining.
The remaining 23 early-only and 10 late-only records illustrate cohort
changes. No real-time deployment is implied.

In the combined model 11.1% of the 810 most overpredicted net offers
mentioned restrictions versus 3.26% overall. Duplex, townhouse or
brownstone markers appeared in 21.48% of the 810 largest underestimates
versus 8.46% overall. Parlor or upper-duplex language occurred in 1.85%
versus 0.34%, and private lift language in 1.60% versus 0.35%. All of these
are already inputs. The fifth with the widest proportional predictive
intervals had 6.87% median error and only 75.55% coverage. The narrowest
fifth had 2.48% error and 82.54% coverage. The overall coverage figure
conceals this difference.

## Selection findings and planned balance check

The explicit comparison retained all 12,032 eligible 2024 apartments (3,481
explicit, 8,551 high no-fee), including the 10,694 without a comparable
2025 ad. The estimated return probabilities in the overlap population were
9.304% and 12.257% (difference −2.95 percentage points, neighborhood interval
−4.56 to −1.35). Conditional on returning, the estimated fractions with at
least 5% growth were 64.28% and 43.29%. Across *all* baseline units the
incidence of returning above that threshold differed by +0.68 points
(−0.73 to +2.08). Below it, incidence differed by −3.63 (−4.70 to −2.56).
The clipped log growth gap among returns was 3.24 points (1.96–4.53)
versus 0.62 with the broad definition, −0.48 in the explicit pre-period
check and 2.05 over two years. Uncapped and opening estimates in the
one-year explicit comparison were 3.33 and 3.07 log points. Adding the
baseline price as a predictor gave 3.03 for clipped net growth.

Under conditional mean independence of missing prices, all-return growth
differed by 2.55 log points. A differential of −2.86 log points between
missing and returning homes, split symmetrically across the two groups,
would remove that difference. With only clipping, the feasible log gap
runs from −39.65 to 39.99 points. In the 2026 comparison the all-return
interval includes zero. All four primary predictions held. The 2025
broad return gap of −1.90 points has a placebo of −1.81. This is a warning
that marketing groups have different propensities to reappear even
before the law.

Average absolute standardized covariate differences fell from 0.121
to 0.050 in the explicit overlap check. Sixteen still exceeded 0.10,
including the townhouse flag at 0.265. As a separate sensitivity test
fit a logistic propensity for direct overlap weights, with a small ridge
penalty, on baseline covariates without prices. Its score equations should
balance the measured means. Recalculate the return and mark ratios with
clustered uncertainty propagating this fitted score. Test the full cohort
and the subset with at least three distinct buildings per group in each
neighborhood, determined before looking at returns. Expect the largest
absolute weighted imbalance below 0.03, a 2025 explicit return gap below
−1 point, an interval containing zero for return with at least 5% growth
and a conditional price gap over 2 log points. Report if tighter support
changes that answer. This does not establish unobserved balance.

## Integrity checks and an unopened next-export test

The masked first day was recomputed after removing all current and future
prices and censoring unsettled historical prices. The combined model's two
log locations, two scales and change probability all reproduced exactly
for 839 ads. Event extraction in a reduced-memory scope matched the original
date, status and price hashes for all 2,722,210 ads. The recorded date agreed
with New York local time for all 5,665,503 price and 9,077,705 status entries.
The changed batching left the incumbent and timing tables exactly unchanged.
The first raw log amount and the pipeline opening price disagree in 1,377
out of 610,639 ads in 2024 through November 2026. The final raw gross and
the pipeline gross differ in 2,848. Keep the two constructions distinct.

The dataset catalog now ends at the December 12 10:54 UTC build. Six
consecutive mornings have posted fresh exports. If available within this
study, take the first subsequent complete export built on December 13 UTC
after 09:00. Score **only** previously absent IDs with a December 12
opening date in the three boroughs. Hold all history fixed at the
December 12 export, with the established release rules including no same-day
ads. Match stable unit identifiers through the old split units, assigning
unseen units new IDs. Use only physical columns and description flags for
the new ads. The unmodified combination, verified against the hashes frozen
in blend_fit.json, is primary. Write predictions before joining the price
labels. No deployment or additional collection is needed. Expect 3–5%
median opening error and 72–87% coverage of the central 80% interval.
Report the full sample, capture lag, changes to the source code version and
uncertainty. Even this overnight check still conditions on inclusion in a
price-filtered archive and on having an ad by the next morning.

## A separate test of intervals, before changing any scales

The original 80% bands were too conservative on apparently easy ads and
too narrow on the hardest. Preserve all original model artifacts and
published scores. Try a single optional calibration of the interval width
for buildings with history. Fit the 80th percentile of the log absolute
error divided by the corresponding side's predicted half width in log
price, using only a constant and log width. Use April, clip the slope to
±0.30 and the predicted width multiplier to 0.75–1.35. Keep the predicted
log median fixed. No correction for buildings without history. Test on
May–June using only settled outcomes and then report later-period
diagnostics as exploratory. Assess each target separately. Retain the
correction as an option only when it reduces the mean absolute departure
from 80% coverage over the five width bins and improves log score on the
development period. Expect at least a 0.5 point reduction in conditional
coverage error and an improvement of 0.001 nats for each target. Keep the
unchanged combination primary on the next export even if this succeeds.

## Balance sensitivity and conditional scale selection

Using the logistic overlap equations on the primary 12,032 units, the
largest absolute standardized gap fell to 0.00183. The return rate gap
became −4.08 points, the rate of returning with a 5% or larger increase
changed by −0.07 (−1.48 to +1.34) and net growth among observed returns
differed by 3.09 log points (1.76 to 4.43). With at least three buildings
per group in each area, 10,357 units in 65 areas remained. Corresponding
return rates were 8.98% and 12.95%. Returns with at least 5% growth were
5.64% and 5.65%. The gap among returns with less growth, including declines,
was −3.97 points (−5.27 to −2.67). Growth among returns still differed
by 3.07 log points. All four predictions held. Different sources of
identification consistently show differences in the set of observed ads.

The conditional width correction improved the log score on development
by 0.00200 nats for net and 0.00463 for openings on buildings with history.
Equal-frequency width-bin mean absolute coverage deviations fell by 0.99
and 1.42 percentage points, respectively. Both pass. Freeze the two
optional slope and intercept pairs in results/precision.json. Retain the
original combined model as primary and compare only as exploratory evidence
on the already seen dates. The next-export opening test will include the
unadjusted and optional widths, which have the same median.

## Conditional coverage results and a targeted measurement check

On the 79,099 July–November listings with recent building history, the
optional correction reduced average absolute coverage error across five
predicted-width groups from 2.32 to 1.28 percentage points on net prices
and from 2.89 to 0.92 on opening offers. Among 4,720 December openings
with building history the same error went from 2.24 to 1.63 points, but
overall coverage increased from 80.53% to 81.10%, moving away from its
target. These are reanalyses. Expose the option without changing medians,
the joint response, or the primary bands.

I read the descriptions of the nine largest high and low proportional
misses in the combined replay. Several actual asks far below predictions
had explicit income ceilings, housing lottery or program requirements.
A separate expensive group included an entire garden duplex, a furnished
branded residence, premium large spaces and a professional office. Generic
regulation language had 3.95% median error across 2,641 test listings and
a negative median bias. Treating that entire group as under-market would
be a mistake. Extract a separate marker for an explicit advertised income
ceiling or named affordable program using the first captured response. No
dollars or applicant characteristics enter it. An ordinary minimum income
multiple, receipt of a voucher or mention of rent stabilization alone
does not qualify. Record the frequency, and compare the original errors
on that flag and generic regulation language.

Test a small adjustment only on the specific marker, using January–April
2026 residuals against the unmodified combined fit. For each target estimate
a log-median offset and a scale ratio from the 10th and 90th percentiles
of residuals relative to the predicted log width. Shrink both toward
no correction with 30 pseudo-observations. Distinguish apartments with
previous ads when at least 40 flagged units in each group are available,
otherwise pool the groups. Only use net labels released before July.
Evaluate on May–June, flag counts permitting. Expect the marked group's
unadjusted overprediction rate below the 10th percentile to exceed 20%.
Expect at least a 2-point reduction in median percentage error and
improved log score. Make the extra output available only for targets
with at least 30 marked validation cases, better median error, higher
log score and coverage no further from 80%. Score the later period
descriptively because its misses motivated this check. This condition
predicts observed prices of a distinct type of offering. It cannot
identify eligibility, legal rent or the causal effect of regulation.

## Advertised ceiling development results

The narrower marker flagged 5,478 out of 2,722,210 ads. The general
regulation marker flagged 65,980, with 4,158 shared. In development 34.62%
of 78 released flagged net asks and 35.36% of 181 flagged opening asks
were below their forecast 10th percentile. For ordinary regulation mentions
without this marker the figures were 12.15% and 10.63%. The simple
adjustment improved coverage from 60.26% to 75.64% on net and 58.56%
to 76.24% on opening. Log score improved on both. The predicted 2-point
reduction in median error did not materialize. The net median error
worsened from 6.60% to 7.35%. The opening median error moved from 5.91%
to 5.77%, just passing the pre-specified gate. Freeze only the opening
alternative. Keep both original outputs primary.

## Results on the advertised program marker

Among the 538 marked July–November ads (0.66% of all ads), 66 were among the
810 most overestimated net asks. The original net band covered only 59.85%.
The alternate opening forecast improved coverage on marked units from
61.34% to 80.67% and median error from 6.17% to 5.71%. The 48 marked
December ads had 79.17% adjusted coverage versus 64.58%, though their median
error worsened slightly from 5.84% to 6.13%. The unselected net correction
would have improved coverage in the later replay. Do not reverse the choice.
No income or legal restriction can be verified from a text flag.

## Joining first-night decisions to later effective offers, before fitting

The dated path deliberately stops at first exit, while the pipeline reports
the latest offer including later edits, reposts and concessions. Of 68,753
eligible July–October ads, 62,306 have day-28 stopped gross equal to latest
gross. Only 55,125 have day-28 gross equal to the latest effective offer. The
final recorded net is always at or below gross here, and 8,014 have a
discount. The main question for a first-night intervention is how this
gap changes the comparison. These endpoint and weekly outcomes are already
examined. This is a new predictive question within the existing replay.

Keep the fitted weekly model fixed. Add one conditional endpoint model
with a discrete no-revision probability and a continuous magnitude
conditional on direction, followed by a nonnegative concession with a
separate mass at zero. Both condition on the same pre-marketing information,
the price signal and the weekly path. This is a statistical factorization
of the last archived observation. It does not assume concessions were first
decided at the end. Limit the log gross correction and log discount to
log(1.25), report clipping, and score against actual untrimmed net asks.
The simulated net can never exceed the corresponding gross.

Use settled path records from 2023 through November 2025, released by
January 2026. Calibrate on January–March 2026 ads released by May 1 and
measure development performance on eligible May ads released before July.
In fully forward simulations, hide all factual events and outcomes after
the first night. Compare the distribution of last net asks with treating
the weekly price at four weeks as final net, and with predicting the
first-night price unchanged. Use the same sample of up to 3,000 ads and
96 weekly paths per ad, plus independent endpoint shocks. Expect at least
5% lower mean fair CRPS in log dollars than the four-week-only method and
improved Brier score for unchanged net. Keep the endpoint option if both
scores improve in development. Lock the mechanism before July–October
scoring, then evaluate the same pair of predictions including active ads.
Test the simulated event frequencies and the inverse map on known paths.
Report these results separately from forecasts made before the initial ask.

For interventions, reuse all shocks. A zero response must leave the
percentage discount, relative gross changes and exits the same. Under
full response a 5% increase should survive partly as a smaller increase
in the latest net, with the net shift within one point of the stopped
gross shift. Decompose the average log difference into the initial price,
four weeks of revisions, the remaining gross difference and recorded
discounts. Give a sensitivity with each ad's discount fraction held fixed.
There is no basis to interpret predicted discounts as a tenant's contract.

## Freeze the first-night to latest-net observation law

There were 597,616 released training observations and 39,484 calibration
observations. On 3,000 sampled ads from 13,620 settled development paths,
the mean fair log-dollar CRPS decreased from 0.01639 at the stopped weekly
price to 0.01301 with the final observation law (20.6%). The corresponding
fair Brier score for an unchanged net offer fell from 0.18758 to 0.15742.
Both pass. Mean absolute dollar error of the median decreased from $89 to
$79. The simulated unchanged fraction was 65.64% vs 70.73% observed.
A median percentage error of zero is uninformative when over half the
offers stay at their first-night amount. Replaying inferred innovations
matched the capped final adjustments to within 1e−14 on all 13,620 paths.
Freeze the selected weights in rent_scm/results/endpoint_frozen.json.

## What the last recorded offer added

On the later 3,000-ad sample the fair log-price CRPS fell from 0.02710 for
no movement and 0.02161 for four weeks of movement to 0.01688 including
last gross revisions and reported discounts. The improvement over four weeks
was 21.9% (difference 0.00473, building interval 0.00353 to 0.00593).
The fair Brier score for unchanged net fell from 0.2212 to 0.1755. Mean
absolute error of the median was $132, $126 and $106 respectively. Simulated
concessions were too common (13.73% vs 11.17%) and unchanged prices too
rare (59.93% vs 63.17%). These are conditional on the first night. The
months have been seen before, including in the original price replay.

On 2,638 ads with initial overlap, raising the first-night price 5% with
full response raised the geometric mean stopped gross 4.56%, last gross
4.39% and effective ask 4.16%. The simulated mean dollar difference was
$192 with changing discounts, $202 with the original discount fraction,
and $230 with no behavioral response. These are alternative structural
assumptions. Reverse-time evidence precludes a causal elasticity claim.

The first inverse check encountered 15 path discrepancies. Reversing an
edit can leave its cumulative change on either side of zero at machine
precision. Passing the exact value recovered by the forward interpolation
to the *next* decision in the inverse calculation resolved the branch
mismatch without changing the fitted models or forward scoring. On 68,753
ads the revised check reconstructed all exits, all weekly capped prices to
within $1.1e−11 and both capped endpoint adjustments to within 1e−14.

## Measurement and prospective safeguards

Of 194,408 ads from 2022, 184,989 had substantial descriptions. Of 206,839
from 2023, 194,650 did. None had an archived capture before June 2025.
Earliest captures range from October 15 to November 30, 2026 for both
years. Classifying buildings by the year of the old ad does not rule out
retrospective text edits. The fee comparison remains a proxy design.

Rehearsing the next-export procedure on December 11 found 384 opening IDs
previously absent. All 145 nonprice measurements matched the full panel
and both side tables, with the same prior ID for all 217 known apartments.
Unseen units get new codes above the old maximum. Save the exact history
and prediction-spec digests in rent_scm/results/arrival_plan.json now.

## Narrow calendar check with one fixed risk set

The earlier rolling chart revealed jumps on June 10 and 11. Those dates
were chosen **after** seeing that chart. To test whether contemporaneous
entry and exit drive that pattern, start on the preceding Wednesday (June
4, midnight). Follow all eligible ads including those gone by June 10.
Compare the last positive gross price before June 10 with the one before
June 12, freezing at first exit. Use the original six-way neighborhood ×
bedroom overlap across years, comparing the 2025 gap with the average of
the same weekdays 52 weeks earlier and later. Include the uncapped price
ratio, an exit measure and the two one-day contributions. Try the same
calculation every week for 22 weeks on either side. Use one set of random
signs per neighborhood across all 45 dates to check the simultaneous band.
This is a descriptive check. It cannot account for searching for a time
window, for reverse edits to historical text or for shocks shared by the
whole city.

Expect the capped two-day explicit contrast to exceed 0.5 log points,
to be the largest absolute value over those 45 dates, and to exceed the
broader definition. Expect increases between 4% and 20% to account for
over half its size. Count the narrower 7–10% increases separately. Show
the broad contrast even if the calendar pattern disappears. Use log
contributions with a common denominator, retaining early exits as zeros.
Check whether any single neighborhood or repeated high-frequency edits
in historical ads drive the finding. Fix the latter screen at fewer than
a quarter of the building's 2022–23 descriptions having over four prices.

## The two-day change and its competing exits

All four predictions held. Of 2,510 ads in 33 matched neighborhoods across
three years, 2025 contributed 229 explicit and 626 frequent-no-fee ads.
Capped June 10–11 gross growth differed by 1.106 log points (1.11%).
The neighborhood interval was [0.702, 1.511] log points. Using 9,999
random sign draws shared across dates gave a simultaneous interval
[0.558, 1.655] for the 45 weekly contrasts. The next largest absolute
estimate was 0.384. The broad definition (12,474 matched ads) also ranked
first of 45, at 0.528 log points [0.163, 0.893] simultaneously. No date
randomization is assumed. The earlier rolling chart prompted the choice
of the two-day window. These bands do not account for that choice.

Untrimmed, the explicit result was 1.144 log points, split 0.396 Tuesday
and 0.748 Wednesday. The capped comparison with 2024 alone was 0.921.
Deleting one neighborhood at a time left 0.995 to 1.177. Lower frequency
buildings alone gave 1.181. Increases of 4–20% contributed 0.824 log
points (74.5%). Such raises were 9.90 percentage points more frequent
after differencing both years and groups. Raises of 7–10% alone were
5.85 points more frequent. The differential exit rate during the two days
was +20.46 points (12.14 to 28.79).

## Before disaggregating exits

The interpretation of that last number depends on the exit status. Keep
the June 4 groups, support and weights. Check the first exit on Tuesday
or Wednesday. Separate a contract or rented label, a removal or unavailable
label, a temporary withdrawal or review, and residual status. Expect over
half the extra exits to be removals, temporary withdrawals or review.
Do not infer a lease from any status. Measure a subsequent active status
on the **same ad** by the end of Wednesday and by seven and 28 more days.
Check whether the excess ever exiting exceeds the excess absent at those
horizons. Expect at least a 5 percentage point reduction at seven days.

At each horizon price live ads at the last active observation, allowing a
return. Use a fixed denominator. Compare the probability of being active
with a gross price 4–20% above the start of Tuesday, as well as the
remaining levels. Keep exits before Tuesday out of the running via a
separate state that preserves their weight. Check the same stable apartment
and layout for an active replacement ad when the original is gone. Expect
a positive difference for moderate increases still visible Wednesday night
and at one week. Do not infer the rent of a missing offer. Show whether
the assumptions about the two comparison years matter.

## Live offers and competing outcomes

The six groups and all price and departure contrasts reproduced. The extra
20.46 points of exits split into 10.55 points of removed or unavailable
labels, 7.28 points of temporary withdrawals, and 2.63 points of contract
or rented labels (the last interval spans −3.43 to 8.68). Review and
other statuses contributed zero. A week later the difference in *having
left during the two days and still being absent* was 17.53 points.
Reactivation undid 2.93 points at that horizon, short of five. An extra
5.25 points had ever reactivated but some had left again. Of the other
ads, 19.24 points fewer had newly gone missing. Across both sets, extra
absence since Tuesday was −1.71 points (−12.98 to 9.57). Exits were
concentrated in time. An apparent normalization does not mean a wave of
returns.

For the full fixed sample the difference in still being active at a price
4–20% higher than before Tuesday was +9.57 points Wednesday night, +8.21
a week later (3.13 to 13.29), and −0.17 after four weeks (−1.30 to 0.96).
Allow later matching ads and those figures are +9.57, +8.90 and −0.17.
Using only 2024 as the control year yields +9.16, +8.20 and −0.67 on
the same listing. The broad exposure check gives +4.52, +3.92 and +1.94.
Offers at the three horizons need not be the same. Reasons for exit
remain unverified and there is no measure of signed rent.

## Limits on attributing individual moves

Apply a structural check to the measured distributions. For each outcome,
in the absence of a differential shock assume the exposed group's 2025
level would equal the frequent-no-fee group's 2025 level plus the mean
exposure gap in 2024 and 2026. Measure what fraction of the shift can be
attributed to the shock, starting with zero through the whole contrast.
This is a sensitivity over aggregates with the observed overlap weights.
No identified share and no unaffected group are available. Include the
2024-only variant. Keep state probabilities jointly feasible without
clipping negative probabilities. In particular, the detailed first-exit
categories already appear inconsistent with an exact additive model for
removals. Record infeasible specifications.

Check what the marginals can say about the same listings in paired worlds.
Use mutually exclusive early withdrawal, subsequent absence, active 4–20%
increase and other active states. At the three horizons separately, bound
newly visible 4–20% raises, newly absent listings and the share whose
state must differ using all couplings. Show the sensitivity to requiring
minimal switching versus allowing all cross-world reallocations. Expect
minimal newly visible raises at one week above five percentage points
under full attribution for the explicit group, with no strictly positive
lower bound at four weeks. These are plug-in logical bounds, separate
from the existing sampling intervals. Do not link snapshots into a
single path without joint probabilities.

## Coarsened regimes and identification

In the matched 2025 explicit group, 8.72% were still active a week after
June 11 at a price 4–20% above June 10's starting price. Under full
attribution of each state gap, 0.51% would have been in that state in
the other regime. Across all ways of pairing outcomes with these
marginals, 8.21–8.72% would newly enter that state. The range for going
from *another live offer* to this state is 0–8.72%. Entry from absence
alone is logically sufficient. This discrepancy persists with the earlier
control year alone. No explicit ad in the matched 2025 cohort was in this
state at 28 days. The same conclusions follow from linear programming on
the four by four joint probability table. The shock here includes any
anticipation after June 4. Earlier exits can differ across regimes.

Full attribution of the detailed status differences implies a negative
removal probability (−0.65%) and is therefore infeasible. The maximum
permissible fraction is 93.9% on those point estimates. The four-week
broad state distribution also fails (maximum 90.1% for the original
ad). These are specification warnings subject to sampling noise. The
code rejects impossible scenarios. It never redistributes negative mass
to force agreement. The bounds on each contrast are separate. The
maximal agreement pairing is only one possible shared-shock model.

## Join the opening decision to the later trajectory

The two original structural objects start at different times. Of 70,937
July–October openings, 68,753 had a usable active first-night price and
67,323 of those equaled the opening ask. It is unsafe to assume either
that every ad reaches midnight or that the amount never changes that
day. The following experiment keeps all earlier weights and the locked
December 12 forecast untouched. The new calculations are a follow-up
on known evaluation months.

Use the historical out-of-time pressure reference (trained before 2023)
to fit a first-day mechanism for the probability of reaching that night's
active risk set. Conditional on that draw, model direction and size of
the log movement to the first-night price. For ads outside the risk set
use the recorded gross endpoint for that movement instead, and model
the discount directly. Use only lagged information, static measurements,
the original opening relative to the historical reference and modeled
ancestors in these equations. Cap movement magnitudes at log(1.25) and
use continuous ranks within the existing bins. For an active first night
feed the simulated price to the frozen weekly and final-offer mechanisms.
No imputed weekly prices for the other branch. Training starts Jan 2023
and ends with November 2025. Ineligible endpoint labels must have been
released before January 2026. Use Jan–Mar 2026 for calibration (release
by May) and May 1–26 as development. Later outcomes in development must
be released before July. No test labels in these choices.

Compare predictions for the latest net ask under two information sets.
First, supply the actual opening only, withholding even first-night status
and price. Compare with the opening held fixed and the original static
joint law conditioned on this same opening. Then draw the opening from
the frozen combination and propagate all uncertainty, comparing with the
original static joint law on common draws. Use 3,000 randomly sampled
ads and 96 paths each in each period. Evaluate fair CRPS in log dollars,
fair Brier score for no movement from the opening, mean absolute error of
the median and coverage including point masses. Use building-clustered
paired differences. Check first-night probabilities on all eligible dates.
Expect the modeled survival fraction within one percentage point and a
reduction of at least 5% in conditional CRPS over the static joint law.
Select the new law for the conditional prediction only if it improves
both conditional proper scores on development. Expect less gain, possibly
a loss, without observing the opening. Retain the previous unconditional
recommendation unless both proper scores also improve in development.
Lock before July–October testing on all ads, including those that left
before the first night or are still active.

Compare natural vs imposed 5% opening shifts using common shocks and the
same range of signal sensitivities. At zero every relative adjustment,
status and discount must stay fixed. At full signal I expect mean net
to increase less than 5% and more than 3%. Separate opening-to-first-day
changes from subsequent revisions. Verify posterior rank replay on both
branches, including ads that never reached the weekly risk set. As in
the preceding intervention no credible instrument identifies the price
signal response.

## Freeze the first-day branch

Entry used all 619,390 openings in the training dates. Gross movements
used 603,033 active first nights and 16,312 released direct observations.
Entry calibration used 44,714 Jan–Mar ads. On all 16,461 development
openings, 97.14% reached the weekly risk set vs 96.94% estimated. The
inverse recovered 14,063 released paths, including 443 direct, with
maximum capped net error below $4e−11.

With only the opening exposed in the 3,000-ad sample, the mean fair
log-price CRPS was 0.02056 holding the opening unchanged, 0.01578 with
the static joint distribution and 0.01390 with the dynamic path (11.9%
better than static). Fair Brier for no change dropped from 0.17644 to
0.16745 and mean absolute error of the median from $88 to $78. Both
proper scores pass. Before seeing the opening the dynamic scores
were 0.03972 and 0.17038, both worse than the static 0.03966 and 0.16479.
Keep the combined static prediction before the opening and use the
dynamic observation law once the opening is known. Retain both objects
for structural simulations. With full response a 5% higher opening gave
a 4.26% increase in the geometric mean latest net in the support subset.
Lock the weights in rent_scm/results/chain_frozen.json before replay.

## Opening-to-final replay and exact probability audit

Among 70,937 July–October ads, 96.92% made the active first-night group,
versus a modeled 97.16%. Of these, 1,430 had already changed their first
ask. All 70,937 capped records reconstructed to within $4.4e−11, including
2,184 direct observations. In a sample of 3,000, conditional log-price CRPS
was 0.02756 for no change, 0.02006 under the previous model and 0.01783
for the full path. The latter difference is 11.1% (0.00223, paired building
interval 0.00163–0.00283). The fair Brier improvement was 0.00616
(0.00102–0.01130). Mean absolute errors were $139, $131 and $115.
The 80% dynamic interval included 87.27%, partly because the distribution
has a large atom at the opening. It predicted 58.91% would stay at the
opening against 63.33% observed. Before seeing the opening, the dynamic
law did not improve either score, as anticipated.

On the 2,643 supported ads, a 5% increase at the opening and full behavioral
response gave a $192 mean increase in the latest net ask (4.13% for the
geometric mean). Half response gave $212. No behavioral response gives
$231. The corresponding full-response probability of entering at the first
midnight and then exiting within four weeks fell by 2.98 percentage points.

Before any further calibration, integrate the probability of an unchanged
effective ask conditional on the opening. With continuous nonzero movement
sizes the model gives zero probability to an exact reversal. Sum the zero-
change probability across the direct branch, four first exit weeks and
no exit. Compare this calculation to the stored Monte Carlo forecast and
the data for all 70,937 ads. Separate the gaps at first night, four weeks,
gross endpoint and final discount, and count actual reversals separately.
Expect all-date stay probability to be underestimated by 2–6 points, the
mean in the recorded sample to agree with the simulation within 0.5
points, and actual reversals to account for less than half the miss. Check
by month, borough, opening premium and prior history. The opening is
known here. Do not change the selected pre-opening predictor.

## Exact unchanged probabilities and a separate calibration

The exact unchanged probability in the simulation sample averaged 58.884%,
versus 58.912% simulated. For all 70,937 ads the prediction was 58.88% and
the observed rate 62.19%, a shortfall of 3.31 points (2.72 to 3.90).
Before weekly movements the difference in the share with no change was
0.04 points. After those movements it was 2.11 points. After remaining
gross revisions it fell to 1.41. After concessions it rose to 2.78, with
375 returns to the exact starting amount adding another 0.53. The total
shortfall was 4.67 points in Brooklyn, 2.10 in Manhattan and 2.99 in
Queens. It was positive in every opening premium fifth and every month.
All predictions held. The unadjusted dynamic Brier score was 0.18105,
better than both the conditional static law (0.18985) and the
unconditional prediction (0.18295).

Try an alternative probability for the unchanged event **after seeing the
opening**. Hold the structural and unconditional models fixed. On March
and April 2026 released observations fit a logistic stacking regression
of the unchanged indicator on the exact dynamic log odds, the original
pre-opening model's raw unchanged log odds (no April label calibration),
the difference between actual opening and the combined log location
divided by predicted scale, and its absolute value. Clip the standardized
difference to ±5 and the log odds to ±6, with weak L2 regularization.
Compare one change at a time with intercept-only recalibration, then
adding prior log odds, then the signed and absolute surprise. Use only
observations released before May 27 to estimate the recalibration. On
May 1–26 ads released before July 1 require both improved Brier and
improved log score over the original dynamic law for each extension.
Choose the best passing log score. Expect the two-log-odds model to
survive and at least a 0.002 improvement in Brier and 0.005 in log
score over the original on July–October. Shorter release windows can
produce overoptimistic persistence. Keep forecasts and effects clearly
separate. Once locked, check November 1–12 openings separately. These
are new dates for the trajectory model but were used for the earlier
unconditional price test and may still be active.

## Fixed-day serving state

Build an independent index from the pre-December 12 history, without
including even those 15 December 12 ads already in the earlier snapshot.
Carry forward rolling summaries and the two latent state distributions
per key. Store the previous 730-day neighbor pool with centered amounts,
censoring net information at the start of the month. Test exact forecasts
against the existing as-of-day replay, and again against the reserved
incoming masked batch after its forecast seal. Predict all five core
outputs within 2e−6, including for new apartment IDs, using the frozen
combined model. This is a way to execute the same structural model.
It cannot advance the market to another date without a new index.

## Numerical audit before any overnight observation

The synthetic lookup and the 10,378-row local rehearsal matched all 63
forecast and context outputs. With the full archival index, the five
price outputs matched exactly for all 15 December 12 IDs already present.
A stricter independent comparison of 4,114,346 July–October context values
found 54 differences larger than 2e−6, all in the historical reference
used to calculate price pressure (at most 0.001277 log dollars). Differences
in building and layout dispersion were at most 3.73e−9. Many disagreements
were near a tree split at zero. Appending synthetic rows to query a fixed
day changed the floating point error of the cumulative sums of squares
in earlier groups. This is a numerical violation of strict prefix
invariance even though the algebra cancels all unrelated observations.

Replace the single cumulative sum with a separate double-precision sum
inside every group. Use that arithmetic both in the fast index and in
the masked batch, before the December 13 snapshot exists. Keep the
opening and trajectory weights, coefficients, exposure definitions,
historical source digests and selection rules frozen. Compare padded
and unpadded states and original vs revised frozen pricing outputs on
all July–December openings. Store the previously computed results as
measured, never silently replace them. Expect exact invariance to
unrelated dummy prices, fewer than 2% of replay ads with any core
price prediction differing by more than 2e−6, a maximum absolute log
location difference below 0.015 and overall median percentage errors
within 0.01 percentage points. Compare all saved context columns and
check the fast index against the revised arithmetic. Make the later
single-day test compare two executions of the same new arithmetic.

## Numerical results and training windows for the stay event

Two full computations with and without extra query rows agree exactly
for all 9,446,286 static feature values on 162,867 ads. All 63
predictions and features also matched at the 15 fixed-day ads. The
85,912 July through December predictions vs the original had 93 rows
(0.108%) differing by over 2e−6 on one or more of the five outputs.
The largest location differences were 0.0015674 (opening) and 0.0008002
(net). Median absolute percentage error and 80% interval coverage
were unchanged for both July–November outcomes and December openings.
All 839 July 1 predictions still agree. The earlier model and headline
statistics remain archived. These comparisons passed every threshold.

The conditional probability recalibration specified above now uses
the groupwise chronology and the same frozen weights. Some March
and April ads helped set the temperature and intercept corrections of
the component laws. March openings also helped train the opening scale.
The new stack fits to those months. May ads used only for validation
are absent from both layers of fitting. Keep the main March–April rule
as recorded. For a check on censoring, repeat the procedure using only
outcomes released by April 30. Expect this check to overestimate staying
unchanged relative to the longer window by at least half a point, since
short histories give fewer opportunities to change. Report this check
separately. It will not determine which model to use.

## Stay probability selection before later dates

30,365 released March–April ads and 14,063 May validation ads. The
predicted rate went from 64.74% to 67.24% with an intercept change,
67.58% with the two log odds, then 67.58% after adding the signed
and absolute opening surprise. The May rate was 70.08%. Brier scores
fell from 0.16506 to 0.16286, 0.16082 and 0.16060. Mean log score rose
from −0.50560 to −0.49980, −0.49430 and −0.49356. Each addition passed.
The two-log-odds model survived, with an additional small improvement
from surprise. Removing the later releases left 19,606 training ads,
also selected surprise and predicted 69.10% in May, 1.52 points more
as expected. Keep both sets of coefficients in stay_fit.json. Use the
longer window as specified. Expect the shorter window to overpredict
by over one point in July–October. Test them on all the later openings
specified above. Score unchanged vs changed, regardless of intervening
movements, including active ads at the archive date.

## Recalibrated no-change probabilities on later dates

For July through October the selected recalibration increased the predicted
stay probability from 58.88% to 62.28%, versus 62.19% observed in 70,937
ads. Brier fell 0.00296 (0.00216 to 0.00377) and the log score rose
0.00765 (0.00565 to 0.00965). It missed low by 1.64 points in Brooklyn
and high by 1.73 in Manhattan, so the small overall gap masks spatial
variation. The shorter window predicted 63.90%, 1.71 points too high.
All three predictions held. On November 1–12, 4,834 ads including 1,221
still open, predictive scores were similar to the original dynamic model.
The proposed probability of 62.38% exceeded 59.70% observed and was too
high by 5.72 points in Manhattan. Keep this as a forecast after opening.
Changing the atom does not by itself show that the whole distribution
improves or that the response to an intervention should change.

## Stochastic interventions on the pricing decision

The reverse-time check showed that a fitted relationship between price
gaps and later cuts can reflect strategy. Add a separate, retrospective
counterfactual analysis of July through October. Work with the same
70,937 openings. The two policies multiply by two or divide by two
the odds of opening above the frozen pre-listing conditional median.
When choosing a side of the median, draw from the observed conditional
distribution of openings on that side. This avoids extrapolating from
a precise $3,500 ask to an unsupported $3,675 ask and preserves rounding.
The policies do not intervene on listing eligibility, property attributes,
other ads or information carried to later dates. Use the revised history
for both. These are different policies from a 5% price shift.

Estimate both policy means, their difference, and the ratio of net and
opening log differences. Split by whole buildings, five folds. Estimate
conditional high probabilities and arm means with fixed small boosted
trees, no tuning on these data. Correct for learning the propensity
in the policy as well as in the adjustment. For multiplier d the
conditional density ratio for observed side Z is d^Z / (1+(d−1)p).
With m the conditional policy outcome mean, use m + ratio (Y − m).
Report this estimate, the direct weighted alternative, plug-in means,
building and neighborhood uncertainty and balance diagnostics. Use
the log opening relative to the pre-listing median, log gross revision
and log net/gross so their sum is the effect on log net. Include
first-night admission, concessions, and first-night admission plus exit
by four weeks. Condition on the natural listing measurements, location,
calendar, and frozen price and history predictions. Check sparser inputs,
grouping folds by area and a longer follow-up subset (July–September). Keep 2026
December out. No part of the retrospective fit generates a forecast.

Expect 2.5–5.5% higher opening prices comparing high to low, 65–95% of
the log contrast passed into net, less frequent early exits and more
concessions under the high policy. Reestimate among stable-layout repeats
with known prior released outcomes in the preceding five years. Check the
effect on *past* outcomes held out from the adjustment, specifically the
previous log net/open difference and listing duration, both of which must
be unaffected by today's price. Then add them as controls. Expect at
least one apparent nonzero effect as evidence against exchangeability.
Record sensitivity to average high-minus-low log net differences attributable
to hidden quality, including 0.02 and 0.05. Expect 0.02 to change the
estimated policy contrast by at least 0.5 log points. Include a simulated
data check with known potential outcomes. A tight sampling interval cannot
identify the causal effect when those checks fail.

Method reference for incremental odds and the influence function is
[Kennedy (2019)](https://arxiv.org/abs/1704.00211).

The main controls include the full static
context, forecast summaries and nonmonetary measurements. On the repeat
diagnostic remove the explicit last-apartment edit, apartment adjustment
state and its sum, then add both prior outcomes directly in the sensitivity
fit. The frozen median still uses historical prices. Its high/low rule
is fixed for every specification. This makes the previous log revision
a residual balance check, since it partly feeds the benchmark itself.
Duration is the stronger test, as duration is absent from the forecast.
Use log(1 + days) for that outcome. Previous means the latest earlier
opening by day and ID with stable layout, end+7 strictly before the
current day, same unit and building, within 1,826 days. Require the
same beds and baths and less than 0.10 log area difference where both
are observed. Use 97.5% pointwise intervals for the pair of diagnostics.

## Incremental pricing results and test of the whole conditional law

On 70,937 ads in 22,647 buildings and 184 neighborhoods the higher
policy moved the estimated share above the benchmark from 35.25% to
68.24%. It increased log openings by 0.03512, net by 0.02903 (0.02771
to 0.03035 clustered by neighborhood). Changes in advertised gross
revisions and discounts contributed −0.00459 and −0.00150. Concessions
increased 1.33 points and reaching a valid first night then exiting by
day 28 fell 1.66 points. High probabilities in held-out buildings ranged
from 0.363 to 0.713. The largest absolute standardized mean difference
between the weighted policies was 0.0093. The uncorrected weighted
net contrast was 0.02888 and the regression-only estimate 0.02927.

The ratio of policy differences in log net and opening was 0.827
(0.804 to 0.849). With 14 controls it was 0.816. Holding out entire
neighborhoods rather than buildings gave 0.826. Keeping July–September
in the main analysis gave 0.827. On stable repeats the ratio was 0.796,
little changed at 0.796 including previous revision and duration. But
the high policy was associated with −0.01648 in log(1 + previous days)
(−0.02495 to −0.00800 with the two-check correction). For the earlier
revision the estimate was −0.000013 (−0.000475 to +0.000449). The
earlier-duration result suggests residual differences in demand or
strategy, and may also reflect error in the adjustment. The observed
prior duration is causally upstream of the new ad. This is evidence
against taking the conditional contrast as an established response.

The policy price differences and directional predictions held. Two log
points of unexplained net quality difference between high and low
openings take the ratio to 0.639, five to 0.357. A difference of 0.0880
in log net erases the whole estimate. The order of magnitude resembles
the response simulation but the policies have different assignments.
Do not calibrate the simulation sensitivity to the observational ratio.

## Forecast after opening, distribution test

Compare two full predictive distributions after the opening becomes
known. Keep exactly the same conditional revision size and direction
law given that the opening and net differ. Change only the probability
of no change, replacing the exact integrated dynamic probability by
the locked stay forecast. Draw 48 changed outcomes per ad with rejection
sampling. Integrate the probability of no change analytically, including
its contribution to the fair CRPS and its interaction with the changed
distribution. This removes the simulated count of unchanged events as a
source of forecast noise. Confirm against a brute-force mixture on toy
data. The limits of the structural movement laws remain in place.
Compare the distributions on 3,000 May development ads drawn with the
chain seed 51103 from the released validation sample. Use the modification
for forecasts only if the new law improves both stay Brier and log CRPS.
Expect at least 0.5% lower log CRPS in May. Then check the same 3,000
July–October openings as the first-day comparison, plus all 4,834 November
1–12 ads. Expect a smaller improvement on the former and some deterioration
on the latter. Quantify uncertainty in paired score differences. Do not
change the counterfactual response law or pre-opening prediction based
on this test.

## Distribution selection

On the 3,000 May development ads, 659,794 proposed paths supplied 144,000
changed draws. Integrating the original and revised stay probabilities
against those same draws gave log CRPS 0.013952 and 0.013767. The
improvement was 1.33% (paired difference 0.000185, building interval
0.000067 to 0.000304). Brier fell from 0.16752 to 0.16345. No improvement
was evident for absolute dollar error ($78.54 vs $78.75). Both selection
criteria and the 0.5% CRPS prediction held. Lock the calibrated alternative
for conditional forecasts. The two counterfactual worlds continue to
use the original structural path law. Report any deterioration in later
months relative to the original.

## Conditional distribution results

The paired July–October probability change moved the log CRPS from
0.017800 to 0.017657, a further 0.80% improvement (difference 0.000143,
building interval 0.000005 to 0.000280). Brier fell by 0.00256 and
absolute error fell $2.02 to $113.58. Inclusive 80% central coverage
was 86.97%, with median width $268. The distribution has a large mass
at the opening, so central quantiles do not generally attain exactly
80% even if calibrated. For the first 12 days in November, log CRPS
was 0.019587 and 0.019528, respectively. The difference, $0.09
reduction in absolute error, and Brier changes were indistinguishable
from zero. The small predicted deterioration did not appear. This
evidence does not address how large concessions or active ads will
resolve later.

## New mechanism test before measuring any rate matches

New York's published one-year guidelines offer a moving price target independent
of the archive. The relevant [order index](https://rentguidelinesboard.cityofnewyork.us/rent-guidelines/apartment-loft-orders-explanatory-statements/)
and [vacancy guidance](https://rentguidelinesboard.cityofnewyork.us/rent-guidelines/vacancy-leases/)
make clear why these are imperfect proxies. The schedule applies to qualifying
leases by commencement date and to a legal base subject to other adjustments.
An ad is neither a lease nor a registration. Its start and the previous posted
gross ask are the available proxies. Test for price setting near the formula.
Do not infer any apartment's legal status, maximum rent or compliance.

The one-year rates in orders 54–58, starting each October 1 in 2022–26,
are 3.25%, 3%, 2.75%, 3% and 0%. I inspected annual price rounding and
general regulation counts before this plan. No matches to the formula were
calculated. Use consecutive ads for the same split unit and building, stable
beds and baths, under 0.10 log square footage difference where both provided.
Require earlier gross of at least $1,200, end plus seven days before the new
ad, and openings 305–425 days apart. Define a match as a new opening within
$1.10 of the earlier gross times one plus a rate. This permits dollar rounding
at both ends and leaves the three positive comparison windows disjoint.
Primary marker is affirmative rent stabilization language in the prior ad’s
earliest available description, excluding explicit negations and income
ceiling program mentions. Compare to substantial prior descriptions with
neither a regulation flag nor an income program flag. No current description
for group assignment. Earlier descriptions are archived retrospectively.
Check text-free groups based on whether the earlier gross is a multiple of
five, and report how often the marker was captured before the new ad.

1. For each December through June of orders 54–56, calculate the hit rate
   at the applicable one-year rate minus the mean hit rate at the other
   two. Average equally across years to cancel any stable tendency to round
   to a particular percentage. Contrast the two groups and report each
   rate-by-year cell. I expect positive selection of the correct rate in
   the marked group every year and an excess over controls of at least five
   percentage points. Repeat using latest gross and net outcomes and the
   previous opening as an alternative anchor. Compare 2016–18 using the
   same fictitious sequence as a placebo. Report the ordering of actual
   rates among all six possible permutations, as a descriptive check.
2. Check the move back to 3% on fresh formula dates under order 57. Compare
   Dec–June of 2025–26 against 2024–25, for the share at 3% minus the share
   at 2.75%. Divide the change by two, so a perfect switch counts once.
   Difference this change against the unmarked controls. Expect at least
   five points.
3. Check the move to zero on Oct–Nov ads under order 58 against the same
   months under 57. Use the same contrast of shares at 0% and 3%. Expect
   a positive difference of at least five points and slower growth in
   latest net asks for the marked group relative to controls. Repeat on
   June–July in each calendar year to check false timing. Compare earlier
   price grid groups. Show denominators and cluster by building and area.
   Expect large uncertainty with only two months. These are retrospective
   calendar checks, not future observations. An unchanged price is common
   even without any rule. No causal inference on market levels follows from
   a price spike alone. Keep the prospective test and its weights unchanged.

## Guideline test results

The 2022–24 rotations used 32,599 pairs. Among 735 with an earlier
stabilization marker, 125 matched the correct rate within $1.10 versus
nine total matches to either other rate. The three year-specific scores
were 13.01, 16.53 and 19.03 points. With equal years this is 16.19
points vs 1.80 unmarked. Excess 14.40 points (9.90 to 18.90 by area,
10.97 to 17.82 by building). The true order ranked first of six with
next highest 1.46 points. Excess was 13.37 for last gross, 12.78 for
last net and 15.40 anchoring openings on earlier openings. The 2016–18
placebo gave −0.36 points (−2.62 to 1.89). Using only an earlier gross
off the $5 grid instead of any text gave 9.01 points, vs −0.23 on the
placebo. **None** of the 735 earlier descriptions was already archived
at the later opening, making the separate price-only result essential.

Returning to 3% from 2.75% gave a differential half-switch of 17.50
points (11.72 to 23.28). Comparing October–November 2026 with those
months in 2025, the shift from 3% to no change gave 9.28 points
(4.42 to 14.14). Only 58 tagged ads contributed in the last two
months. Zero matches rose from 2 of 66 to 9 of 58 and 3% matches
fell from 7 to zero. In June–July the score moved the other way
(−8.31 points), so this is not a clean level trend experiment. The
marked differential in net growth was −0.78 log points (−3.47 to
+1.91) and for the price grid groups it was +3.21 points. All main
directional predictions held, but the price bunching is much clearer
than any average rent effect. The ad's timing, underlying legal rent,
renewal history and actual stabilization status remain unknown.

## A formula component in the generative model

Use one additional latent pricing rule conditional on the one-year
pair screen. It sets opening and latest net equal to the previous gross
amount plus the scheduled one-year increment, with independent dollar
rounding at both observations. Use the previous gross plus a uniform
centering error in (−0.5,0.5), multiply and round to the nearest dollar.
With the remaining probability draw the original calibrated pair.
Only the rule component responds to the rate. This is a structural
restriction. It allows changing the schedule and holding owner type
and price shocks fixed. Do not interpret an estimated mixture weight as
a probability of legal coverage. No rate choice for a specific household
or advice on compliance is supported.

Estimate the rule share from the joint event (opening hits and latest
net equals opening) minus the average at the two other positive rates,
truncated to a probability. Use the three Dec–June cohorts of 2022–24
and only releases by the end of September 2025. Start with a constant
probability for eligible ads. Split by the earlier $5 grid, then earlier
marker, then add a building estimate shrinking to that group. Pool rare
cells towards their parent by 40 ads, buildings within cells by 8.
Compare all to zero. Check an unconditional 3% alternative using the
same weight as the chosen rule. The positive rate is assigned by the
opening date. From October 2026 the candidate rate is zero. Treat ads
near a date boundary as a stress test. All are optional variants, with
no change to the reserved forecast.

Validate on May–June 2026 for eligible ads, with releases before July
for net. Use log probability of the observed nearest dollar, under the
same bins for both forecasts. Also report median absolute percentage
error, central coverage and probability of an unchanged pair. Choose
the best net log score among candidates with nonnegative gains on both
targets. Expect a rule to improve net log score by >0.025 nats per
eligible ad with little change to the median. Expect a building
component to improve on a global rule. If selected, freeze before
comparing to July–September and October–November of 2026. These periods
were already examined for pricing errors and the fall formula test,
so this is a comparison of alternative mechanisms on the same archive.
Expect gains to be smaller in July–September, particularly September,
as the lease start can be in the next period. Expect a larger score
than a constant 3% rule in October–November. Check the return to 3%
under order 57 on the existing calendar evidence. Test the rate simulator
against analytical rounding and under zero attribution. Report a range
from no attribution to full response, leaving underlying market prices,
entry, other regulations and earlier contracts fixed.

## Formula selection

34,063 released training pairs. Latest release September 29, 2025.
Validation included 5,018 openings and 2,636 settled net offers. In
nats per eligible net ask, the gain was 0.02524 for a constant 1.67%
mixture, 0.03794 using previous rounding, 0.04109 adding the prior
description marker and 0.05149 with building-specific pooling. This
final version gained 0.05190 on openings. Its average rule weight was
1.44%. Median net error fell from 2.966% to 2.911% and 80% coverage
rose from 84.60% to 84.83%. Both predictions held. Lock the building
specification and the digest of one_year.json in rule_fit.json.

## One-year price rule test and a competing explanation

Among 7,782 July–November annual repeats, log probability in one-dollar
bins rose by 0.0667 for openings (0.0502 to 0.0832 clustered by building),
0.0600 for net (0.0450 to 0.0750). Net MdAPE was 3.162% vs 3.111%,
coverage 82.55% vs 82.83%. Unchanged-price Brier edged up 0.00006.
The net score gain was 0.0342 in July–August and −0.0050 in September.
In October–November it rose 0.2111 versus no rule and 0.2303 versus
a persistent 3% rule. Both stated predictions held. The very large
fall gain includes price persistence which a continuous baseline can
barely represent. It is not a measure of an effect of the freeze.

## A measurement model for the actual dollar amount

The observed asking price is an integer in this export. In 2026 59%
of openings were multiples of $50. A log-dollar density by itself
cannot put the corresponding probability on an exact value. Test a
recording stage on the frozen joint model. Use the same nearest-dollar
probability for all benchmarks. Each listing draws a price grid, possibly
offset below a round number, and rounds both desired prices to that grid.
Allow exact dollars, multiples of 5, 10, 20, 25, 50, 100, 250, 500 and
1,000, and endings near round numbers. Use a proper normalized law,
including the low-price boundary. If nominal rounding changes the
unchanged-price share, measure the drift. No price from the ad may
enter its own grid prediction.

Fit weights by maximizing a regularized sum of log probabilities of
observed one-dollar bins for openings and released net offers. Use
March and April 2026, with releases by the end of May 26. These are
also calibration months for parts of the original model. Try global
weights and then allow grouping by the previous unit price grid and
borough. For this and the persistence measure, require the most recent
prior opening to have a stable layout, same building, within four years,
closed plus seven days before the subject. Separately mix in the option
to copy that prior nominal gross price at both times, learned from the
same training months. Condition persistence probabilities on time since
that ad and the distance of that price from the predicted opening median.
Use this ordinary persistence mechanism as a stronger benchmark for the
formula rule. Do not retrain the rule itself. Check the same rate on all
dates as a counterfactual test of the time change.

Choose sequentially in May and June, using only net releases before July.
Retain an extension only if its mean one-dollar log probabilities improve
for both endpoints and neither marginal MdAPE worsens by >0.10 percentage
points. Keep the best passing net score. Record central coverage, widths
and mean absolute errors as well. Expect the grid alone to improve both
scores by >1 nat per ad. Expect the copy component to improve both again
by at least 0.005. The schedule will still improve the net score over the
new market mechanism on the one-year screen. Freeze before testing
July–November, a reused interval. Expect a much smaller October–November
increment for the zero schedule than 0.2111 and a larger benefit for
older prices off the five-dollar grid. Keep the original primary and
secondary forecasts in the next-morning test. A fully frozen discrete
alternative may be scored separately if it passes validation.

### May–June decision for recorded prices

Kept every step in order. Calibration used 34,891 openings and 30,365 net
releases through May 26. Validation used all 42,079 openings and 23,813
released net prices. The one-dollar marginal log scores for opening and
net were −7.047 / −7.050 for dollar bins alone, −4.609 / −4.735 for the
global grids, −4.491 / −4.633 after stratification, −4.459 / −4.621 with
nominal copying, and −4.452 / −4.614 with the scheduled rule. The
validation predictions for the gains passed. Inclusive 80% net intervals
covered 82.9% versus 80.0% originally and widened from $626 to $650.
Median absolute percentage error edged up from 3.733% to 3.750%.
The model is for the distribution of posted dollars. Retain the smooth
point forecasts as the benchmark for absolute error.

The grid problem is concave with positive prior counts. Plain EM
approached its maximum slowly on nearly collinear styles. I changed
the solver to damped Newton after ten EM updates, keeping the same
objective and required gap <2e−8 per augmented observation. All fits
converged. In 3,000 ads with released validation net prices the full
model simulated 72.0% unchanged versus 72.6% observed. This selects
shorter spells. Anticipate overprediction on the full later cohort.
Freeze the grid and its share for the calendar rule by the hashes in
grid_fit.json and rule_fit.json before the July–November evaluation.
Report gains using identical dollar bins and building-clustered intervals.

### Dollar model in July–November

For opening and net respectively, 81,050 reused ads gave gains of
2.492 / 2.167 nats for price grids and another 0.0374 / 0.0216 for
copying. The schedule added 0.00384 / 0.00307 overall. The net gain was
0.0320 (0.0193 to 0.0446, buildings) for 7,782 one-year repeats. The
price screen behaved as predicted. Prior amounts off the $5 grid gained
0.218 versus 0.007 on grid. In October–November the schedule added just
0.019 net nats over generic persistence and 0.040 versus a constant 3%.
In September the gain was −0.001. Across all later offers net MdAPE was
3.95% vs 3.92% on the smooth model binned at $1. Coverage rose from
78.8% to 81.7%, median width from $630 to $650. In a sample of 3,000
ads we simulated 66.3% equal prices against 61.8% observed and 61.7%
on the original joint model. Need to stop counting persistence twice.

## Which date matters for the annual rule?

The official orders are keyed to commencement. The archive contains
an advertised date of availability. It is a proxy that may have been
updated later. Pause model changes to try a timing test that uses the
same annual repeated-unit cohort and dollar tolerance. Take ads opened
in August and September with availability between opening and 90 days
later. Compare starts advertised from October 1 onward against starts
before. The outcome is half the difference between a match to the
upcoming rate and one to the old rate. Compare mean outcomes within
opening year and week, using treated count times comparison count over
total as weights with both availability groups required. Average the
primary contrast over 2023–25 using these common-support weights. Run
2026 separately because zero is also the price-copying rule. Use the
same-year September 1 pseudo-change on July–August ads available before
October 1. Compute price-only screens first and prior-language screens
as corroboration, each with its own control estimate, raw counts and
geographic clustering. Expect positive effects above 0.04 in the
off-grid subsample and a smaller movement in the prior on-grid controls.
Watch for limited common support. Distinguish matching a precise formula
from changes in mean prices. Do not infer a lease date or legal status.

Also test the frozen schedule weights with an alternative rule using
the later of opening and plausible advertised availability (within 90
days, otherwise opening). Keep the recording model fixed. Evaluate both
marginal log scores and medians on affected ads. Anticipate improvements
on both margins in August–September. Treat this as diagnostic, with no
future-archive dates admitted into the prospective forecast.

### Availability result

For 2023–25 the 1,306 annual repeats with prior prices off $5 had
90 old and 13 new hits in 793 ads available before October. For the
513 available later, there were 12 old and 54 new. The within-week
half-switch was 7.60 percentage points and on-grid controls 0.58.
The difference was 7.02 (4.76 to 9.27, neighborhoods). On the earlier
placebo the difference was 1.73 (−0.52 to 3.98). Prior-language
differences were 11.1 and 3.23 respectively. The 2026 freeze scored
only 2.24 points off-grid relative to controls (−1.79 to 6.27).
The 2023–25 mean growth contrast was also imprecise, 0.0064 log
(−0.0021 to 0.0149). The 1,113 August–September 2026 ads gaining
the later rate on advertised availability gained 0.0068 opening
and 0.0134 net nats, with both intervals crossing zero. None had
that field captured in the archive by opening day. Leave the clock
unchanged. Availability, marketing timing, and the price are chosen
together, so this supports a mechanism rather than exchangeability.

## Do other units in the building predict price endings?

The largest changes from the rounding model came from conventional
endings. Test the hypothesis that prices posted by a building in the
previous 730 days, across units, contain information beyond the last
price on this unit. Use the counts of fixed, disjoint ending categories
and the strength of the building history. Do not update until the day
has ended. Include a frozen December 12 lookup. Compare with an
intermediate model using only pre-ad volume, the location and scale of
the smooth distributions, predicted revision propensity and the last
eligible nominal ending. No ad outcomes, descriptions, advertised
availability or concession reports in these new predictors.

Fit a penalized softmax tilt of the frozen style shares, holding copy
and annual weights fixed. Use posterior memberships of the old styles
as soft targets for one regularized likelihood lower-bound step. Use
the same March–April data, release rules, May–June validation, and
two-margin acceptance criteria as for the grid. I expect a positive
gain from context alone, then at least 0.05 more net nats from building
history. Check the largest errors against the rest including the effect
of recorded discounts on the post hoc price endings. If accepted,
lock before replay and then fix the joint-law excess of equal prices
while preserving the selected marginals.

### Development choice on posting conventions

Across the two margins there were 65,256 training outcomes, with no
contribution from unreleased net outcomes. The upper bound on remaining
penalized loss improvement was below 3e−12 per training observation in
each softmax step. On validation the context improved exact log scores
by 0.104 / 0.112 over the original grid. The preceding 730 days of
building price endings added 0.221 / 0.184 over context. This exceeded
the prediction. The selected opening and net median errors were 3.56%
and 3.75%. Inclusive central coverage was 82.48% and 83.20%. Freeze
both the tilt and the single-day lookup by the hashes in ending_fit.json.
Expect gain in the July–November replay on both margins, larger in
buildings with at least 20 price observations, and smaller improvements
for net prices with discounts. Prices and discounts enter the miss audit
only after scoring. Retain the smooth forecast for the primary test.

### Building replay and misses

The 81,050 later ads gained 0.312 nats on opening, 0.273 on net. The
net gain was 0.342 where the building had 20 or more ads in two years,
0.112 with none. For recorded discounts it was 0.270 vs 0.274 otherwise,
a negligible difference. On net asks, median error was 3.96%, coverage
81.85% and MAE $277. The worst percentage errors on either side have a
larger share without building history (22–23% vs 7%). The worst 1% by
probability have a different problem. 54.6% have recorded discounts vs
11.9% overall, and 84.6% are off $5 vs 20.8% overall. Prices from
formulaic concessions are not just peculiar endings. Of 36,088 discounted
listings opened from January 2025 through April 2026 and released before
May 27, 74.2% kept the opening gross ask, yet 0.23% had net equal to
opening. The recording equation still overpredicts equal prices (66.0%
against 61.8%). Model the actual concession mechanism before solving
this joint problem.

## The final gross ask, the package and the recorded effective price

Introduce a package type before observing any price on the ad. The
two special rules keep a gross price with no discount. On the remaining
ads estimate a penalized logistic discount propensity from the available
forecasts and earlier building releases. Approximate the amount waived
by a finite set of common ratios from training, pooling over equivalent
terms. Use a mixture of building counts within 180 and 730 days and a
training prior to predict this ratio. Each ad contributes to history
only after end plus seven. Only an actual reduction from latest gross
to recorded net counts as a discount. Check the repository accounting
identity explicitly using months free and term from the rows file.

Use the same pre-ad opening and underlying effective distribution and
existing grid style. Given natural discount fraction d, translate the
desired effective offer to a gross ask by dividing by (1−d), round it
to a conventional gross price, apply the fraction and round to cents.
Integrate every possible package and gross integer into the realized
one-dollar bin. Also try in sequence (i) a centered shift of the latent
effective location depending on package and amount, estimated from
earlier residuals and (ii) a refit of the style tilt on openings and
recorded gross asks. As before use March and April, releases before May
27, then May–June validation with net releases before July. Include the
unmodified recording model. Keep the best increasing net log score if
the opening score does not decline and neither median error increases
by more than 0.10 percentage points vs the incumbent. Exact ties on
opening are expected for changes to the final price mechanism alone.

I expect more than 0.05 nats improvement in net log probability and
a larger gain where there are actual discounts. Also check the Brier
score against a constant and coverage of the term support. Freeze
before the later replay. Changing a discount with gross price held
fixed is accounting. Allow the target gross ask to respond to the
terms as a separate sensitivity parameter. The data alone cannot
determine how much of a concession the owner would offset.

### Campaign selection

The unmodified net score was −4.3191. It rose to −4.2722 with the
accounting kernel, −4.2620 with the centered location, and −4.2509 after
relearning gross price endings. The last step also improved opening
score from −4.1272 to −4.1104. All three steps passed. The full gain
of 0.0682 (buildings 0.0501 to 0.0864) exceeded the prediction. Net
median error was 3.75%, opening 3.56%. Net coverage rose to 84.14% on
this short-spell sample. The gain split into +1.145 for discounts and
−0.015 for full price. The package model overpredicted discounts (8.63%
vs 7.17%) but improved Brier score to 0.0353 vs 0.0665. The 23 supported
positive fractions would recover 92.8% of observed reductions to the
cent given the actual gross. The exact contemporaneous terms explain
each observed reduction to rounding error. Conditioning on a chosen
discount in the fitted location is descriptive. In particular the slope
−0.621 is not a causal elasticity. Retain the full mechanism. Freeze
it using contract_fit.json before testing the later ads.

### Contract replay

On July–November the selected law improved opening score by 0.020,
net by 0.125 (0.107 to 0.143 by building), including +1.132 on the
9,662 discounted and −0.0115 on the 71,388 others. The held-out
error in the discount share went the other way (11.01% predicted,
11.92% observed). Brier score was 0.0585 vs 0.105. With observed terms
all applied reductions agree with the accounting rule to half a cent.
The finite term set covers 89.65% to that tolerance given the true gross
price and nearest supported ratio. Median errors are 3.54% and 3.95%.
Inclusive 80% intervals cover 82.6% and 83.0% of asks. See contract_test
for the remaining large misses. This sample was used to motivate the
accounting mechanism, so it is a development replay.

## Joint nominal prices and interventions

Fit a new coupling with unchanged marginal forecasts. The continuous
overlap applies to opening and *gross*, conditional on package. Copy and
schedule already supply equality, and rounding produces some ties on the
remaining draws. Use the predicted probability of equal effective and
opening asks as a reference. Subtract special branches, divide by the
remaining mass without discounts and clip before logit. Adjust its
intercept separately by discount status, capping at 99.9% of available
overlap in either case. Integrate equality induced by rounding. Use the
rank copula among changes and calibrate to mean absolute log gross change.
Try to match the observed share of equal gross asks separately with and
without discounts, recording boundary solutions.

Use deterministic common random numbers on a fixed sample of March–April
2026 openings released by June 30. Calibrate conditional on observed
package. Check the marginalized law on released May–June ads and then on
all July–November ads, including provisional cases. Use the latter only
after freezing. Report gross equality, net equality, gross movement,
effective movement and direction vs realized and earlier scores on the
same ads. Expect absolute differences below 2 percentage points on
both equality rates and movement within 0.003 log points in the longer
later cohort. The ceiling for discounted ads may bind. Treat the coupling
as an assumption. No change to marginal scores is permitted.

Keep interventions separate. Reprice only the annual rule with a
specified attribution and recalculate the cents for removal of a
discount on the factual discount branch. At one endpoint keep gross
fixed, at the other adjust gross to preserve net subject to rounding.
Provide analogous historical accounting on all recorded discounts
including rare fractions and summarize the induced range.

### Joint calibration constraint and one change to the coupling

The two intercepts matched training gross equality (73.6% and 78.5%).
The change correlation hit its upper boundary, 0.999. With discounts,
the model predicted 0.0274 of mean absolute log gross movement at that
boundary vs 0.0134 targeted. The same number was 0.0165 vs 0.0163 for
full-price offers. Initial May–June validation undershot gross and
net equality by 4.55 and 5.26 points and overstated gross movement
by 0.00387, with the faster closures selected by the cutoff. Keep
the original parameters for comparison.

Changing correlation among movers alone cannot resolve what happens
when gross offers given a discount are systematically higher than
independently drawn openings. Allow dependence between package choice
and opening rank. At a grid of log gross values z, let B_k(z) be the
conditional CDF of the gross under package k and M(z) its mixture over
packages. Define the conditional opening rank CDF at M(z) to be
(1−a)M(z) + a B_k(z), interpolated linearly. Averaged over the package,
this is exactly uniform. Use the same a for all ads. Select it on [0,1]
by the probability of the discount indicator given the opening, using
the calibration ads. Recover conditional probabilities with exact
rounding bins including the special branches. Re-solve the same moment
conditions on the same sample. Predict a above 0.5, higher validation
log score for a discount given the first ask, and a reduction in the
training mismatch in absolute movement on discount ads. Keep if both
the score and the absolute mismatch improve and the May–June gross
movement error does not worsen by over 0.001. Compare both calibrations
on July–November only after locking the choice. No score on an observed
opening is a pre-opening discount forecast.

### Sorting choice

The fitted sorting weight of 0.794 exceeded 0.5. Relative to independence
on the market branch, the conditional log score for observing a discount
improved by 0.00227 nats (0.00120 to 0.00334) and conditional Brier
fell from 0.03824 to 0.03799. The unconditional Brier was better still
(0.03533). Do not recommend using the posterior to screen for discounts.
The validation gross movement error shrank from 0.00387 to 0.00318,
and simulated movement in training ads with a discount from 0.02744 to
0.02311 vs 0.01336 targeted. The slope helps but the change correlation
still binds. Retain by the specified criteria, lock sorting_fit.json and
report the gaps. Potential issue for a further diagnostic is the assertion
that a repeated nominal ask cannot carry a new discount.

### Joint replay

On 3,000 ads with 192 draws each, gross equality was 70.22% predicted
vs 71.60%, net 61.17% vs 61.80%. Mean absolute log gross movement was
0.01951 vs 0.01658 and net 0.02957 vs 0.02865. Both gross and net
movement passed the 0.003 tolerance, gross narrowly. Upward revisions
were too frequent. The 81,050 conditional discount predictions gained
0.00514 nats over independence but were still inferior to the pre-ad
propensity. In released March–June observations 370 out of 2,065 ads
opening exactly at the prior gross had discounts. Among the 370, 329
kept this gross ask. This suggests a concrete error in excluding
discounts from the copying branch.

## Can a repeated gross offer carry a different discount?

Let the nominal-copy mechanism draw from the same package distribution
as the rest of the market, with the copied gross amount fixed at both
endpoints. Keep the explicit one-year formula at full price. Reallocate
the predicted discount probability over all eligible branches. Update
the joint intercepts and sorting under this specification and keep the
other coefficients fixed. Expect better validation score for net asks
and for discount given opening, including versus the pre-ad propensity.
Select if both improve relative to their earlier versions and net median
error increases at most 0.10 percentage points. Opening is unchanged.

Then test an adjustment for the fact that package-specific location
differences add variance to an already calibrated effective marginal.
Subtract the between-package variance in latent effective locations
from the original conditional variance, using the exact variance of
the calibrated log quantile spline. Limit the scale reduction to 35%
to preserve the tails. Use the same location slopes and shares, refit
only the joint parameters. Expect narrower intervals, net score gain
over 0.002 and smaller discrepancy in movement when discounted. Select
on higher net log score with median error worsening no more than 0.10
percentage points and conditional discount log score losing at most
0.001. Keep the same train and validation windows. Freeze the selected
version before reporting the later replay, including the effects of
nominal copying. Document any remaining movement boundary.

### Copy and scale decision

Both passed. Allowing discounts after a nominal copy improved net
score by 0.01250. Conditional discount score improved from −0.14671 to
−0.13209 versus −0.13445 before seeing the opening. The variance
adjustment gained another 0.00186 (0.00060 to 0.00313), slightly less
than the 0.002 prediction. Width fell from $674 to $650 and coverage
from 84.21 to 83.44%. Conditional discount score lost 0.00015 to
−0.13224. Net median error reached 3.733%. The variance adjustment also
reduced training gross movement for discount offers from 0.02181 to
0.02032, still above 0.01336. The change correlation continues to bind.
Keep this visible as a model limitation. Freeze the shared menu and
adjusted scale with alignment_fit.json before the later replay.

### Copy and variance later replay

The last two steps gained 0.00915 (0.00623 to 0.01206) in net log
score in July–November. For ads with matching prior amount the gain was
0.203 and for ads with a discount 0.072. Median net error 3.94%, MAE
$276.70, inclusive coverage 82.13%. Discount score given opening was
−0.20341 vs −0.20781 before. On the 3,000 simulations 70.1% held gross
vs 71.6% observed, 61.1% stayed at opening after concessions vs 61.8%.
Mean absolute gross movement is still 0.01936 vs 0.01658.

## Calibrate the gross margin directly

The minimum attainable absolute gross movement is constrained by the
difference of the two marginal distributions. We have been reconstructing
gross from effective at each package. Test one additional scalar moving
the whole implied gross distribution toward the opening distribution.
Retain all package differences and sorting. Shrink the package-weighted
mean of calibrated log gross medians toward the opening log median
and the gross scale toward the opening scale with one common coefficient.
Use a finite grid of zero through 0.8 by 0.1. For each try the exact
probability of the nominal gross in its own dollar bin, integrating over
all possible packages. Choose by gross log score subject to not losing
over 0.002 net nats vs the preceding law. Use March–April released before
July for this choice. Refit only the two-price association. Expect a
coefficient between 0.1 and 0.5, less excess gross movement, and a
correlation that no longer binds. Keep only if validation gross score
improves, net loses at most 0.002, the net median error worsens by at most
0.001, and absolute movement error on the May–June sample falls. Otherwise
keep the preceding law.

Independently check conditioning on an observed opening using posterior
probabilities over pricing rules, packages, styles and opening ranks
consistent with the exact price. Use the 3,000 May–June and 3,000
July–October cases previously scored by mixture.py with its original
seeds, and 192 draws for this new model. Report fair log CRPS, coverage,
MAE and Brier. Expect larger loss than the calibrated sequential model
given the first ask, owing to the strong rank correlation. Keep this
diagnostic distinct from any forced-price experiment.

### Choice of gross calibration

Training selected 0.4 and the estimated correlation fell from its
boundary to 0.784. The calibration mean movement matched overall.
Discounted ads still moved too much (0.0160 vs 0.0134). On validation
gross score gained 0.00934 and net score 0.00639. The gross movement
gap fell from 0.00284 to 0.00241. Net error was 3.726% with 82.62%
inclusive coverage. Keep the change and freeze by gross_fit.json.

For clarity, the validation set for the earlier after-opening
comparison was May 1–26, a subset of the May–June validation months.
The initial population assertion caught the wrong end date. I reran the
same deterministic fit restricting this comparison only to the original
14,063 ads before taking the same 3,000 as in mixture.py. Opening-known
log CRPS was 0.01420 vs 0.01377 on the sequential model and MAE $79.06
vs $78.75. Keep the sequential variant for that factual forecast. Use
the nominal model to reason about the pricing mechanism and packages.

### Later gross calibration result

On July–November the nominal log score improved by 0.0145 vs the
previous version. Net score improved from −4.4974 to −4.4864, MdAPE
to 3.907%, and MAE to $274.92. Inclusive coverage was 81.56% at
$640 median width. Observed vs simulated gross persistence was
71.60% vs 70.40% and net persistence 61.80% vs 61.50%.
Movement averaged 0.01658 vs 0.01782 gross and 0.02865 vs 0.02823
net. The frequency of upward adjustments was too high (gross 13.21%
vs 9.83%). After an opening the nominal law had log CRPS 0.01771
vs the dynamic 0.01766, MAE $116.55 vs $113.58. Treat the nominal
law as the main joint pricing model and the weekly model as the
after-opening reference. The subgroups and observations include
unfinished ads and come from one retrospective vintage.

## What happens when a discount actually changes?

The snapshot has 49,053 rental listing IDs with more than one archived
response. Use successive captures of the same eligible ad that were
ACTIVE at both endpoints, with a positive gap of at most eight days.
Avoid double-counting responses seen unchanged many times. Exclude
chronologically ambiguous overlaps and preserve all intermediate answers
when finding the previous interval. Define d as minus log paid share
from reported months and term. At the first introduction of a discount,
compare the log change in gross ask x with the change in d. Effective
growth ignoring cent rounding is x minus the change in d. Also report
the first removal, and any first strengthening and weakening. Inspect
whether the terms and the displayed effective price agree within $1
and compare results with and without that screen.

Expect a mixture of unchanged gross (over 35% of additions) and
remarketing at nearly the same effective price (over 10% within $1.10).
The ratio of average gross change to average change in d should lie
between 0.1 and 0.8 for additions. Compare to ads captured over the
same two dates and borough without a change in initial discount
status or amount, controlling for common price trends. Cluster by
building. Inspect earlier changes as a placebo. These directly observed
changes condition on remaining advertised. Pricing and discount timing
are joint decisions. Do not use the ratio as an identified response to
forcing a waiver. Keep every outcome here out of the pricing fit.

### Live price changes

Of 49,053 IDs with repeated records, 26,362 were in the three-borough
panel. There are 84,586 eligible intervals on 18,582 active ads ending
on only 13 dates from October 15 through December 12. The displayed net
consistency check passed on all eligible intervals. For the first new
discount on an ad, gross held on 161 / 220 and effective held within
$1.10 on 2 / 220. The first prediction passed and the second failed by
a wide margin. The mean log gross change was 0.00369 against a 0.06852
change in log waiver. The 0.054 ratio fell short of 0.1. Relative to
59,816 stable-term intervals in matching date pairs and boroughs, the
ratio was 0.065 (0.015–0.115, buildings). For the 119 introductions
with matching earlier observations the prior gross ratio was −0.016.
At the 53 removals, 21 held gross fixed, four preserved effective
price within $1.10 and the matched ratio was 0.409 (0.207–0.610).
At 215 increases in an existing waiver the ratio was −0.142.
One constant repricing parameter is too strong as a descriptive model.

### Partial identification under selection into a discount

An owner might have cut the nominal price in the absence of a waiver.
Bound the missing mean log change within each matched cell by letting
the density relative to the observed stable-term comparison vary in
[1/G, G] and integrating to one. Use exact empirical extremes for G
equal to 1, 2, 5, 10 and 20 and solve for the first allowance at which
the estimated bounds include zero or full repricing. Report the range
as a sensitivity check with support and survival assumed, no confidence
claim. I expect full repricing to be outside the addition bounds for G=5.
For context compare the realized net movement when instead choosing a
straight price cut with no discount. This is a different selected group,
not a control adjustment. Recheck after matching on age, restricting
gross changes to a factor of 1.25, and removing each comparison date.

Also predict a higher probability of a new waiver when at least two
other distinct units in the same building introduce one over the same
interval. Use only units observed and initially undiscounted, require
at least two other units at risk, exclude self and match stable-building
comparisons on capture dates and borough. Do not assume these other
offers are random instruments. Report small sample sizes or lack of
overlap. Keep estimates separate from the pre-ad model.
