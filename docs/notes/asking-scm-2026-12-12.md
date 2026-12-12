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
are still sealed. The archive-vintage experiment remains a check of the peer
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
