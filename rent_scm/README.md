# A conditional structural model of asking rents

Open [the illustrated report](report.html) for the findings and an interactive sensitivity analysis.
This package is independent of the serving code. It uses no prior rent model, prediction table,
feature matrix, tuned prior or saved split. It leaves the site's estimates and deal scores alone.

The listing model predicts the first gross ask and the latest recorded net ask.
The dynamic model links that opening to the first night, weekly revisions, exits and
the final recorded offer. The seasonal comparison starts with an advertised apartment
and asks whether we will see the apartment again and at what price. Use each model at
the indicated information time. Their forecasts share data and shocks.

The default for individual prices is the [frozen combination](results/blend_fit.json).
On 81,050 July–November ads its median absolute percentage error was 3.92% on net asks
and 3.54% on openings. This is a reanalysis of the original test period. On 4,862
December openings reserved until selection was complete it was 3.58% with 80.44%
coverage of the nominal 80% interval. See the [paired test](results/blend_test.json)
and [separate building removal test](results/challenge_peers_test.json).

## Running the model

From the repository root, use Python 3.12. Install in a dedicated environment.
The same commands work at the root of the extracted bundle. The runner uses
`.venv/bin/python` or `SCM_PYTHON`. On thelio it checks available memory and
swap, takes one lock and runs in `ops/job light -m 3G`. Keep jobs sequential.
Use the Modal commands there for full fits and replays. A powerful independent
machine can use the local alternatives.

```bash
uv venv .venv --python 3.12
uv pip install -r rent_scm/requirements.txt
bash rent_scm/run -m pytest rent_scm/tests -q
bash rent_scm/run -m rent_scm --scenario fee_explicit --base 3500
bash rent_scm/run -m rent_scm --scenario laundry --base 3500 --bias .01
bash rent_scm/run -m rent_scm --scenario station_trend --base 3500 --dose .5
```

These examples run without a cloud account. The checked-in results suffice for those group contrasts. A dose of one is a full comparison
(400 m for the subway). Use −1 for a reversal under the constant effect assumption. Bias is
an assumed *log* difference between groups from other causes, per full dose. The CLI subtracts
it from both price coefficients. The reported confidence intervals capture sampling variation
conditional on those assumptions.

For an individual ad, use the fitted model directory at `data/model/scm/blend` or pass
`--model DIR`. The downloadable bundle contains the fitted weights, calibration and the
July–December replay in that layout. Use any listing ID from the replay. This example
takes the first row without choosing on price or error.

```bash
listing=$(bash rent_scm/run -c 'import pandas as pd; print(pd.read_parquet("data/model/scm/blend/predictions.parquet", columns=["listing_id"]).iloc[0,0])')
bash rent_scm/run -m rent_scm --listing "$listing"
bash rent_scm/run -m rent_scm --listing "$listing" --set-opening 4000 --pass-through .5
bash rent_scm/run -m rent_scm --listing "$listing" --observed --scenario laundry_plain
```

Default output summarizes 50,000 paired draws. `--observed` conditions on the two known
prices so its quantiles coincide. It answers a retrospective question. A named scenario
transports a group comparison to the selected baseline. Verify that the apartment and exposure
are relevant. For example, the subway contrast applies to a specific opening on the Upper East
Side, and a laundry change requires a prior in-building laundry report. The CLI allows a
hypothetical baseline, including outside those populations, and labels the extrapolation.
Applying a response to the same shocks is a rank-preserving assumption. It does not recover
an individual treatment effect from observed data.

## Intervention at the opening

Choose a July–October 2026 listing. Supply a proportional change between −0.10
and 0.10 and the fraction of the log price signal assumed to be actionable
between zero and one. The changes at zero sensitivity are purely arithmetic.
`before` draws a natural opening. `opening` starts from a known natural opening
and hides everything later. `history` conditions on the whole recorded trajectory
before replacing the price. These information times answer different questions.

```bash
bash rent_scm/run -m rent_scm.opening --listing 4910144 --information before --shift .05 --sensitivity 1
bash rent_scm/run -m rent_scm.opening --listing 4910144 --information opening --shift .05 --sensitivity .5
bash rent_scm/run -m rent_scm.opening --listing 4910144 --information history --shift .05 --sensitivity 0
```

The model first decides whether the ad reaches the active first-night sample.
It samples a price change to that first night. On the branch without an active
first-night observation it goes directly from opening to the last gross price
and a nonnegative discount. This covers ads without usable histories without
assigning them a fictional weekly path. The same ranks drive the two worlds.
If they differ in first-night status, shocks on unobserved branches are drawn
from their assumed prior. The output summarizes paired differences over **all**
draws. In each world its first-night and weekly summaries use only active draws.

## A first-night gross price intervention

Use a July–October ad that was active the first midnight with a valid initial price.
This example chooses the first eligible one. Use a shift from −0.10 to 0.10 and
a response sensitivity from zero to one. Both are required. With `--observed`
the model first reconstructs the latent ranks consistent with the four observed
weekly outcomes. Omit it to draw possible paths using only first-night information.

```bash
first=$(bash rent_scm/run -c 'import pandas as pd; print(pd.read_parquet("data/model/scm/trajectory/predictions.parquet",columns=["listing_id"]).iloc[0,0])')
bash rent_scm/run -m rent_scm.trajectory --listing "$first" --shift .05 --sensitivity 1
bash rent_scm/run -m rent_scm.trajectory --listing "$first" --shift .05 --sensitivity 0 --observed
bash rent_scm/run -m rent_scm.endpoint simulate --listing "$first" --shift .05 --sensitivity 1
bash rent_scm/run -m rent_scm.endpoint simulate --listing "$first" --shift .05 --sensitivity 0 --observed
```

The posted amount always changes by the full intervention. At zero sensitivity the
revision and exit paths stay fixed. At one, the model reacts to the entire difference
as though changes in the price signal were exogenous. Intermediate values act on the
log price signal. The initial support check is the middle 95% of pre-test gaps by
borough, bedroom group and repeat history. It cannot establish overlap at later dates.

The endpoint command continues past the stopped trajectory to a remaining gross
adjustment and a concession. Its final outcome is the recorded net ask at the snapshot,
with no fixed horizon. The gross adjustment can include a correction or a renewed ad.
The order models a joint distribution, with no claim that the concession was chosen
last. Each weekly movement, direct adjustment and log concession magnitude is bounded
by log(1.25). Simulated prices reflect those caps. Validation scores use the raw outcomes.

## Live offers and competing exits

The question here is what could have happened to the June 4, 2025 matched cohort
without the differential pricing and withdrawal shock. Compare states on June 11,
June 18 or July 9, including withdrawals before June 10 as a separate state.

```bash
bash rent_scm/run -m rent_scm.regimes simulate --days 7 --attribution 1 --observed-state higher_live
bash rent_scm/run -m rent_scm.regimes simulate --days 0 --attribution .5 --include-replacements
bash rent_scm/run -m rent_scm.regimes simulate --days 28 --attribution .8 --group broad --previous-only
```

Let q be the four-state distribution for the exposed group in 2025. Define Δ as
the exposure gap that year minus the mean exposure gap on the same weekdays in
2024 and 2026. For fraction a, use p = q − aΔ in the alternative world. The
algorithm rejects negative probabilities. There is no untreated borough. This
parameterization includes possible anticipation from June 4 onward.

For any set with mass u in one world and any set with mass v in the other,
their intersection has sharp limits max(0, u + v − 1) and min(u, v).
An explicit joint distribution keeps min(pᵢ, qᵢ) in each state i, pairing the
remaining row and column masses proportionally. In `regimes.paired_states`,
one uniform rank selects a joint cell. Knowing a factual outcome restricts
the rank to its column. This particular choice minimizes switching. The
reported bounds allow every pairing. Each limit is separately attainable,
conditional on the proposed margins. These are logical limits with sampling
error excluded. The conventional sampling intervals are in the
[availability estimates](results/availability.json).

## Forecast a new batch

With the prepared panel and fitted weights, run the following command to price
one new day of ads. The date must be after the calibration and validation periods.
The script discards the archive from that date onward and withholds unclosed net prices.
The output includes both sets of predictive quantiles and the probability of no price
change. Supply a Parquet file with the columns in `rent_scm.forecast.INPUTS`, using
the panel schema, including its borough-prefixed area keys. Leave out prices, status,
closing dates and capture dates. Preserve the original integer bid and uid for a
known building or apartment. Assign unused positive IDs to new ones. Prefer a recent
archive as the history filter cannot observe intervening conditions.

The combination also needs the matching `interior.parquet` and `parcel.parquet` beside
the archive. Use `space_*` fields extracted by `interior.py` from the incoming ad,
and `lot_*` fields from `parcel.py` for new buildings if available. Omitted description
features are missing, even if the ID happens to match an archived ad. An existing
building can reuse its static lot details. For the simpler forecast with neither
table, pass `--model data/model/scm/state`. No full training archive is in the zip.

```bash
bash rent_scm/run -m rent_scm.forecast --modal --ads new_ads.parquet --out predictions.parquet
```

Two options append independent alternatives. `--adjust-intervals` appends
`{rent,net}_adjusted_p10` and `_p90` around the same medians, calibrated
by predicted width on April observations at buildings with history.
`--program-alternative` requires a Boolean `program` column from
`program.identify` and appends `rent_program_p10`, `_p50` and `_p90`.
Only the opening correction passed its development test. The original
calibrated distributions and unchanged-price probability remain intact.
These flags describe the advertised offer. They cannot establish eligibility.

Omitting `--ads` runs the blind July 1 check against the saved replay. Omit
`--modal` for local processing on a machine with at least 32 GiB. The
[original check](results/verification.json) matched all 839 rows exactly. The command
withdraws all first-day targets, all later rows and all earlier unavailable net
outcomes. An identical result tests the event clock, not the historical availability
of later-edited listing attributes.

## Rebuild from source

The pipeline's `analysis.rows` gives the listing cohort and split units. The first region
prefix selects Manhattan, Brooklyn or Queens. Exactly one multi-borough tag is in this
snapshot, for the Upper West Side with Manhattan first. The named areas Murray Hill, Bay
Terrace and Sunnyside are ambiguous across boroughs, so all area keys include the borough.
The loader checks the hashes in the source catalog. The pinned build and full digests are in
[the audit](results/audit.json). Its production pipeline commit differs from this checkout.
The snapshot, including its retrospective ledger and concessions, defines the observations.

The rows file's `asking_rent` is the *opening* ask. The repository's observations writer uses
`latest_ask`, adjusted for recorded free months where applicable. This is the main endpoint.
The date is the first day of the ad. The latest figure can still change for an active listing.
No paid rents, off-platform housing, or unadvertised renewals are observed.

The steps below assume the local SQLMesh archive. On another machine pass `--root DIR`
(the catalog and its immutable Parquets) and `--export DIR` (the building export). Input
and fitted data stay in the ignored work directory. The numerical results in this checkout
are a record, separate from new runs.

```bash
export OPENBLAS_NUM_THREADS=1
bash rent_scm/run -m rent_scm.prepare
bash rent_scm/run -m rent_scm.effects
bash rent_scm/run -m rent_scm.transit
bash rent_scm/run -m rent_scm.replicate
```

For a full local rebuild, use a machine with at least 32 GiB of memory. The following
recipe reads only the development prefix for learning. Use an empty work directory for
new fits. The portable bundle does not include the raw training panel.

```bash
bash rent_scm/run - <<'PY'
import duckdb
from rent_scm.prepare import WORK
from rent_scm.train import TEST_START, fit_model
db = duckdb.connect()
db.read_parquet(str(WORK/'panel.parquet')).create_view('panel')
dev = WORK/'development.parquet'
db.sql("select * from panel where day < ?", params=[TEST_START]).write_parquet(str(dev))
for name in ('minimal','full','state'):
    fit_model(dev,WORK/name,name)
PY
bash rent_scm/run -m rent_scm.evaluate freeze
bash rent_scm/run - <<'PY'
from rent_scm.prepare import WORK
from rent_scm.train import TEST_START, replay
for name in ('minimal','full','state'):
    folder = WORK/name
    replay(WORK/'panel.parquet',folder,TEST_START).to_parquet(folder/'predictions.parquet',index=False)
PY
bash rent_scm/run -m rent_scm.evaluate test
bash rent_scm/run -m rent_scm.replicate --heldout
```

For the Modal path used here, substitute these steps after preparing the input and estimating
the contrasts. Requires a configured account. Each call uses one ephemeral CPU container.
The launcher makes a conservative $3 reservation per call in the local run ledger before
submitting. It refuses to reserve above $95 in a work directory. Actual billed usage can be
checked with `modal billing report --for today -r h`. Cloud reruns incur new costs.

```bash
uv pip install modal==1.5.5
for mode in minimal full state; do
  bash rent_scm/run -m rent_scm.remote --variant "$mode"
done
bash rent_scm/run -m rent_scm.evaluate freeze
for mode in minimal full state; do
  bash rent_scm/run -m rent_scm.remote --variant "$mode" --score
done
bash rent_scm/run -m rent_scm.evaluate test
bash rent_scm/run -m rent_scm.replicate --heldout
```

### Reproduce the additional experiments

These commands follow the original three fits and the matched comparison.
Use the pinned PLUTO file or supply its path to both `parcel` and `vintage`.
The expanded fit uses name-matched parcels within 110 m plus neighborhood
summaries from nearby residential lots. It uses physical dimensions and building
age, never assessments or sale prices. Other signals come from a fixed vocabulary
of space, amenity and layout markers in the earliest response. Monthly neighbor
search uses the preceding 730 days. Matches from the subject building get zero
weight, and prior net offers must be released before the start of the month.

```bash
bash rent_scm/run -m rent_scm.parcel
bash rent_scm/run -m rent_scm.interior
for arm in state parcel interior peers; do
  bash rent_scm/run -m rent_scm.challenge fit "$arm" --modal
  bash rent_scm/run -m rent_scm.compare fit "$arm"
done
for arm in parcel interior; do
  bash rent_scm/run -m rent_scm.cold "$arm"
done
bash rent_scm/run -m rent_scm.cold peers --freeze
bash rent_scm/run -m rent_scm.challenge fit peers --complete --modal
bash rent_scm/run -m rent_scm.compare fit peers --complete
bash rent_scm/run -m rent_scm.cold peers --complete --freeze
bash rent_scm/run -m rent_scm.blend
for arm in state peers; do
  bash rent_scm/run -m rent_scm.challenge test "$arm" --modal
  bash rent_scm/run -m rent_scm.compare test "$arm"
done
bash rent_scm/run -m rent_scm.challenge december peers --complete --modal
bash rent_scm/run -m rent_scm.compare test peers --complete
bash rent_scm/run -m rent_scm.compare december peers --complete
bash rent_scm/run -m rent_scm.blend --test
bash rent_scm/run -m rent_scm.misses
bash rent_scm/run -m rent_scm.forecast --modal
bash rent_scm/run -m rent_scm.vintage
bash rent_scm/run -m rent_scm.edition --modal
bash rent_scm/run -m rent_scm.edition --audit
```

The removal challenge first removes two tenths of buildings from the entire
archive, including the early hedonic reference. One tenth supplies May–June
development examples, the other July–November test examples. Each contributes
only the first observed day in its window. Residual offsets and widths for
no-history buildings use a five-fold check by building. With full history,
the special calibration is trained on natural gaps. For a familiar building
the combination averages the two log locations, averages the change probability
and adds the variance of the two locations to the mean squared scale before
taking a square root. It recalibrates those residuals on April observations.

The earlier-export check verifies each source digest and takes historical
information from December 5. For each day December 6–11 it appends only that
day’s openings as they appear in the following morning’s archive. It checks
the first source digest before reusing any cached attributes, assigns static
building metadata as of the first contributing export and keeps the earliest
cohort assignment. The cached digest check is invalidated by changes in file
identity or metadata. Remove the local vintage/verified.json to force a reread.
The audit compares forecasts on common IDs using the earlier label for both.
This tests historical revisions on a short window. It cannot undo price-based
eligibility or recreate an exact intraday feed.

```bash
bash rent_scm/run -m rent_scm.events
bash rent_scm/run -m rent_scm.incumbent
bash rent_scm/run -m rent_scm.timing
bash rent_scm/run -m rent_scm.paths
bash rent_scm/run -m rent_scm.behavior --modal
bash rent_scm/run -m rent_scm.paths --test
bash rent_scm/run -m rent_scm.behavior --modal --test
bash rent_scm/run -m rent_scm.placebo --modal
bash rent_scm/run -m rent_scm.opportunity --modal
```

Save outputs before rebuilding in a new work directory. The portable archive
is assembled by `bash rent_scm/run -m rent_scm.package` after all fits have
been checked against the recorded hashes. It includes the report, code, tests,
diagnostics, selected model weights and test replays. It excludes raw listing
text, private training inputs and cloud credentials. Verify the extracted
files with `sha256sum -c SHA256SUMS`.

## What is structural here

The sampling unit is an observed, pipeline-eligible ad. Condition on the opportunity to list,
the place and dwelling, the prior history, and their naturally occurring marketing context.
This avoids making up the stock of unlisted units. The distribution of those roots can be
sampled empirically. Unobserved quality, regulation, expected demand and owner strategy may
affect selection, reporting, and both asks. The response of selection itself is outside this
model. Counts and differential relisting are diagnostics of that limitation.

1. **History.** For a group g and elapsed days d, the latent mean prediction is
   `m(t) = exp(−d/τ) m(t−d)` with predicted variance
   `v(t) = exp(−2d/τ) v(t−d) + [1−exp(−2d/τ)] s²`.
   These are the moments of a Gaussian autoregression with innovation variance given by
   the second term. The component scales and time constants in `state.py` are modeling
   choices. The approximate diagonal filter combines simultaneous signals using robust
   precision weights. No within-day sorting advantage is allowed. A second clock assimilates
   repricing only after the end day plus seven days. End dates and new prices never enter
   their own ad's predictors. State estimates are predictive summaries. Individual latent
   components do not have separately identified causal interpretations.
2. **Natural asks.** Let H be the pre-ad states and context, including naturally reported
   attributes. Fit log location `μⱼ(H)` relative to a historical hedonic reference and
   a trailing borough index, and a positive error scale `sⱼ(H)`. For each margin the natural
   log ask has quantiles `μⱼ + sⱼ Qⱼ(p)`. Huber trees fit location and separate trees predict
   log absolute error plus a small floor. Q comes from out-of-time standardized residuals
   by borough and history, pooled toward the overall distribution at the tails. Scores are
   continuous log densities on log dollars. The bins interpolate cumulative probabilities
   linearly, with exponential tails. No distribution-free coverage guarantee is assumed.
3. **Revision mechanism.** Draw the natural log opening O from the first margin. On a common
   grid, allocate a subdensity h proportional to `min(f_open, f_net)`, with total mass equal
   to the modeled unchanged probability, capped at 99.9% of available overlap. With probability
   `h(O)/f_open(O)` keep the price. Otherwise map its rank in the residual opening law to a
   net rank via `Φ(ρ Φ⁻¹(rank) + √(1−ρ²) U)`, U standard normal. Invert the residual net CDF.
   This supplies N, the natural log latest net ask, and preserves both margins up to tail
   discretization. Fit ρ to the April mean absolute log movement. The mechanism merges price
   revisions and concessions. Its coupling is an assumption, not a demand elasticity.
4. **Actions.** Let a* be the natural exposure and a its replacement. For the chosen design,
   `O′ = O + (θ₀−b)(a−a*)` and `N′ = N + (θₙ−b)(a−a*)`. If an opening price P is imposed,
   replace O′ by log P and add `λ(log P−O′)` to N′ using the pre-override O′. The natural
   opening shock is shared with the revision mechanism, so λ is not identified. An action
   on opening price requires an explicit λ. No predictors are mechanically flipped.
   This structural specification assumes a constant log shift on the target opportunities,
   no induced changes to the mix of ads, and no feedback from a single intervention to
   the market. Natural attributes can be affected by the exposure. They describe the factual
   price law and are not the adjustment set for identifying θ. Only the separate repeat-unit
   designs supply θ. Bias b represents violations of parallel trends, reporting changes or
   other bundled causes. No response to changing bedrooms, address, policy citywide, or
   overall supply is identified here.

## Identification and checks

* **Broker fees.** Classify buildings on four or more substantial 2022–23 descriptions.
  Contrast zero no-fee mentions with at least half. The narrower group also requires explicit
  broker language. Compare July 2025–June 2026 with July–October 2024, with distinct early
  and anticipation terms and June 2025 omitted. Absorb apartment, neighborhood by month,
  borough by bedroom group by month, and building size/type by month. The [city announcement](https://www.nyc.gov/site/dca/news/018-25/dcwp-the-fare-act-now-effect)
  establishes the effective date. Both groups face the rule. Historical marketing can proxy
  exposure, but fees paid and the common effect are unknown. Apartment mix, divergent trends
  or differential exit can invalidate the contrast.
* **Replication.** Pair each apartment's first July–October ads in both windows with a stable
  layout. Keep neighborhood × bedroom cells containing both groups. Average differences
  in growth with weights n₁n₀/(n₁+n₀). For a selection stress test trim the larger return
  fraction to match the smaller one within each cell, once from each tail. This requires
  nested selection within cells to bound the always-returning group. It is an assumption
  check, separate from sampling intervals. The 2026 comparison shares baseline apartments
  with the earlier analysis. The 2023–24 placebo uses a separate 2021–22 assignment period.
* **Laundry.** Compare changes over 180–1,461 days within the same apartment, among stable
  bedroom and bathroom counts and less than 0.1 log difference where both sizes are known.
  Keep the previous ad with in-building laundry. Compare the next report of in-unit laundry
  with continued in-building laundry. Absorb building, both endpoints' borough × bedroom
  group × month, and neighborhood × year. The negative lead uses prior growth when two
  earlier reports agree. Different layouts, improvements, reporting effort and regulation
  remain possible confounders. Confirmation on a subsequent ad is a selected sensitivity
  sample. A pure installation effect cannot be separated from a renovation package.
* **Transit.** On the Upper East Side estimate the change per 400 m shorter distance to the
  nearest station after the [January 2017 opening](https://www.mta.info/document/110016#page=80).
  Use straight-line distances to parent stations from the local MTA feed, not travel times.
  Include unit, cross-street band × quarter and bedroom group × quarter effects. Compare
  2014–16 with 2017–19 and refit allowing a differential linear trend. Anticipation, removal
  of construction disruption and spillovers are inseparable. The translated 3 km placebo
  has especially poor overlap. The centered 2.2 km placebo is also reported.
* **Inference.** Normalized sparse least squares removes the joint fixed-effect span after
  recursive singleton pruning. Orthogonality is checked. Cluster sandwich intervals use a
  cluster count correction and t critical values. The report uses neighborhoods, or 400 m
  tiles for transit. Alternative clusters and negative projection weights are recorded in
  JSON. These are pointwise intervals. They do not include specification uncertainty or
  common time shocks. The 499-draw pricing bootstrap resamples buildings in the same months.

The archive can contain later edits, merges and selection based on price. A clock-correct replay
within this snapshot cannot recreate an exact historical information set. To reproduce selection,
read the SQLMesh rules in `pipeline/models/ads/exclusions.sql` and `pipeline/models/analysis/`.
See the [experiment record](../docs/notes/asking-scm-2026-12-12.md) for choices before fitting.
