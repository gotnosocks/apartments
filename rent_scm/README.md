# A conditional structural model of asking rents

Open [the illustrated report](report.html) for the findings and an interactive sensitivity analysis.
This package is independent of the serving code. It uses no prior rent model, prediction table,
feature matrix, tuned prior or saved split. It leaves the site's estimates and deal scores alone.

## Running the model

From the repository root, use Python 3.12. Install in a dedicated environment.

```bash
uv venv .venv --python 3.12
uv pip install -r rent_scm/requirements.txt
.venv/bin/python -m pytest rent_scm/tests -q
.venv/bin/python -m rent_scm --scenario fee_explicit --base 3500
.venv/bin/python -m rent_scm --scenario laundry --base 3500 --bias .01
.venv/bin/python -m rent_scm --scenario station_trend --base 3500 --dose .5
```

These examples run without a cloud account. The checked-in results suffice for those group contrasts. A dose of one is a full comparison
(400 m for the subway). Use −1 for a reversal under the constant effect assumption. Bias is
an assumed *log* difference between groups from other causes, per full dose. The CLI subtracts
it from both price coefficients. The reported confidence intervals capture sampling variation
conditional on those assumptions.

For an individual ad, use the fitted model directory at `data/model/scm/state` or pass
`--model DIR`. The downloadable bundle contains the fitted weights, calibration and the
July–December replay in that layout. Use any listing ID from the replay. This example
takes the first row without choosing on price or error.

```bash
listing=$(.venv/bin/python -c 'import pandas as pd; print(pd.read_parquet("data/model/scm/state/predictions.parquet", columns=["listing_id"]).iloc[0,0])')
.venv/bin/python -m rent_scm --listing "$listing"
.venv/bin/python -m rent_scm --listing "$listing" --set-opening 4000 --pass-through .5
.venv/bin/python -m rent_scm --listing "$listing" --observed --scenario laundry_plain
```

Default output summarizes 50,000 paired draws. `--observed` conditions on the two known
prices so its quantiles coincide. It answers a retrospective question. A named scenario
transports a group comparison to the selected baseline. Verify that the apartment and exposure
are relevant. For example, the subway contrast applies to a specific opening on the Upper East
Side, and a laundry change requires a prior in-building laundry report. The CLI allows a
hypothetical baseline, including outside those populations, and labels the extrapolation.
Applying a response to the same shocks is a rank-preserving assumption. It does not recover
an individual treatment effect from observed data.

## Forecast a new batch

With the prepared panel and trained state model, run the following command to price
one new day of ads. The date must be after the calibration and validation periods.
The script discards the archive from that date onward and withholds unclosed net prices.
The output includes both sets of predictive quantiles and the probability of no price
change. Supply a Parquet file with the columns in `rent_scm.forecast.INPUTS`, using
the panel schema, including its borough-prefixed area keys. Leave out prices, status,
closing dates and capture dates. Preserve the original integer bid and uid for a
known building or apartment. Assign unused positive IDs to new ones. Prefer a recent
archive as the history filter cannot observe intervening conditions.

```bash
.venv/bin/python -m rent_scm.forecast --ads new_ads.parquet --out predictions.parquet
```

Omitting `--ads` runs the blind July 1 check against the saved replay. The [stored check](results/verification.json) matched all 839 rows exactly. On Modal,
`python -m rent_scm.remote --variant masked` runs that same check. The command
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
.venv/bin/python -m rent_scm.prepare
.venv/bin/python -m rent_scm.effects
.venv/bin/python -m rent_scm.transit
.venv/bin/python -m rent_scm.replicate
```

For a full local rebuild, use a machine with at least 32 GiB of memory. The following
recipe reads only the development prefix for learning. Use an empty work directory for
new fits. The portable bundle does not include the raw training panel.

```bash
.venv/bin/python - <<'PY'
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
.venv/bin/python -m rent_scm.evaluate freeze
.venv/bin/python - <<'PY'
from rent_scm.prepare import WORK
from rent_scm.train import TEST_START, replay
for name in ('minimal','full','state'):
    folder = WORK/name
    replay(WORK/'panel.parquet',folder,TEST_START).to_parquet(folder/'predictions.parquet',index=False)
PY
.venv/bin/python -m rent_scm.evaluate test
.venv/bin/python -m rent_scm.replicate --heldout
```

For the Modal path used here, substitute these steps after preparing the input and estimating
the contrasts. Requires a configured account. Each call uses one ephemeral CPU container.
The launcher makes a conservative $3 reservation per call in the local run ledger before
submitting. It refuses to reserve above $95 in a work directory. Actual billed usage can be
checked with `modal billing report --for today -r h`. Cloud reruns incur new costs.

```bash
uv pip install modal==1.5.5
for mode in minimal full state; do
  .venv/bin/python -m rent_scm.remote --variant "$mode"
done
.venv/bin/python -m rent_scm.evaluate freeze
for mode in minimal full state; do
  .venv/bin/python -m rent_scm.remote --variant "$mode" --score
done
.venv/bin/python -m rent_scm.evaluate test
.venv/bin/python -m rent_scm.replicate --heldout
```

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
