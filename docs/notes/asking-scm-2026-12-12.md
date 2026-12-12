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
