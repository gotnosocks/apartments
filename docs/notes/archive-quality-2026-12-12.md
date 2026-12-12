# Rental archive quality review, December 11–12

**Use the protected sample for the next membership experiment. Keep the
current model and rankings.** The sample adds 7,640 ads that were
excluded for mentioning furnished outdoor space and removes 325
reviewed offers for businesses or individual rooms. Every field and
history assignment of the 2,867,017 other original listings stayed
the same. The net gain is **7,315**. No fit has used this exact
combination. No shared catalog, corrections ledger or website changed.

The screen began with [all 2,867,342 eligible listings](archive-outliers-2026-12-11.md)
across the archive, including New Jersey. We used both tails and
ordinary comparisons within neighborhood, year and bedroom groups.
Model tests use the Manhattan, Brooklyn and Queens subset unless
indicated. The weekly Deals list is a downstream ranking check.
The work used OpenAI, Anthropic and Google reviewers. Masked readings
are evidence of what the ad claimed. They cannot establish a lease,
legal status, or physical layout.

## Which data to use

| December 11 data | Rows | What it establishes |
| --- | ---: | --- |
| Original export | 2,867,342 | Common starting point for the archive comparisons |
| [Outdoor furnishing correction](furnishing-2026-12-12.md) | 2,875,718 | Both readers agreed on amenity-only wording in 200 of 200 confirmation ads. Full selection also displaced 109 incumbents. |
| [Broader candidate](archive-changes-2026-12-12.md) | 2,875,393 | Removes 285 nonresidential and 40 room offers. A clean rebuild matched the incremental rows, ads and records byte for byte. |
| [Protected comparison](protected-archive-2026-12-12.md) | 2,874,657 | Restores displaced incumbents and defers additions connected to changed histories. Independently reproduced. |
| [Three-borough model input](market-replay-2026-12-12.md) | 2,729,578 | Full build check using the **broader** candidate. Contains 8,538 active and 1,278 paused listings. |

The broad candidate changes 55 links among surviving ads, all due
to the furnishing correction. Ten of the 21 lost links were read
as the same home by both reviewers. The smaller sample avoids this
problem. It also introduces 10,695 new links. Set aside the 809
additions on the [history review list](protected-archive-2026-12-12.md)
in a sensitivity check. Keep identical test ads and price targets.
Recompute the training cutoff for each held-out history.

The local handoff is in `output/quality-candidate/README.md`.
The [protected builder](protected-archive-2026-12-12/build.py)
and [verifier](protected-archive-2026-12-12/verify.py) take a
destination directory. The [ledger proposals](record-guards-2026-12-12.md)
pin the complete source records. Recheck them on a new capture.
Three other proposals were withheld because their records changed.

## What changed in the pipeline

* The shared [furnishing parser](../../src/apartments/historical_dataset.py)
  distinguishes a furnished roof deck from a furnished home. Structured
  furniture evidence and competing claims still count.
* [The baseline builder](../../frontier/src/rentfrontier/b0data.py)
  resolves prices from the chosen catalog's versioned tables.
  [Feature readers](recaptured-records-2026-12-12.md) account for
  repeated payloads. [Partial builds](market-replay-2026-12-12.md)
  run each requested step. The [three-borough command](mbq-candidate-2026-12-12.md)
  reproduced every field of the December 5 fitted sample.
* [Market verification](market-freshness-2026-12-12.md) reports how old
  open records are. Two historical collections reused all prior ACTIVE
  answers while adding fresh listings. On November 30 that affected
  6,714 eligible ads across the archive. A
  [separate missing-answer check](missing-answers-2026-12-12.md)
  found 124 retained listings with repeated missing replies over
  multiple days and at least a week since a record.
* The [new outcome tool](../../frontier/src/rentfrontier/market_outcomes.py)
  preserves the original split and features, then appends later
  evidence in an evaluation file. It gives each unresolved case a
  reason and withholds the outcome. The [six-date comparison](frozen-market-2026-12-12.md)
  found 757 of 10,511 December 5 open ads would enter training if
  reconstructed from the December 11 archive. A calendar replay
  answers a different question from scoring a frozen forecast.

## Why the definition of price matters

Only 1,467 December 5 open listings passed the follow-up checks
across five boroughs. Of 1,383 scored in the three-borough fit,
214 net asks rose and 49 fell. Among the increases, 69 lost
structured discounts at fixed gross. A further 106 had a changed
gross ask with an edit in the final minute and no revised price
seen on an active page during follow-up. These are disjoint groups.
Neither observation proves what a tenant paid.

Across the full archive the [offer audit](exit-terms-2026-12-12.md)
found 540 of 2,474 eligible transitions away from ACTIVE lost all
three discount fields at unchanged gross, versus one of 2,033
staying active. In a narrower set of 310 the median implied
difference was $388 per month. Separately the [exit timing audit](exit-prices-2026-12-12.md)
queued 78,513 revisions for review. On December 5 the later targets
on 109 final-minute cases scored 52.92 nats better while the other
1,274 lost 53.61. The total masked the difference. Retain both
observations in evaluations. Do not automatically restore discounts,
reverse revisions or use the review flags as predictors.

## Controlled fits and budget

The Modal ledger settled **$35.39 of $40** including earlier work.
The remaining $4.61 is below the $5.95 reservation used for a further
controlled fit. The 12 attempts include one failed staging attempt
and one fit that missed convergence. No spend was reserved at handoff.
Positive gains below are paired total log predictive density in nats.
Uncertainty is one building-clustered standard error. Samples differ
across studies. Do not add gains across rows.

| Test | Modal | Result and decision |
| --- | ---: | --- |
| [Bathroom edits](bath-history-2026-12-11.md) | $2.80 | 110 edits in the trial. Closed bathroom flips lost 4.76 ± 1.69. Six edits later vetoed, 104 remain staged. |
| [Fractional bedroom claims](archive-outliers-2026-12-11.md) | $0.25 + $2.85 | First staging failed. Retry gained 21.38 ± 5.57 on 185 confirmation cases. Top-100 membership unchanged. |
| [Split bedroom histories](identity-quality-2026-12-11.md) | $2.90 | +387 ± 32 on 1,409 affected listings. Overall 80% interval coverage fell from 79.84% to 79.48%. |
| [Revised history rule](layout-history-2026-12-12.md) | $2.75 | Maximum split R-hat 1.01014 exceeded 1.01. No scores used. |
| [Timing control and strict cutoff](ask-chronology-2026-12-12.md) | $3.55 + $3.42 | Withholding 1,514 late histories cost 657 ± 39 on 1,500 affected closed ads. Used as a research control. |
| [Heat included](utilities-2026-12-12.md) | $3.46 | +62 ± 6 on marked closed ads but −49 ± 8 elsewhere and −3 ± 1 on marked open ads. |
| [Opening ask only](opening-ask-2026-12-12.md) | $3.36 | +251 ± 36 over withholding, affected coverage 70.93%. |
| [Recovered histories](furnishing-2026-12-12.md) | $3.32 | Earlier trial with 7,305 training additions gained 13.47 ± 7.75 on 311 exposed cases. Missed two standard errors. |
| [Last price before cutoff](predecessor-cutoff-2026-12-12.md) | $3.44 | +474 ± 36 over withholding. Affected coverage fell from 76.87% to 74.20%. |
| [Fractional replication](fractional-replication-2026-12-12.md) | $3.29 | +8.93 ± 4.49 on 178 confirmation cases, median absolute log error down 14.13%. At 1.990 standard errors this missed the specified minimum of two. Keep optional. |

The replication uses separate held-out closed histories, with
overlapping buildings and training data. [Setting aside last-minute
test revisions](exit-prices-2026-12-12/sensitivity.csv) leaves both
fractional decisions unchanged. The next useful comparison is a
prospective one on newly captured listings. Keep a frozen control,
report coverage on affected homes as well as the archive, and report
outcomes separately by last observed active ask and terminal ask.

## Rechecking the handoff

Run the [artifact check](archive-quality-2026-12-12/check.py)
from the repository root in the local Python environment. Compare
the JSON it prints with the [recorded digests](archive-quality-2026-12-12/artifacts.json).
It checks the original December 5 and 11 exports, the isolated
candidate and its records, the protected table, six review queues,
both three-borough model inputs and seven sets of outcome labels
(six dates, including two November 23 builds). All rejected outcomes
must have neither an amount nor an exit date. The review queues
refer to different source snapshots, as shown in the JSON. Do not
combine them as a corrections file.
