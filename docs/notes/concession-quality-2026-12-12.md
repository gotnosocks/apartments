# Restoring free-rent information, December 12, 2026

## Design before confirmation

Can we recover a missing rent incentive as a model input without changing
the listing's target? The source problem is historical. The
[existing parser study](free-months-text-2026-11-13.md) documented a
large set of uncoded text offers and [the earlier archive audit](archive-outliers-2026-12-11.md)
found that the monthly ask might already reflect the discount. A second
discount would fabricate deals.

Use every fit-ready ad in the December 11 source snapshot. Use the
fractional-bedroom control and the same December 5 onefit rows as the
[identity study](identity-quality-2026-12-11.md) for predictive checks.
Use the same building hash split. Discovery and confirmation are specific
to this question and have been used for unrelated research.

### Narrowing the candidate

On the discovery half alone, the [existing parser](../../frontier/src/rentfrontier/b0freetext.py)
found 55,818 exact offers with net language. Our [screen](../../frontier/src/rentfrontier/net_months.py)
requires a single exact offer, explicit net wording, no competing gross
price basis or qualifying language caught by the exclusions, and half-month
steps from 0.5 through 4. It substitutes fixed placeholders for currency
and large numbers before interpreting that offer. This is evidence about
the advertised incentive. It cannot establish whether a particular dollar
figure is payable or whether the actual lease honored it.

Discovery found 31,135 uncoded ads this way. Of those, 24,232 predate
2020 and only 81 are from 2023 onward. Of 1,910 with structured free
months, the value matched in 1,803. Grouped by the existing parser's
term reading, 974 of 997 explicit twelve-month offers matched, compared
with 7 of 31 two-year offers. A two-year deal may be advertised with
the total free months and entered as an annual equivalent. Do not mix
different terms. Require **an explicit 12-month term in the masked text**
and both structured fields absent. Never overwrite even an explicit zero.
Do not infer a lease length, use a price to decide applicability or change
the rent. Leave the website's terms and the ledger alone.

### Locked checks

* Check the text amounts against observed months in reserved buildings.
  Require 95% exact agreement or higher, with separate agreement on
  lease length and a breakdown by era. These fields can disagree with
  the offer, so also read missing cases.
* Randomly select 150 missing-field candidates in the reserved half,
  with 50 rejections mixed in. Require both blinded readers to support
  the count and 12-month rental offer with net wording on at least 95%
  of candidates. Count uncertainties against the rule. Report by
  building and inspect repeated templates. No selection by rent,
  model score, ratio or weekly rank.
* If supported, change only the input to the existing ad:months_free
  feature, and let its existing derived features update. Keep the
  source terms, monetary target, model formula, split and settings fixed.
  Require at least 100 affected reserved holdouts for a paid trial.
  Primary is every directly filled holdout in the reserved half. Use
  the same adoption thresholds as the history study, including a
  10% relative drop in primary median absolute log error, a two-clustered-
  standard-error gain in primary score and overall safeguards. Report
  ancillary results by period and both tails. Commit fit predictions
  before launch.
