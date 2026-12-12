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

## First result and decision

The annual rule found 6,779 missing claims in discovery and 6,356 in
reserved buildings. In the latter it agreed on the number of months in
751/784 coded cases, just above 95%. Of these 784 cases, 735 had a coded
12-month term and 705 agreed on both fields. The month count matched
39/39 through 2019, 322/353 during 2020–22 and 390/392 since 2023.
Incentive wording and coded terms are less consistent in the pandemic.

**Reject the first rule.** Both readers supported only 130 of 150 candidates
across 124 buildings, or 90.7% giving each building equal weight. Nine
pairs of readings were both unclear, ten had one unclear and one was
opposed. The 20 unsupported claims span 13 buildings, including templates
with specific start dates or selected units. On 50 rejections both readers
supported eight. [Votes](concession-quality-2026-12-12/votes.csv) come
from OpenAI and Google. We replaced one initial read before joining the
labels because the reader did not compare the candidate amount. We retained
a few objections to generic new-tenant wording despite instructions to
ignore it. This makes the threshold conservative.

The first [isolated build](../../frontier/src/rentfrontier/b0annual.py)
matched the separate screening pass on all 12,823 proposed model inputs
and left every original column intact. It would affect 494 holdouts,
236 in reserved buildings, and no open rows directly. Do not fit that build.

### One refinement before a new independent read

Keep the same thresholds and ask only once more. Apply an additional
[eligibility veto](../../frontier/src/rentfrontier/annual_eligibility.py)
to the first rule's positives. Require an explicit year or 12 months
and discard dates, immediate occupancy, timing restrictions, selected
inventory, applicant restrictions, new tenant language and alternative
terms even where unrelated to the offer. Missing some valid offers is
preferable to inventing a discount. Source confirmation draws 150 new
positives and 50 cases vetoed by the refinement from the reserved fold,
excluding **all buildings** sampled in the first 200 cases. Use these
same fresh buildings for the 95% coded amount check and as the primary
model evaluation population. All first-round buildings remain out of
the primary analysis. If the rule fails, leave it for a later snapshot.

## Refinement result

**Do not fit either version or change rents.** In buildings absent from
the first review, both readers accepted 144 of 150 positives in the
[second sample](concession-quality-2026-12-12/refined.csv). Giving the
125 buildings equal weight gives 96.4%. However, both readers accepted
43/50 of the vetoed cases too. The new veto often drops legitimate
wording alongside a date. It leaves 2,590 missing-field candidates in
fresh reserved buildings. Both rounds use the same rubric.

The independent structured check failed. Only **107/132** coded offers
in those buildings agree on free months, 106 agree on a 12-month term
and just 82 agree on both. One building accounts for 14 of the 25
conflicts, all in 2021 and all advertising one free month versus three
in the coded field. Even setting the building aside, 107/118 is below
95%. All 25 model-row targets reflect the coded discount. This comparison
does not determine which source was accurate at the time. Never take
another discount from the exported net amount. The refined proposal
would affect 105 fresh confirmation holdouts and no open ads directly.
There is no evidence of better predicted rents from these proposals.

### Reproduce locally

After the [identity caches](identity-quality-2026-12-11/snapshot.py),
use the repo Python environment with PYTHONPATH set to frontier/src.
For each tag (archive, fit), run extract.py with the tag, then census.py
with the tag and fold 0. Run screen.py with the tag and fold, first
without the annual option in discovery then with `--annual` for both
folds. Run packet.py followed by votes.py with `--merge` once readers
have finished. Run unconditional.py and repeat the packet and vote
commands with `--refined`. To recount committed results use votes.py
with or without `--refined`, omitting `--merge`. Verify.py checks the
isolated annual build against the direct source scan. Keep the two
review keys and all private text local.
