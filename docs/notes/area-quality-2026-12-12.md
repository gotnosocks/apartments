# Missing apartment area, December 12, 2026

## Before reading the reserved sample

Can the listing's own description supply a missing interior size? Use the
same immutable snapshots, model control and building halves as the
[history audit](identity-quality-2026-12-11.md). This is a retrospective
source correction experiment. The most recent capture may differ from
the first version of an ad. No price or model rank selects a case.

Among 2,867,342 ads in the clean December 11 build, the broad [inventory](area-quality-2026-12-12/inventory.py)
finds 193,883 descriptions with possible area units. 65,569 lack a structured
size. Many measurements describe shared facilities, outdoor space, a room,
a lower bound or multiple available layouts. In discovery buildings alone,
30,760 are missing. The previous strict [interior area screen](archive-outliers-2026-12-11.md)
had good agreement where both fields were observed, but weaker agreement
with a prior listing when the field was absent.

The [candidate](../../frontier/src/rentfrontier/home_area.py) requires a
single measurement near an apartment or layout claim, inside bedroom-specific
bounds. Reject ranges, uncertain totals, multiple units, partial rooms,
outdoor and amenity claims. Discovery disagreements exposed attic and
recreation rooms, alternative units, loft additions and master bedrooms.
The final discovery run gives 3,037 missing-field claims and 18,630/18,852
within 10% on ads with an observed size. Of those, 44 differ by over 30%.
Agreement is only 705/806 within 10% where a missing value has a same-bedroom
earlier size in its history, with 14 off by more than 30%. Neither reference
is ground truth. Do not overwrite a known field, a previous unit or line
estimate, or propagate text sizes to other ads.

### Source checks fixed before confirmation

1. Require at least 98% within 10% of structured size and fewer than
   1% off by over 30% where both are available in the reserved buildings.
   Report earlier-ad agreement separately.
2. Randomly sample 150 positive missing-field ads and mix in 50 plausible
   rejected measurements in the reserved half. Two independent readers
   must agree that the exact number measures this entire apartment's
   indoor space on at least 95% of positives. Insufficient evidence,
   conflicting numbers and disagreements count against this threshold.
   Report by building and test for repeated template failures. Evidence of
   advertising a measurement does not establish true floor area.
3. Only if both pass, consider a controlled onefit trial using this claim
   when the model has no stated, unit or line size. Use the fractional
   control. Keep bedroom medians, ad fields and all historical sources
   unchanged. Keep raw square footage absent on the site. Count all
   affected holdouts in reserved buildings as primary. Require at least
   80 such holdouts, a paired log score gain of two building-clustered
   standard errors and a relative drop of at least 10% in their median
   absolute log error for adoption. Use the same overall guardrails as
   the history study. Commit numerical predictions before a fit.

## Decision

**Do not feed these measurements into the model.** The [held-back
review](area-quality-2026-12-12/votes.csv) failed the source gate.
Among the 150 missing-field candidates, both readers supported 138
(92%, against a 95% minimum). Ten drew two negative votes, one drew
two uncertain votes and one split yes/unclear. Eight of the ten negatives
used loose bounds or approximations such as “roughly” or qualifiers
after the number. Two described a different available apartment. The
other two concerned outdoor or mezzanine area. The 12 cases spanned
12 different buildings. Building-weighted agreement was 91.9% among
142 buildings. No building contributed more than two ads.

The 50 rejected examples help check the cost of abstaining. Both
readers found a valid measurement in six. They agreed against 43,
and one was unclear. The sample tests plausible rejections and cannot
estimate recall in the full archive. OpenAI read both packets, Google
the first and Anthropic the second. The text was price masked.

The structured-data comparison passed. In the reserved half, 18,821
of 19,089 (98.6%) agreed within 10%, 17,260 exactly, and 72 differed
by over 30%. Among 3,086 missing-field candidates, 691 of 784 with a
prior size agreed within 10%, and 20 differed by over 30%. The weaker
results on missing values are precisely why comparison against known
values alone is insufficient.

[Replaying the model's existing size logic](area-quality-2026-12-12/impact.py)
in all 3,118 affected buildings found 5,866 missing-field candidates
in the fractional model. The control already supplies 2,327 of these
from an earlier unit or line. Only 3,395 training rows and 144 holdouts
would receive genuinely new sizes, including just 63 reserved holdouts
and six open listings across both halves. This also fails the minimum
sample size. No Modal spend, ledger edit, new display value or fit.

### Reproduction

Use the local snapshots in [the history study](identity-quality-2026-12-11/snapshot.py).
With the frontier package on PYTHONPATH, run inventory.py for archive
and fit, followed by scan.py for each tag and fold (0 then 1). Run
packet.py to regenerate the masked cases locally. Keep the key away from
readers. Run votes.py to recount the committed decisions or use its
merge option after the local reviews. Run impact.py with the frontier
environment. The fit and archive snapshots have different dates and
coverage. The parser is research-only and its rejected candidate values
must not be used as known apartment sizes.
