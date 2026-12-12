# Do similar listings in the same buildings lose discount fields?

### Design before comparing buildings

The [matched windows](next-capture-2026-12-12.md) show fewer
structured offers on a closing page. A building with a distinctive
reporting practice could account for many losses, and the controls
might come from entirely different buildings. Check this explanation
across both archives, keeping the dates separate. The December 12
comparison includes only new final answers. An ad can contribute a
different pair on each date.

Reproduce the published counts on eligible consecutive responses
within one New York calendar day at unchanged gross. Use the original
arithmetic check of the earlier offer. Combine RENTED, DELISTED and
NO_LONGER_AVAILABLE for the terminal group. Exclude pending and paused
ads. Use only ACTIVE controls. Report missing building IDs separately.

Require a terminal ad and an active control in the same building.
Refine the match by requiring both capture dates to agree, then add
the bedroom count, then require the same earlier term and free months.
Use all controls in a matching group. For each terminal ad, subtract
the share of those controls losing the fields from its own zero or
one outcome. Report the mean difference across matched terminal ads,
the mean giving each building equal weight and the range leaving one
building out. Report how many ads and buildings survive at every step.
Do not treat reused controls as independent. Report the largest
building contribution to the lost offers.

Separately join the December 11 groups to the existing protected
experiment by listing ID to count possible training and test exposure.
Verify the frozen role file first. Do not change any training role,
use a later status as a feature, or infer the rent that was paid.
This is an exploratory check prompted by the earlier result.

### Follow-up before checking the actual training labels

Of 113 terminal losses in the original one-day comparison, 109
met the frozen experiment's training criteria. Check how often
their actual model input equals the unchanged page gross, the
earlier advertised net, or neither. Report median dollar differences
from that earlier net, building counts and direct exposure of test
listings sharing the fitted unit within the building. Verify the
source and protected prices agree. Count overlap with the
narrower rule for reviewing terms and with the flag
for last-minute price changes. These are existing ads in every arm.
Keep their observed labels unchanged and report aggregate counts only.

### What the matched cases show

The earlier [archive](offer-overlap-2026-12-12/counts.json) had
113 losses across 79 of 276 buildings with qualifying terminal ads.
The largest contributor accounted for 12 losses. The fresh pairs
had 11 across nine of 37 buildings, at most two in any one building.
Every ad had a building ID. In each archive the one ACTIVE loss
occurred outside the buildings with eligible terminal cases.

Each row adds a restriction to the one above for the same archive.
Counts give losses over matched ads. Differences are in percentage
points. The last column shows sensitivity to omitting each building
in turn. It is not a confidence interval.

| Source and match | Buildings | Terminal | Active | Per terminal ad | Equal buildings | Drop one building |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dec 11 building | 171 | 65/349 | 0/734 | 18.62 | 25.20 | 15.73–19.76 |
| + both dates | 37 | 3/61 | 0/199 | 4.92 | 5.41 | 1.69–5.26 |
| + bedrooms | 32 | 3/51 | 0/93 | 5.88 | 6.25 | 2.04–6.38 |
| + lease and free months | 30 | 1/46 | 0/77 | 2.17 | 3.33 | 0–2.38 |
| New Dec 12 building | 24 | 6/35 | 0/146 | 17.14 | 16.67 | 12.12–18.75 |
| + both dates | 24 | 6/35 | 0/146 | 17.14 | 16.67 | 12.12–18.75 |
| + bedrooms | 18 | 4/25 | 0/62 | 16.00 | 16.67 | 8.70–18.18 |
| + lease and free months | 15 | 3/20 | 0/40 | 15.00 | 13.33 | 5.56–17.65 |

Comparing within a building still shows losses. However, the
December 11 date match keeps only 61 of 511 terminal ads. The
monitor uses each listing's latest answer, so an older closing
has few comparable active controls left in that export. Only one
building accounts for the remaining December 11 losses after all
restrictions, and two buildings account for the three new losses.
This supports keeping both observations. It cannot establish how
frequently a real offer expired or a landlord withdrew a concession.

### What reaches the fit

The [label check](offer-overlap-2026-12-12/labels.json) traced all
109 affected training rows to 75 buildings. On 108 the model input
equals the unchanged page gross. The remaining input matches the
pipeline's chosen gross, which differs from the page price. Every
input exceeds the earlier net. The median gap is **$406 per month**.
Of these ads, 100 pass the [narrow review](exit-terms-2026-12-12.md)
and none is on the final-minute price revision queue. The two checks
therefore address distinct mechanisms in this subset.

Only five open and zero closed test ads share one of those fitted
unit histories. Four of the five have a prior on the narrow review
list. Other homes may still share building effects. Because the
109 ads are in all arms, a membership comparison would leave these
labels in place. Investigate sensitivity to the target separately.
The amount and the small exposure count say nothing about prediction
gains without a controlled comparison.

Run [compare.py](offer-overlap-2026-12-12/compare.py) and
[targets.py](offer-overlap-2026-12-12/targets.py) from the repository
root with the local DuckDB environment and the pinned private files.
The first checks both overall comparisons against their respective
monitors. The second checks the original archive's matching by
pairwise joins and validates the inputs against their recorded hashes.
Neither exports individual listings.
