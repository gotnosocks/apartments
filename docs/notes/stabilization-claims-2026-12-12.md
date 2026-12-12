# What does the ad describe as stabilized?

The November flag review found all 30 sampled positive claims plausible.
The current flag matches "rent stabiliz" or "rent-stabiliz" in copy over
20 characters. A December 11 scan found 66,037 hits, 1,591 other
descriptions with a stabilization stem and 29 potential negative matches.
Among the hits, 6,551 have "rent stabilized building" as the first
matching fragment. This audit tests scope. It cannot determine the
regulatory status of an apartment.

### Predictions before reviews or error comparisons

Use the same ad's latest text only, preserving all other features. Test
two changes independently. Add a missing claim only if the language
names the lease, rent, unit or layout with no caveat. Separate a flag
that modifies only the building, without a second stabilization mention,
from one about an individual lease. Never apply a claim from one ad
to another. Keep building-only evidence available for research. Unit
and building claims may carry similar pricing information.

Use the December 11 archive for a blind read of 120 fresh buildings
per proposed change and 60 other mentions. One ad per building, distinct
masked texts, all from the reserved building half. Two readers per ad.
Require at least 118/120 exact dual confirmations in each proposed
group independently, including valid literal evidence. A direct denial
of the proposed unit claim disqualifies the addition rule. Uncertain
and disputed cases count against precision.

Reconstruct both changes on December 5. On the strict timing fit,
include the resulting change in the unit mean, verified against the
fitted history routine. Compare the existing and changed location on
identical observations with fixed draws. Expect a small gain on added
claims and a loss on deleting building claims. Require 100 affected
closed ads and 30 directly affected, gains above two building SE on
affected and directly affected cases, gains on both halves, lower
median absolute log error and coverage no more than .5 points farther
from 80% before considering a refit. Report both arms even if a
review falls short. These are diagnostic tests, with no changes to
the active model or statement about legal status.

### Coverage before scoring

The [archive count](stabilization-claims-2026-12-12/archive.csv)
has 781 additional unit claims and 6,963 single building mentions.
The [December 5 count](stabilization-claims-2026-12-12/fit.csv)
is 781 and 6,957. The [exposure check](stabilization-claims-2026-12-12/exposure.csv)
on the model sample found 160 affected closed ads for the proposed
addition (88 direct) and 1,196 for the subtraction (598 direct).
There are 1 and 38 affected open ads. The history cross-check caught
seven current claims without earlier training data whose empty
history was initially counted as null. Counting actual earlier rows
made both calculations agree to 1e−12 on every prediction.

### Blind results

The [paired decisions](stabilization-claims-2026-12-12/reads.csv)
cover 300 buildings. Of 120 proposed new claims, 117 received two
unit votes. One reader was unsure about “Renal stabilized” (r106),
“rinse stabilized” (r192) and the phrasing of r261. The addition
fails the 118 threshold. For the existing flag, 118/120 received two
supported building-only votes. A masked token invalidated one excerpt
(r101), and a line break before “Building features” affected the
interpretation of r120. The building group narrowly passed. Among
the 60 remaining mentions, 37 had two unit votes and two had two
negative votes. Coverage is limited.

Two unescaped commas in the raw CSVs (r133 and r220) were restored
to their quote fields after checking the rejoined strings verbatim
against the ad text. No votes changed. The [validator](stabilization-claims-2026-12-12/reviews.py)
checks ID order, safe lengths and literal evidence before scoring.

### Conditional score

With the strict posterior held fixed, [adding the unit claims](stabilization-claims-2026-12-12/unit.csv)
gained 2.57 ± 2.20 nats across 160 closed cases, 1.05 ± 1.98 on
the 88 current ads and 1.52 ± .81 on the 72 history-only cases.
Median absolute error fell 6.91% overall and coverage rose from
69.38% to 71.25%. Both halves gained, but neither the primary nor
the direct comparison met the two-SE criterion. Only one affected
open ad was available.

[Removing the building mentions](stabilization-claims-2026-12-12/building.csv)
lost 25.49 ± 5.86 nats across 1,196 closed cases, with losses in
both building halves. Almost all of the loss came from the 598
current ads (−25.04 ± 5.29). Median absolute error rose 2.50%
overall and coverage moved from 83.03% to 82.69%. On 38 open ads
the change was +.27 ± .64. Keep the model input unchanged. This
flag captures useful advertising language even when the wording
applies to the building. Do not represent it as a confirmed unit
classification. Neither proposed change justifies a fit.
