# Recover explicitly advertised floors for homes with missing floor data

## Before confirmation, December 12

The December 11 archive contains 2,867,342 rows. A floor inferred
from the unit label appears on 1,733,640 and an explicit source floor
on 25,177. The latter already includes several description patterns,
so agreement there would not give independent evidence. The remaining
1,108,525 consist of 982,648 unresolved or conflicting labels, 112,183
labels above the captured building height and 13,694 two-digit labels
without a recorded building height.

Aim to fill an unknown model input for this ad only. Never change a
known floor, infer physical height or change a building's estimated
height based on text. Restrict to unresolved labels, exclude names
that imply a garden, lower level or penthouse, and require a positive
captured building height at least as large as the claimed ordinal.
Use only statements about this unit. Do not infer floor from flights,
walk-up wording alone, views, amenities or top-floor marketing.

The [screen](floor-claims-2026-12-12/inventory.py) identified 139,339
unresolved labels with possible floor wording. In even-hash buildings,
prior ads of the same fitted unit with distinct long or short copy on
the same page agreed exactly on 92–93% of direct, subject and location
claims, compared to 86% for walk-ups. The initial discovery pass included
flights and unknown building heights. It misread “forty second floor”
as 2. Exclude those compound numbers, flights, and plural inventory
claims before testing on odd-hash buildings. Do not use prices or errors
for the decisions.

### Checks

Use the three remaining routes in [claims.py](floor-claims-2026-12-12/claims.py).
For each, require 95% agreement on a masked sample of 100 different
buildings with unknown floor. Both readers must give the claimed
ordinal for the advertised unit. Count ambiguity and disagreement as
failures. Include 60 comparison ads with other floor mentions. Use
direct descriptions of an apartment, statements about the subject's
floor and location phrases as separate groups. The extraction test
measures what the ad states. It cannot validate the broker's accuracy.

On the reserved archive half, compare each route against usable unit
label proxies and against earlier descriptions of the same apartment
on the same page with different copy. For label proxies require at
least 95% agreement within one floor. For prior descriptions require
at least 90% exact agreement and 97% within one floor. Report group
sizes. No physical-floor claims. A model trial requires at least 500
affected closed ads across the two halves of the alternate test draw
and at least 100 affected ground-floor or fifth-floor-and-up ads.
Keep scope to actual newly observed floors and the existing mean
columns. Predictions and design checks must precede any fit.
