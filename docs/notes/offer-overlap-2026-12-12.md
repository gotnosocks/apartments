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
independent, narrower rule for reviewing terms and with the flag
for last-minute price changes. These are existing ads in every arm.
Keep their observed labels unchanged and report aggregate counts only.
