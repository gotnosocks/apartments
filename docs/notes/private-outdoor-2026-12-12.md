# Private outdoor space in uncoded listings

The [November screen](text-columns-2026-11-21.md) found weak evidence for
a broad text indicator. The opening-ask misses again suggested outdoor
space. The current model uses past means of the structured private
outdoor feature and its subtypes, including today's own code. Measure
the impact of replacing a missing general code with a narrow, same-ad
placement. Do not infer an outdoor type, change the early listings
from later ones or borrow a test ad's evidence for another listing.

On the discovery half, “private” often describes a building's garden,
a nearby courtyard or another unit. Limit the rule to a singular
balcony, terrace, patio or yard connected to a dwelling or room, or
a direct claim opening the ad. Exclude shared, selected-unit and
optional language, secondary structured outdoor codes and ads with
more than one projected record. On the December 5 input 4,827
candidates have none of the seven fitted private outdoor codes.
Use 160 connected offers, 80 opening claims and 60 other screened
ads from distinct reserved buildings. Two readers independently
classify every ad and return exact excerpts, with prices, codes,
ranks, splits and identity removed from the packet fields. Require
at least 157/160 and 79/80 dual private judgments respectively and
no confirmed shared-only or unavailable offer to pursue that group.
This measures stated availability only.

### Conditional location check specified before scoring

For every held-out listing compute the increase in the mean of the
general outdoor code. The numerator is the number of qualifying
uncoded placements in that ad and strictly earlier UTC days in its
training history. The denominator counts the ad and all such training
listings. There are 574 affected closed (62 with a new claim in the
current ad and 512 with history only), 28 active. Compare the
increment against the model's own past-means implementation before
scoring. With the frozen timing-control posterior move the location
by that increment times the stored coefficient in each draw.
Keep the uncertainty, history fit and every other effect fixed.
A full refit would also change training and the change-count markers.

Expect a small positive change of 0–8 nats, concentrated in the 62.
Require a gain over two building-clustered SE with lower median
absolute log error in the 574, positive results in both halves,
and no more than one percentage point increase in distance from
80% coverage. Require both evidence checks before a paid trial.

### Correction before scoring

The independent comparison to the model's `past_means` caught 326
missing increments. When no predecessor had a non-null route, the
conditional count over the left join was null. Adding the current
claim to that null dropped the ad. Counting rows with a filter gives
zero in this situation. Now all 226,320 increments agree with the
model's implementation to absolute tolerance 1e−12. There are **888
closed** (376 own, 512 history only) and **40 active** cases. Use
these corrected groups and retain the forecast and criteria above.
Neither the evidence rule nor any fit input changed. One heading
(o103) has only two unmasked words before a masked area. Count this
against the evidence threshold, even if both readings favor it.

### Blind evidence

[Paired reads](private-outdoor-2026-12-12/reads.csv) agree on private
space for 158/160 directly connected claims. Both readers found ads
o005 and o076 ambiguous because the claim could describe a different
unit. The connected rule met the evidence threshold. Among headings,
79/80 received two private votes, but both quotes for o103 contained
only two words. With o103 held out and o038 disputed, 78/80 meet the
evidence rule. The heading group fell short. In the 60 controls,
48 received two private readings and four received two clear negative
readings. One ad compared a nearby park to having one's own outdoor
space. A conservative screen misses real claims. This evidence does
not support the pooled refit. Retain the planned conditional location
comparison without using votes to select individual rows.

### Conditional comparison

The [fixed-coefficient check](private-outdoor-2026-12-12/fixed.csv)
matched the starting design on all 226,320 predictions. Of 888 affected
closed ads, 419 scored better. The net change was −5.73 ± 4.45 nats
(building SE), negative in both building halves. Median absolute log
error rose 4.15% and 80% coverage moved from 78.94% to 80.29%.
The 40 open ads changed by +0.05 ± 0.92 nats.

A current claim (376 closed ads) gained 1.99 ± 3.53 nats with median
error up 3.89%. Changing just an earlier ad (512) lost 7.72 ± 2.68,
with median error up 3.91%. Even the 822 cases linked to a specific
unit without relying on headings lost 6.21 ± 4.30. Evidence that an
ad offers private space does not establish that the existing model
values a newly filled field correctly. Leave the feature unchanged
and skip the pooled fit.
