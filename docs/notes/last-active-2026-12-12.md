# What disappears when a rental leaves the market?

Apartment attributes merge distinct valid records up to the last
ACTIVE answer, when one exists. Flags about the offer can use
every answer. Model inputs from listing codes and several text
readers use the last record of any status. The captures are distinct
payloads, each with a first and last timestamp. The earlier
[description check](description-availability-2026-12-12.md) found
cases where even stable fields accompanied the wrong apartment text.

### Plan

The isolated December 11 build has 27,405 ads seen ACTIVE at least
once. Of these, 16,313 also have a later record in another status.
On December 5 there were 13,378 such transitions. Use *all* such ads
and separate eligibility from the timing test. Count temporarily
off market separately, since the market model treats those ads as
open. Verify both chosen payloads against the answer log and use
each distinct record's last fetch. Require unambiguous ordering.

Within listing, compare coded amenities, photo and plan counts,
reported rooms, base bedroom text, description availability and
existing offer flags. Measure the direction of loss explicitly.
Check for a changed source identity or layout and whether the earlier
ask still describes the final price. Check both snapshots, separating
new transitions from repeated observations. Use no rent magnitude,
model errors or deal ranks to identify cases. Do not substitute
earlier prices, descriptions, terms or bedroom counts. Exposure alone
does not establish that an earlier attribute is true. A small or
concentrated effect merits an audit trail, not an untested override.

### What was lost

[Both snapshots](last-active-2026-12-12/changes.csv) reconcile exactly
to the [answer log](last-active-2026-12-12/captures.py). On December 11,
15,103 of the 16,313 transitions were eligible, including 861 paused
ads. On the eligible ads, at least one [reader](last-active-2026-12-12/measure.py)
changed for 2,653, including 122 paused ads. 2,514 descriptions
changed. Of those, 1,145 went from over 20 characters to at most
20. The base bedroom text reading disappeared on 1,015. Photo counts
fell on 2,276, plan counts on 428 and the private outdoor list emptied
on 111. These counts overlap. Even among the 11,060 with matching
endpoint identity, layout, ask and terms, 1,553 changed at least one
reader output. Of 2,863 eligible transitions newly observed since
December 5, 324 changed a reader and 306 lost photos.

Reader changes need not affect the fit. The [strict timing fit](ask-chronology-2026-12-12.md)
used log photo count, presence of a floor plan, the smaller-bedroom
indicator (including fractional claims), income and sharing flags.
The [comparison](last-active-2026-12-12/exposure.py) checks these
coefficient names against the posterior and reproduces every stored
value for all 11,262 matched December 5 transitions. The [counts](last-active-2026-12-12/exposure.json)
refer to these five direct inputs only. Unit averages and other
features could change too.

* Of 10,615 training ads, 2,011 differed. Of those, 1,572 changed
  only the photo count. 168 lost every photo, 362 lost their plan,
  54 changed the smaller-layout indicator and seven changed the
  income flag.
* Of 646 open ads among the transitions, 92 differed, including
  83 on photos alone. All were paused at the later observation.
* Only one transition was in the closed test, with no change.
  That split cannot measure the predictive value of replacing these
  inputs. The endpoints are observations of the ad, with no proof
  of which images belong to the home. Keep the current inputs.

For reproduction run the extraction once per isolated database
(see `captures.py --help`) and run `measure.py` and `exposure.py`
in the Frontier environment. Keep the raw pairs local.
