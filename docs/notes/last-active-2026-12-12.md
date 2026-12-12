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
