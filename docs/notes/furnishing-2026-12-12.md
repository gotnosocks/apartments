# When the roof deck is furnished

## Protocol before checking reserved buildings

The historical data chain and API pipeline exclude a listing if any
valid capture has a furnished feature, a positive furnished rent, or a
positive description match. The last check treats “fully furnished
roof deck” the same as “fully furnished apartment”. The November 21
text screen tested a flag on *kept* records. This study starts with
all 3,223,561 exported ads, including those never seen by a fit.

On December 11 there were 110,361 furnishing flags. Of these, 21,049
depended on text alone. For 20,435 the ad had a usable identity and
no other exclusion reason at this stage. This does not guarantee
eligibility after unit-month selection or other checks. The
[capture census](furnishing-2026-12-12/excluded.py) finds some
differences between the exported distinct payload count and the
table's record count. Resolve these against the pipeline before
counting actual recovered rows.

The even-hash discovery buildings have 5,721 candidates in 233
buildings under the [frozen rule](furnishing-2026-12-12/rules.py).
Ignore “fully furnished” immediately modifying a specific outdoor
amenity only if no other furnishing signal survives in that description.
Preserve the usual trigger for every other record. Require no structured
flag, including furnished rent, on any record. Also look in the opposite
direction at retained ads which say “furnished only” or similar. They
will need their own evidence before any change.

### Masked confirmation

Use odd-hash buildings and two independent readers per ad, blind to
price, cohorts and decisions. Read every distinct capture text for
each sampled excluded listing. Draw 150 different buildings, one
candidate each with distinct copy. Then sample 50 more candidates
uniformly by ad among the rest to represent common templates. Mix in
up to 80 retained ads with possible mandatory furnishing and enough
other excluded text matches to reach 300. Do not select on rents,
ranks, confidence, model errors or simulation results.

For a change to the positive text rule require at least 98% paired
agreement with amenity-only on each of the two candidate groups and
zero readers finding explicit mandatory furnishing of the apartment.
Treat uncertainty as a failure. Check the opposite direction only as
a separate diagnostic, with 98% of double reads requiring the home to
be furnished before considering a general rule. The control group is
not a random sample of all exclusions. This is evidence about text,
not the property's furniture inventory.

If eligible, run the real parser and pipeline checks in isolation.
Report direct transitions, collisions, changed histories, geographic
concentration and model reach before deciding on a paid fit. Avoid
counting gains from changed test labels or evaluating on ads added by
the rule. Never change the running service or shared pipeline tables.
