# Can the archive improve without reassigning existing histories?

### Design before computing membership

The broader [private candidate](archive-changes-2026-12-12.md)
has 325 verified removals and 8,484 direct recoveries. The furnishing
parser corrected an actual exclusion error. However the subsequent
unit-month competition displaced 109 incumbents, and some changes
to the grouping of retained listings look questionable. Avoid
confounding those changes with adding back missing observations.

Prepare an independent **research sample** on the same December 11
source. Subtract only the [325 reviewed exclusions](record-guards-2026-12-12.md)
from the original rows. Keep every other original tuple intact.
Allow a recovered row only if it was excluded for furnishing on
the original feed, its flag cleared on the same source answer,
and the full candidate actually selected it. Use that exact row.

Quarantine every addition connected to an incumbent lost from the
candidate, including the 325, an indirect addition, or a changed
identifier on any incumbent. Connect rows within a building by any
shared page, canonical unit, relist, label or split identifier of
the same type, on **either** build, transitively. This deliberately
sets aside renumberings too. Do not use rent amounts, residuals,
scores or ranks for selection. Do not carry labels across dates.

Check that every incumbent row other than the 325 remains identical
across every column. Require unique listing and unit-month keys and
identical membership of surviving historical pairs. Check every added
row against the candidate and every identifier on the added histories
against both builds. Reproduce from pinned inputs and report how many
rows and buildings remain. This is an archive for testing the effect
of changing membership. It has no live catalog entry, no fit, and no
claim that any recovered row is safe for an earlier time split.

### Result

The [builder](protected-archive-2026-12-12/build.py) recovered
7,640 of 8,484 direct additions in 429 buildings. It set 844 aside
along with the one indirect addition. Of the additions, 34 appeared
ACTIVE and one temporarily off market. The original 109 displaced
listings all remain. Subtracting the 325 exclusions gives **2,874,657**
rows, a net increase of 7,315 over the December 11 input.

The [independent check](protected-archive-2026-12-12/verify.py)
traversed the graph of each building in Python, separately from the
SQL used for selection. It found the same additions. The check
compared every column of all 2,867,017 incumbent survivors to the
original, and every column of the additions to the isolated candidate.
All compared equal in source order. There were no duplicate listings
or repeated unit-months. All 2,974,891 surviving incumbent pairs
therefore retain their history links. The additions introduce 6,977
links to incumbents and 3,718 links to other additions. This says
nothing yet about how reliable the *new* links are.

A second run reproduced both files byte for byte. See the
[digests](protected-archive-2026-12-12/verified.json). Run the
builder with a new destination, then the check with that destination.
The pinned source exports and local ledger proposals are required.
Keep the result separate from both pipeline catalogs.

### Next check before inspecting the links

Check all newly created history links for inconsistent unit labels,
conflicting floor or layout facts, and simultaneous ACTIVE exposure.
Compare to all retained incumbent links in the same buildings.
Separate same-page from cross-page cases, and pairs within two years
from those farther apart. Do not equate a longer time on the market
with a second active listing. Require an intersection of independently
reported ACTIVE intervals and flag only intersections of seven or
more calendar days. Count the histories, not only pairs. Repeat
listings and building templates make such pairs dependent. Preserve
the main study as specified and supply separate, optional holdouts
for potential history ambiguity.
