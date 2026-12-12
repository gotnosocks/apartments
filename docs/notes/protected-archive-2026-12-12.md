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

Of the new pairs, 46 have a full week or more of overlapping
reported ACTIVE dates. Before reading the ads, take all 46 and
46 deterministic comparison pairs from the same buildings with
a new link, known timing, no such overlap and postings at most
two years apart. Shuffle and apply the earlier masked identity
rubric. Do not infer two different homes solely from the simultaneous
ads. The same unit can be listed by multiple agents at once.

### Link evidence

The [interval check](protected-archive-2026-12-12/links.py)
intersects ACTIVE spells over calendar dates from the final status
history. A spell ends at the next distinct status or last fetch.
Conflicting simultaneous statuses supply no timing evidence.
A seven-day overlap must occur within one continuous intersection.
A full- or half-bath difference counts only when both values are
known. See [pair strata](protected-archive-2026-12-12/links.csv)
for both-new and mixed pairs, separate pages and posting gaps.

Among the 2,774 [histories](protected-archive-2026-12-12/histories.csv)
with a new link, 44 differed in bedrooms, 231 in baths and 45 had
at least a week of overlap. No explicit floor conflict appeared,
but only four new pairs had two advertised floors. In total 306
had at least one such flag. Among 14,382 histories in these buildings
with a pair of retained original ads, 1,439 had a flag on such a
pair. A history can have both kinds of pair. A conflict can reflect
a conversion, different ad conventions or relisting.

The private review list includes every member of a history with
a new pair showing any of these flags, differing page labels or
unresolved timing. That covers 2,115 ads, including 809 additions.
Set aside all 809 in a stricter comparison and keep the original
members. This diagnostic uses final state, so keep the flags out
of any predictor and recheck the cutoff in a time-based experiment.

### File compatibility

PyArrow 24's standalone schema reader interpreted two JSON exposure
columns differently when the file included an embedded Arrow schema,
although batch readers agreed on every value and type. The final
writer omits that metadata as in the DuckDB source. We rebuilt twice,
compared the files byte for byte and rechecked every field. Standalone
schema, Parquet file and batch readers all agreed with their respective
readings of both original exports on PyArrow 24.0.0, 25.0.1 and 26.0.0.

### Masked comparison

The [packet](protected-archive-2026-12-12/packet.py) paired all 46
overlaps with 46 of 682 other new links in those buildings. Two
readers saw the full masked descriptions and selected fields,
including media counts. Both readers judged the same home in 28
of 46 in each group. Neither group had a joint different-home
verdict. The only different-home vote was in the control group.
It cited north versus south exposure and differing bath claims
despite the same 20K label. The [table](protected-archive-2026-12-12/votes.csv)
retains their original judgments.

One reader flagged inconsistent treatment of balcony, terrace and
garden fields. In a [sensitivity check](protected-archive-2026-12-12/outdoor.csv)
we set aside all pairs with differing nonempty outdoor type sets
on both sides, regardless of verdict. That leaves joint support
for 12 of the original 46 overlaps and 19 of 46 controls. A private
balcony claim and a garden listed in building boilerplate need
not conflict. Neither interpretation proves a bad link. There
were only 16 buildings among overlaps and seven among controls.
One building supplied 16 overlaps. The review gives no basis to
promote all links or to split a home automatically on timing alone.
