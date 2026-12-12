# Which historical ads changed between builds?

Run [row_changes.py](../../ops/pipeline/row_changes.py) with two completed
rows paths in the pipeline environment. It verifies file digests, counts,
membership and listing keys, compares every field, and counts pairs of
ads that share a history on the intersection of both builds. This
distinguishes renumbering from changed membership. A matching response
ID means the final source answer for the ad is the same. Earlier
answers, related listings or code can still change. The optional
`--queue NEW.csv` lists IDs and field names for private review.

### Three full comparisons

* [December 5 to December 11](archive-changes-2026-12-12/refresh.json).
  Among 2,864,793 common rows, all 1,731 latest ask changes, 361
  free-month changes, 13 full and four half-bath changes came with
  changed responses. No bedroom counts changed. Of 376 changed ads
  with the same response, one entered and eight left the rows.
  Changes on survivors were confined to relist, label and split IDs.
  Three old pairs separated and one joined. 2,970,694 pairs remained
  linked. This comparison spans both a refresh and a code change.
* [December 11 to private candidate](archive-changes-2026-12-12/net.json).
  All 9,880 affected ads have the same response. The
  [outdoor furnishing fix](furnishing-2026-12-12.md) recovers 8,484
  directly and one indirectly, with 109 displaced. The
  [guarded proposals](record-guards-2026-12-12.md) remove 325.
  The net gain is 8,051. No ask, term, physical attribute or location
  changed on any of 2,866,908 survivors. Of the 934 changed split
  identifiers, many simply renumber. There were 21 lost and 34 gained
  links among surviving ads, alongside 2,974,620 retained links.
* [Outdoor fix to guarded candidate](archive-changes-2026-12-12/guard.json).
  All 2,986,714 previously linked pairs of surviving ads stay linked.
  None join. The changes in survivor links above come entirely from
  the effect of the furnishing correction on history construction.

### Before reading changed links

Check all 59 link transitions above, plus 30 unchanged linked and
30 unchanged unlinked pairs from the same buildings as the candidate
transitions. For controls match on bedrooms and, for unlinked pairs,
known floor. Randomize the order, hide the price, old and new grouping
and reason for sampling. Use the [identity rubric](identity-quality-2026-12-11/rubric.md)
and two independent readers. Separate agreement with each build
from disagreement and uncertain evidence. These are dependent pairs,
often from a single history. Do not extrapolate defect rates, use the
controls as truth, or change identity assignments from this exercise.
