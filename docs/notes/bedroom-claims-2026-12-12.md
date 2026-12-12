# Restore missed layout claims in whole-apartment descriptions

## Protocol before confirmation

The [bedroom text reader](../../frontier/src/rentfrontier/b0bedtext.py)
ignores many counts next to an article or a room-level verb. This
protects against descriptions of individual rooms. It also loses
statements such as “a one bedroom with home office” when a unit is
coded with two bedrooms. Investigate a missing text flag only. Do not
overwrite a bedroom count or infer that a room is legally habitable.

Search the full December 11 archive and the frozen December 5 model
snapshot for a count adjacent to the coded one. The [inventory](bedroom-claims-2026-12-12/inventory.py)
uses no prices, ranks or predictions. For the model snapshot require a
missing stated count and no existing layout flag after fractional claims.
A first discovery screen in even-hash buildings identified 874 possibilities.
Exclude descriptions of 20 characters or less and fractional claims.
The [locked rule](bedroom-claims-2026-12-12/scan.py) requires an explicit
count exactly one below the coded number, with either an additional
room or a clear apartment description. It rejects other named counts,
alternative units, conversions, and several room-specific phrases.
Treat the very small opening-only group as exploratory.

Review 90 extra-room cases and 90 other direct claims without opening-only
cases, across distinct odd-hash buildings where possible. Mix in 40
masked comparison ads. Each of two readers sees the same complete text
without rents, candidate count, route, metadata, scores or the other
reader's answer. Ask what layout the offer actually states. Require
at least 95% of a route's sample to have both readers name the same
smaller count as the parser. Unclear, multi-unit and shared cases count
against it. Check concentrated ad copy and negative controls separately.
Reviewers see broker claims, not verified physical layouts. The archive
measurement of language alone includes ads the existing reader covers.

A fit requires at least 100 closed test ads across the two halves for
the qualifying routes on the previously drawn alternate mask. Freeze
the eligibility rule before checking outcomes and keep the original
structured bedroom data in both arms. If coverage is too small, retain
the audit and do not fund this as a standalone trial.

## Results

**Keep both proposals out of the model.** The locked scan found 3,261
extra-room phrases and 3,163 other direct claims in the archive, plus
187 opening-only cases. These include claims the existing reader already
handles. In the fractional model, with existing flags and populated
text counts set aside, the groups shrink to 1,103, 607 and 12. The first
two reach 1,075 buildings and 1,533 unique descriptions in total.
The largest individual building supplies 32 extra-room and 40 direct
claims. The largest repeated text supplies eight and 28 respectively.

The [review](bedroom-claims-2026-12-12/votes.csv) has two readers
per ad, 220 distinct descriptions and 220 distinct reserved buildings.
Four CSV reasons needed comma escaping. No decision changed.
For extra rooms, both readers supported the proposed count on 78/90
(86.7%). For direct claims it was 84/90 (93.3%). Each needed 86.
Some offices are also described as a small bedroom or a numbered room,
and some opening lines disagree with the unit details. The original
reader is right to treat many room descriptions cautiously. In 40
comparison ads where a count could describe an individual room's
features, both readers agreed with the coded total in 33 cases.
They supported one fewer bedroom in just one.

The groups would have reached 97 and 41 closed test cases respectively,
53 and 22 in reserved buildings. One open listing appears in each.
Neither route met the evidence threshold. No price or outcome was used,
no model input was changed and no fit was launched for this rule.

For local replay use inventory.py and scan.py for each snapshot
(`archive`, `fit`) and both building halves (0, 1 for scan.py). Use
packet.py to redraw the review, then votes.py with `--merge` only
after the masked reads. Plain votes.py checks the committed counts.
