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
