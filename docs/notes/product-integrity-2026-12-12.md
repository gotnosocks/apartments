# Which offers are actually for a whole home?

## Before review, December 12, 2026

Two office listings and one room surfaced when comparing historical
[price corrections](peer-integrity-2026-12-12.md). Resolve product
type separately from which advertised price is right. Neither a price,
a prior model score nor a weekly rank enters the search.

The [November study](nonresidential-2026-11-14.md) found broad business
words unreliable. The [screen](product-integrity-2026-12-12/screen.py)
checks all 2,867,342 fit-ready ads for explicit business, practice,
workplace, parking and room language and for commercial-looking labels.
A broad signal appears in 11,468 records. In the discovery half many
treatment rooms are spa amenities and many garages are optional extras.
[Prioritize](product-integrity-2026-12-12/packets.py) the 601 direct
candidates, including all 122 labels, 59 roommate offers and 115 workplace
matches, then 236 strong opening phrases and 69 remaining explicit
phrases. These categories describe triggers, not conclusions.

Read all 601 with the [rubric](product-integrity-2026-12-12/rubric.md).
Have a different reader review every proposed non-home and room, every
unclear case and at least 15% of home calls, in mixed order. Unanimity
and an explicit statement of what is offered are required for a staged
exclusion. No automatic word rule, no adjudication from rents. Check
direct evidence, overlap with the active ledger, prior audit leads,
holdout membership, sibling histories and listing availability in both
snapshots. Treat the three known examples as discovery even if they fall
in other buildings. Do not extrapolate these rates to all ads or deploy
a change from the queue. Preserve held-out targets and identities.

### Evidence check before combining votes

To separate a reader's judgment from the words supporting it, give all
416 second-pass ads to the one remaining provider with a new order and
new identifiers. This includes 33 random home controls. Require all three
readers to agree for an exclusion, with a supporting phrase of 3–12 words
matching the actual ad and a check for contradictory or live/work offers.
Skip stale text, prior ledger interventions and the previous room queue
selected in an outcome-informed study. Show the original three examples
separately. These readers are language models, not independent sources
for the underlying unit. The same broker copy can mislead all three.

## Result

The [first readers](product-integrity-2026-12-12/reviews.csv) called
299 business, 52 room, 218 home and 32 unclear. Four reasons with
unescaped commas were rejoined without changing any decisions. All 601
identifiers were unique and in order. The second readers agreed on 289
business and 52 room offers. Among the 33 randomly sampled home calls,
28 stayed home, two were called business and three unclear. Disagreements
are a reason to abstain, and this small check cannot estimate recall.

A [third reader](product-integrity-2026-12-12/decisions.csv) agreed on
282 business and all 52 room offers. Ten did not pass the exact-phrase
test. Four overlapped a prior intervention or queue. A conservative
check for competing uses held 89 more, including many legitimate
business offers with negated or contextual housing words. Fourteen had
weak supporting phrases or uncertain use on inspection. For 25 records
a [shorter or more direct excerpt](product-integrity-2026-12-12/spans.csv)
documents an already supported call. None was newly admitted by these
replacements. No new price was inferred.

### An exclusion can split a history

The [dry run](product-integrity-2026-12-12/validate.py) uses the project's
ledger parser and status SQL, with a read-only December 11 database.
Against 217 initial candidates it removed exactly 217 listings, but
changed 24 other piece identifiers. Removing room ad 1363257 eliminated
the first, size-missing two-bedroom observation. A later three-bedroom
ad had supplied size for the first time and a two-bedroom ad then
returned to the earlier piece. Without the room offer those two retained
ads would separate. One mentions a conversion and the other has draft
copy. Leave this history out of the proposed batch pending better evidence.

The [216 staged exclusions](product-integrity-2026-12-12/2026-12-12-proposals.ndjson)
are **176 business and 40 room offers** across 197 buildings. Each excerpt
is present verbatim in both original source snapshots. No proposed ID
has another ledger entry. Both snapshots pass period and bedroom guards,
and a deliberately changed bedroom count goes stale. The proposals
remain outside the active ledger. The date and layout guards cannot
detect an ad whose description alone changed, so recheck the text
against any subsequent build before use.

Rebuilding labels, month deduplication and history pieces for all 5,402
fit-ready rows in the affected buildings reproduced the baseline first.
Removing the 216 added no replacement ads. Every other field was
unchanged apart from 23 renamed pieces in 13 buildings. Among retained
ads no pair joined or separated. Of 23 later ads that lost a predecessor,
12 lost their last earlier observation.

### Relevance to the model

The archive extends beyond the three fitted boroughs. The December 5
fractional dataset includes 169 of the proposals, 155 business and 14
room offers. Six already carry the shared-space flag. The original
split has 166 in training and three held out. No open listing is on
the list. Two of the three examples that prompted review qualify and
the third was held by the competing-use screen. The other 214 are new
to that inquiry. Only eight proposed rows precede a held-out ad in
their own model history on the original split, and four on the alternate
split. This is too little direct exposure to justify a dedicated fit.
Deleting test ads to improve a score would give a misleading comparison.
There is no claim of a measured prediction gain.

### Local replay

Build the private [source caches](identity-quality-2026-12-11/snapshot.py)
for both dates. Run screen.py for each tag, then packets.py. After first
reads, run reviews.py sample, evidence.py, the blinded reviews, reviews.py
merge, scope.py and stage.py with `--check` then without. The batch review
files are local. Use the pipeline environment with `PYTHONPATH=pipeline:src`
to run validate.py with the December 11 database path. This last check
needs the committed proposals and private caches, not the agent output.
