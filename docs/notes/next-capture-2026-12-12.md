# Check the next capture without revising the frozen archive

The scheduled refresh started during the study. Use its first
completed December 12 export, keeping the original market, recovered
sample, proposed exclusions and timing rules frozen before inspecting
the new rows. Read existing files only. Do not run a refresh, change
a shared table or alter a ranking.

* Compare the original December 11 and December 12 exports across all
  regions. Count membership, prices, layout changes and pairs of
  surviving ads that changed histories. Check catalog provenance and
  separate changes in code or collection scope from listing changes.
* For the 325 proposed exclusions check the entire latest stored
  record, date and bedroom count, as well as current eligibility.
  Separately check the 7,640 recovered ads for new records and new
  reasons for exclusion. Never inherit a prior exemption on a changed
  record. Recheck the 124 ads flagged for repeated missing replies.
  Unchanged stored data alone does not establish current availability.
* For December 11 open ads report new observation coverage using
  the [frozen outcome protocol](frozen-market-2026-12-12.md). For
  December 5, distinguish new evidence from revisions to the prior
  follow-up. Check fresh transitions against the original December 11
  market and ads. Do not use an updated calendar to replace the split.
  A one-day gap can miss most of the outcomes.
* Recheck structured discount loss on new answer pairs first seen
  after the prior export, calculating the numerator and denominator
  under the same eligibility rules. Separate refreshed and unchanged
  responses, and do not count an old offer again as confirmation.
  Keep stored asks and exposure flags outside predictive inputs.

All results here are data checks. No new fit or use of live ranks.

### Rebuild decision before running the new candidate

All 325 exclusion guards still match. Of 7,640 recoveries, 38 have
a different source record. Do not reuse a prior listing decision or
assume the same eligibility. Run the parser and reviewed exclusions
in a separate state directory on the new source. Match the export
manifests and record bytes against the new unmodified build. Apply
the original protection rule again on the new pair, without tuning
any thresholds, and independently verify fields, grouping and counts.
Report retained and dropped recoveries, new IDs, all displacements and
any changes among surviving histories. Keep the December 11 assignments
on the original date. Do not reuse them on December 12.

### Timing sensitivity before reading individual exit timestamps

Only five of 10,327 open ads from December 11 passed the strict
next-day outcome check. The date rule rejected another 306 at the
exit check. A page collected in the morning can change later on
the same day. Count the additional outcomes supported by a strictly
later timestamp, reporting these separately from the original rule.

Use the earlier pipeline catalog's completed build time as a source
cutoff. Require the first collection to precede it, a later capture
on a later New York day, the terminal departure strictly after the
cutoff, and every other original check. Require one uninterrupted
active episode with its start no later than the open answer. Check
the exit instant against the recorded New York date, reject ties,
and reject edits dated beyond the exit. Apply this comparison to
December 5 as well. Count differences between two follow-ups of the
same cohort including any retracted outcomes. Do not infer the time
a forecast was generated from the build time, or availability at an
unobserved instant from the status sequence. Keep these diagnostic
labels out of the strict outcome tables and all model inputs.

### Stability and event checks before auditing the other snapshots

Five accepted December 5 outcomes disappeared on the next export.
All 1,462 that remained had the same response ID. Count earlier
outcomes that received new independent observations separately from
ones merely carried forward. Repeat for the other six historical
builds. Keep the two November 23 builds separate and do not add
counts across overlapping cohorts. Independently check observed
outcomes against the dated answers and episode table.

For a broader view, find every listing in the December 12 answer
archive with a recorded ACTIVE answer followed by a terminal
answer. Use the first such terminal answer per listing. Distinguish
a later ACTIVE record, another successful reply, missing replies
only and no further information. Report the observation horizon
and repeated payloads. Use only actual capture times in this check.
A reappearance can be a new episode. An absence of new observations
cannot confirm closure. Keep this retrospective check out of training.

For the 270 additional same-day cases, match the last retained gross
event by ordinal, including edits on the exit day. Separate earlier,
final minute, simultaneous and post-exit events. Compare the two
net asks to gross changes and complete discount field loss. Check
whether any new gross was observed on an active page before exit.
Withhold ambiguous evidence. Do not modify any price or label.

### Reappearances and selection

The first pass found 375 IDs with a subsequent ACTIVE capture.
Verify these independently in capture order. Count how many appear
in the final eligible archive and the current five-borough sample.
Compare the final history's number of ACTIVE spans with the observed
returns, separating closed and still open records. A disagreement
does not prove a bad price. Retain a private review file with
the response references, never ad text or amounts. Separately check
why some earlier outcomes lost eligibility without a new response.
Use the final export's selection fields and count each affected
listing once across the overlapping cohorts.

Check the same frozen forecasts against the additional December 12
evidence. Keep both dates' scores and separate new outcomes from
survivors. Require the original target scores and CDFs to reproduce.
No change to the model or its acceptance rules.

## What the next capture showed

### Membership

**The same 7,640 additions and 325 exclusions qualified again.**
The fresh protected sample contains **2,875,088** listings.
It preserved all columns on 2,867,448 other original rows and all
2,975,625 pairs among them. The two independently generated samples,
manifests and verification files were byte-identical. The earlier
sample reproduced as well. Neither sample has been fitted.

The [export comparison](next-capture-2026-12-12/changes.json) starts
with unmodified builds on the same clean revision, label rule and
staleness setting. The new source had 2,867,773 eligible listings,
up 431. Of the 456 additions, 452 were new ads. Twenty-five rows
left. Among 2,867,317 common listings there were 591 net price
changes, 544 gross price changes, two full bath edits and three area
edits. Despite changes of identifier, no surviving pair changed
history membership.

The [record check](next-capture-2026-12-12/refresh.json) matched all
325 exclusions to the same answer, date and bedroom count. All
124 cases on the missing-reply list had another missing reply.
All were still selected, 77 under ACTIVE. Keep their uncertainty
visible. A retained answer does not establish present availability.

The [isolated rebuild](next-capture-2026-12-12/verified.json) used
the new source and its own SQLMesh state and ledger. The first
attempt stopped on the photos step at 4 GB. The run finished at
the ordinary 5 GB limit. Its raw records match the scheduled
export's digest. As before, applying the full selection would
displace 109 incumbents and change 55 links among those that
survive. The protected version deferred 844 direct and one indirect
addition. The 7,640 retained additions span 429 buildings.

The [text replay](next-capture-2026-12-12/evidence.json) matched
all 8,169 distinct record payloads to versioned answers. There were
5,460 distinct descriptions and 13 ads had more than one description.
All 38 new payloads repeated earlier text. Each payload met the
outdoor rule and none had a structured furniture signal. This is
a consistency check. There is no new blind evidence about wording.

There are now [6,980 links](next-capture-2026-12-12/links.csv)
between added and retained listings, up three, plus 3,718 among
additions. Using fresh dates and layouts in all [2,774 histories
with new links](next-capture-2026-12-12/histories.csv) left the
same 809 additions on the [review list](next-capture-2026-12-12/relink.json).
One additional incumbent joined it, for 809 additions and 1,307
incumbents, or 2,116 listings. Repeating
the screen reproduced the queue and both summaries byte for byte.

### Terms and timing

At unchanged gross, among consecutive successful answers no more
than one New York date apart, the previously verified free-rent
offer lost all three structured terms on 11 of 48 fresh terminal
responses. Each earlier response in those 11 was the last stored
record in the prior export. The following counts include only
eligible listings. The new column excludes later responses already
present in the older archive. A listing can contribute to both
columns with different response pairs.

| Later response | December 11 archive | New December 12 pairs |
| --- | ---: | ---: |
| RENTED | 64 / 211 | 5 / 15 |
| DELISTED | 49 / 193 | 4 / 15 |
| NO_LONGER_AVAILABLE | 0 / 107 | 2 / 18 |
| Three terminal statuses | 113 / 511 | 11 / 48 |
| Still ACTIVE | 1 / 2,032 | 1 / 2,101 |

Both columns use the same gap and response order rules. See the
[original audit](exit-terms-2026-12-12/monitor.json) and
[fresh audit](next-capture-2026-12-12/refresh.json). Pending and
paused ads do not satisfy the terminal definition. If counted too,
the shares would be 114 of 538 and 11 of 59, respectively. The
fresh audit also found losses in 17 of 114 in-contract and nine of
112 paused cases with nonconsecutive, more widely separated active
and final responses. Those are different observation windows.

The [frozen market](next-capture-2026-12-12/follow.json) includes
10,327 December 11 open or paused listings across the five boroughs.
For this check we kept the December 11 NJ registry for the new
market. The study follows earlier subjects and makes no claim
about the classification of newly added buildings.

Only **five** next-day outcomes met the original date requirement,
all unchanged asks. Of 306 cases reaching the exit check but failing
it, [270 had a same-day exit](next-capture-2026-12-12/intraday.json)
after the earlier source build completed at 10:53:18 UTC. Another 21
had multiple openings, 11 had invalid histories, three had dates
outside the window and one had an intermediate exit. On the December
5 cohort the same test added 54 observations at both follow-ups.
Those 54 included one rise and one fall. The diagnostic cutoff
identifies evidence after collection. It is not a forecast timestamp.

Of the 270 additional cases, 250 had unchanged net asks.
[Checking event times](next-capture-2026-12-12/event_prices.json)
found ten of 14 increases lost discount fields at fixed gross. The
other four had gross revisions within the last minute. Of six
decreases one was at fixed gross, one had a final-minute revision
and four had earlier edits. None of the nine new gross amounts
was seen in an ACTIVE capture between observations. There were
no ties with exit or later edits in this group. Sparse observation
can miss a price change. Keep both prices available for evaluation
without treating either as the rent a tenant paid.

### Follow-up is selective

The [observation audit](next-capture-2026-12-12/closure.json) searched
3,520,309 replies through 10:46:21 UTC on December 12. It found
14,848 listing IDs with a recorded ACTIVE response followed by a
terminal response. Of those, 14,470 had no further answer, three
had only a repeat of that payload, and 375 returned to ACTIVE.
These returns followed 52 delistings, 228 no-longer-available
responses and 95 rented responses. Among the 375, 194 reappeared
within seven elapsed days. The archive has no first exits in the
7–13 elapsed-day band. Observation horizons and collection frequency
vary. The fraction seen again is not an estimate of reopening
probability, and a return can represent a new episode.

The [frozen comparisons](next-capture-2026-12-12/stability.json)
confirm the same selection problem. **Every** outcome carried
forward used the same stored response. None acquired a second
successful observation confirming that outcome. All accepted labels
matched the independent episode and response tables with no earlier
observed terminal or paused response inside the window.

| Frozen market | Previously accepted | Carried | Removed | Added | Now accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| November 9 | 3,019 | 3,015 | 4 | 32 | 3,047 |
| November 18 | 2,413 | 2,408 | 5 | 63 | 2,471 |
| November 20 | 2,205 | 2,199 | 6 | 71 | 2,270 |
| November 23, first build | 1,897 | 1,891 | 6 | 71 | 1,962 |
| November 23, fitted build | 1,896 | 1,890 | 6 | 71 | 1,961 |
| November 30 | 869 | 868 | 1 | 53 | 921 |
| December 5 | 1,467 | 1,462 | 5 | 264 | 1,726 |

Do not pool these cohorts. For December 5, all five removed outcomes
now show ACTIVE, including an ad previously marked RENTED. None of
the carried ads changed its recorded ask or exit date. Retain both
follow-up vintages so the denominator can always be reconstructed.

### Which reappearances are visible in the final history?

The [independent replay](next-capture-2026-12-12/returns.py) orders
successful captures by timestamp and takes the last ACTIVE before
the first observed terminal response and the first ACTIVE after it.
It reproduced the full 14,848-listing denominator and the 375 returns.
A [repeatable monitor](../../ops/pipeline/closure_followup.py) now
accepts a read-only state database and its exported ads file. With
`--queue NEW.csv` it writes those three response references, the
latest one, statuses, span count and eligibility. The queue's 375
rows exactly matched the corresponding columns of the independent
check. The monitor refuses conflicting or ambiguous references.

Of the 375, 312 were in the eligible archive and 257 in the
five-borough sample, including 172 open or paused. In 44 cases
the latest status history showed only **one** active span despite
the observed return. Of those 44, 25 were last seen active, 14 no
longer available and five rented. Twelve of the latter 19 are in
the five-borough sample. Relying on a final span count alone
would miss the intervening exit. Preserve capture references for
review. A fresh episode does not automatically invalidate its ask.

Across the seven overlapping cohorts, two distinct listings lost
eligibility with no newer record. The [source evidence](next-capture-2026-12-12/returns.json)
shows that another ad superseded one within its unit and month.
The other had unresolved identity and canonical URL conflicts.
Both had a recorded closing response. Selection changed which
responses were usable even without an update to those listings.

### Effect on archived forecasts

The [scoring replay](next-capture-2026-12-12/forecasts.py) used
the same three historical fits and three-borough ads. Every original
log score and CDF checked within 1e-6. Previous summaries reproduced
at their published precision. Carried listings scored identically
at both follow-ups. Changes below are total log predictive density
in nats, later net ask minus original net ask under one fixed
forecast. Positive means that forecast assigned more density to
the later value. The difference measures sensitivity to the target.
The predictions are held fixed.

| Forecast | Newly eligible | Lower | Higher | Change on new ads | Change on all eligible through Dec 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nov 23 | 71 | 14 | 9 | −3.41 | −51.05 on 1,961 |
| Nov 30 | 49 | 5 | 0 | −0.64 | +29.22 on 809 |
| Dec 5 | 259 | 11 | 15 | +0.21 | −0.45 on 1,637 |

The [paired results](next-capture-2026-12-12/scores.csv) also
show the 259 new December 5 cases had higher median absolute log
error at the later ask, .04222 versus .03915. Of the 264 new
five-borough labels, five were outside that fit. The five retracted
labels were in the fit. A small aggregate change can hide a
different evaluation population. Keep the scoring date, observation
date, common IDs and unresolved reasons with each comparison.

### Reproducing this check

Use the original versioned tables, the first complete export from
December 12 and the prior studies' pinned files. From the repository
root use `PYTHONPATH=frontier/src:src` in the modeling environment.
Run [row_changes.py](../../ops/pipeline/row_changes.py) on the
December 11 and 12 original rows, then
[refresh.py](next-capture-2026-12-12/refresh.py) on the latter.
The same local ledger and projection rule used on December 11
must be applied in a separate build on the new source.

Run [protect.py](next-capture-2026-12-12/protect.py) with the new
candidate rows and a fresh destination. Compare the three files
to a second run. [relink.py](next-capture-2026-12-12/relink.py)
takes the sample file and a fresh folder. The
[evidence check](next-capture-2026-12-12/evidence.py) expects the
local primary sample. The scripts use the prior studies' local file
layout and require the private source data.

Build follow-ups with [market_outcomes](../../frontier/src/rentfrontier/market_outcomes.py)
from the captured earlier markets and the new market. Run
[follow.py](next-capture-2026-12-12/follow.py),
[intraday.py](next-capture-2026-12-12/intraday.py),
[event_prices.py](next-capture-2026-12-12/event_prices.py) and
[stability.py](next-capture-2026-12-12/stability.py).
The return and forecast replays each take one new private CSV path.
The [boundary checks](next-capture-2026-12-12/boundaries.py)
need no private data.
