# How often do free months disappear between captures?

### Plan before counting consecutive pairs

The [latest-answer comparison](offer-overlap-2026-12-12.md) loses
most controls when the dates must agree. A listing that stays active
on Monday may be queried again on Tuesday. A closed one may never
be queried again. The two latest records can now reflect different
market days even if there was a valid comparison on Monday.

Use every adjacent pair of successful responses in each source
snapshot, including pairs followed by another reply. Preserve
intervening pauses and exclude ambiguous ordering. Count repeated
answers even if the payload is unchanged. Use the same one-day
New York calendar window, earlier offer arithmetic, unchanged page
gross and three missing fields as in the first monitor. Require
the same recorded building and unit slug on both responses.
Report any attrition this imposes. Keep a distinct listing count
alongside the number of transitions. A listing may contribute on
multiple days and can move between groups.

For each closing transition, find active controls from other
listings with the same building, both capture dates, lease term
and free months. Use only contemporaneous attributes in the primary
match. Count all qualifying pairs, matched closures and distinct
control transitions. Report how many are still latest and how many
would be missed using only the latest record. Separately check
membership in the final eligible archive. This is a retrospective
subset subject to selection. Do not condition the primary comparison
on eligibility, bedrooms or future answers.

Run separately on the December 11 and December 12 sources. Use
their own answer tables and compare the change in matched sample
sizes. These snapshots overlap. Do not pool them or interpret
transition frequencies as independent probabilities. No model
inputs, historical price corrections or deployed jobs will change.

### Results

The [December 12 replay](offer-sequences-2026-12-12/dec12.json)
found **278 closing transitions with comparable active offers**.
Keeping only each listing's latest response would retain just 30
of them. That drops 248 comparisons, including 19 of the 23 cases
that lost all discount fields. The earlier
[December 11 replay](offer-sequences-2026-12-12/dec11.json) had
retained 56 of 248. An expanding archive can therefore produce a
shrinking comparison if we keep only the latest record.

| Through | Group | All transitions | Losses | Matched transitions | Matched listings | Matched losses | Matches using latest only |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dec 11 | Terminal | 538 | 118 | 248 | 248 | 19 | 56 |
| Dec 11 | Still active | 16,879 | 11 | 696 | 556 | 0 | 157 |
| Dec 12 | Terminal | 588 | 129 | 278 | 278 | 23 | 30 |
| Dec 12 | Still active | 19,066 | 12 | 801 | 611 | 0 | 105 |

Through December 12 the matched sample spans 125 buildings.
The 23 losses came from 15 buildings with no more than three
in any one building. The matched active group had no losses.
All earlier matched transitions survived. The increase of 30
matched closures included four losses from two buildings. The
105 additional active comparisons had no losses. The
[verification](offer-sequences-2026-12-12/verified.json) compares
individual response references before counting the increase.

Each archive had one active transition excluded for insufficient
identity evidence and none excluded for tied timestamps. After
restricting to the December 12 eligible sample, there were 23
losses among 272 matched closing transitions and zero among 763
matched active transitions. The earlier eligible sample had 19
among 242 and zero among 661. The final export determines this
subset, so the first table is the primary comparison.

**Only 278 of the 588 closing transitions have matches.** The
others account for 106 of the 129 losses. The 8.27% share among
matched closures therefore cannot represent the entire archive.
Identical buildings, dates and discount terms still allow differences
in unit, gross price, agent and ad duration. The controls are other
listings. A different listing ID is no guarantee of a distinct
home. The data show a change in recorded terms. They cannot tell
us whether an incentive expired, was omitted at closure or appeared
on a signed lease. Keep the last advertised offer and closing ask
separate when testing a valuation model.

### Reproduce

Use the [monitor](../../ops/pipeline/offer_history.py) in the
pipeline environment with each frozen export and the read-only
database that still contains its catalog's answer table.

```bash
python ops/pipeline/offer_history.py STATE.duckdb ads-HASH.parquet
```

The monitor checks its last-response subset against the
[original comparison](../../ops/pipeline/offer_changes.py) before
the extra identity and timing checks. A successful record with
a status outside the comparison interrupts the sequence. A
missing reply does not. Matched counts deduplicate a transition
used by several other listings. A latest match requires the later
record on **both** sides to be the last successful response.

The separate [Python replay](offer-sequences-2026-12-12/verify.py)
uses the study's local paths, orders the full records, applies the
offer arithmetic again and independently reconstructs the matches.
It checks the two populations against the monitor. Run from the
repository root. Both tools print aggregate results only.
