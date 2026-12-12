# When does a revised gross ask first appear?

### Protocol

The [frozen evaluation](frozen-market-2026-12-12.md) found increases
in gross asks as well as lost discounts. The pipeline allows a short
grace period for revisions, but an edit on the exit date need not
have been advertised while the apartment was still available.

Check all eligible listings with terminal statuses and a single
active spell on the original December 11 archive. Count where the
latest gross ask agrees with the final retained price change. Compare
that change's timestamp with the actual exit in the last reported
history, distinguishing exact ties, earlier and later on the same
New York day, earlier dates and later dates. Separate first entries,
unchanged prices, and increases and cuts from the preceding kept
price. Report ambiguous or missing evidence separately. Compare the
reported rented price where present without treating it as a lease.

Then check the three frozen forecast cohorts separately. For changed
gross asks, test whether the revised figure was present on the page
at the last observed ACTIVE capture before the terminal response.
Absence from those captures cannot show that the amount was never
advertised. Count how often the revision and exit share a timestamp.
Keep this evaluation retrospective and separate from the predictors.
Do not change any labels or the existing grace period on this evidence.

### Same-day follow-up plan

The initial [census](exit-prices-2026-12-12/archive.csv) found
87,512 increases earlier on the exit day, versus 5,957 exact ties.
Of the 144 raised net asks with changed gross prices in the
December 5 [frozen sample](exit-prices-2026-12-12/frozen.csv), 123
had an edit earlier that day. None of these 123 revised prices
appeared on any observed ACTIVE page between the two snapshots.
For comparison, 18 of the 21 with edits on an earlier date did.

Before looking at elapsed seconds, distinguish changes up to 60
seconds before exit, then up to five minutes, one hour, and the rest
of the day. Count exact ties separately. Check cuts alongside raises,
the status at exit, whether the new amount repeats an earlier price,
and whether the previous amount is consistent within a dollar with
one month free on a year at the final price. This arithmetic alone
cannot demonstrate that terms were offered. Quantify how often the
last active answer already carried the price in each group. Check
score sensitivity for revisions within a minute including ties, with
no revised ask observed in the available active captures. Compare
with outcomes outside this group. Report separately from the
study of offers disappearing at unchanged gross. Treat as exploratory.

### Verify advertised amounts

Before reading text, take the subset of the one-minute revisions
(including ties, both directions) whose last ACTIVE page price
matched the preceding retained price and was captured strictly
before the final edit. Use a different population of same-day
revisions more than an hour before exit as a comparison. Verify the
amounts, timestamps, statuses and last active page against actual
payloads. Look for both amounts in the ACTIVE text. Include all
exact numeric matches and random nonmatches. Substitute randomly
assigned tokens for the two amounts, mask contacts and other prices,
and use independent readers to classify the role of each token.
Avoid attributing a building-wide example or fee to this unit.
Silence is uninformative. This check cannot identify a signed rent.
