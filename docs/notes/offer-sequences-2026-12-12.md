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
