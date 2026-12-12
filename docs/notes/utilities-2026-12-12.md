# What does monthly rent include?

## Protocol before review of utility statements

The [timing control](ask-chronology-2026-12-12.md) found a small
negative association between heat-included copy and residuals on
odd-hash buildings. Older models have a broad text match for utilities.
It can fire on “no utilities included”. The current MBQ model has no
such term. Distinguish the services a renter would have to pay for
separately. Do not estimate a bill, convert rents, or assume who pays
when an ad is silent.

Scan the last description of each of the 2,867,342 archived ads. Of
these, 681,699 have some combination of a service and possible payment
language. In even-hash buildings an initial pass found 140,273 stating
heat is included, 14,647 saying electricity or all utilities are included,
and 4,265 saying no utilities are included or all are tenant-paid.
Of the last group 1,277 also match the old positive phrase. This is a
comparison to a regular expression, not a claim that all those records
received a positive coefficient. On inspection some ads have extra
power charges, exclusions or an electric appliance. Add vetoes before
freezing [the recognizer](utilities-2026-12-12/claims.py).

Sample 90 different odd-hash buildings per class with distinct text,
plus 30 unresolved ads matching the legacy expression. Show all 300
masked full ads to two independent readers per case with no coded
fields, group, price, date, prediction or rank. Require at least 86
of 90 in each class to receive that class from both readers. Count
disagreements and ambiguity against the result. Keep unsupported
classes unknown. Retain the raw scan as part of the parser's scope.
Check only what was advertised, not whether a future lease honors it.

### Screening for potential value

Separate measurement from the decision to pay for a fit. Use the
earlier fractional control's closed test ads, which are disjoint from
the timing trial's closed test ads. Neither buildings nor training sets
are fully independent. Check for residual shifts on both halves and
compare each class with unmarked ads within building, bedroom count
and calendar periods through 2019, 2020–22 and 2023 onward. Use only
cells with both kinds. Weight by number of marked rows and cluster
by building. No other text terms or subgroup fishing. Expect power
to be positive, separate negative and heat weakly negative. These
associations can reflect differences in buildings, quality and brokers.
A trial needs at least one supported class with 500 exposed closed
ads, a consistent direction in both halves, a within-cell difference
of at least .004 log points and over three building SE from zero.
If a trial is justified, freeze the term set and predictions before
fitting. The timing test ads have already informed discovery of the
heat signal. They are unsuitable for claiming independent replication.
