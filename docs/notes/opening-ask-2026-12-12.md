# Can the original opening ask preserve useful apartment history?

### Design before fitting

The [timing sensitivity study](ask-chronology-2026-12-12.md) showed
that the previously used same-unit data had large local value. That
study removed entire rows, including the valid part of the history.
Test whether we can recover some of the value without using prices
dated on or after the next ad. This question follows inspection of
the previous results. It is a mechanism check on the same split.

Use the [first reported ACTIVE price](../../pipeline/models/ads/first_ask.sql)
on the earliest day of the ad's own history. The pipeline requires a
unique price that day. Count it as evidence dated that day even if the
API record arrived later. No use of prices on competing listings, no
choice among earlier prices based on closeness to a successor, and
no reconstruction of today's text or market with a historical cutoff.
The archive cannot establish when a renter first saw the ask. The
test concerns the dates on the reported prices only.

Use the same MBQ data, 14 sensitive rows withheld, all 226,320
carried test targets and all earlier unaffected rows fixed. Start from
the [protected split](history-replication-2026-12-12.md). For each
of the 1,514 late training ads, the [builder](../../frontier/src/rentfrontier/b0early.py)
checks the first day, first price and timestamp against the original
pipeline rows. Omit the 67 with recorded concession terms because
the net opening ask is uncertain. A missing term does not guarantee
there was no discount. For the other 1,447 use that first price as
the target and that day as the target date. The posting date,
history ID and other features are unchanged. The new rows file has
SHA-256 `31a32fd86b2edad280c554d9b0d5a058d745d02cf4e56082707f422d58ae030e`.

The [preflight](opening-ask-2026-12-12/check.py) independently reconstructed
the changes, checked every retained row and verified posting and
price order. Of 1,500 affected test ads, 1,436 regain history and
762 of these previously had none left. Only the 64 with no eligible
predecessor stay fully exposed to the earlier removal. The [peer
replay](opening-ask-2026-12-12/peers.py) found zero changes to the
original price or route among 5,029 retained training and 352 test
cases requiring a building comparison.

### Predictions

Compare first to the strict fit (`5bf51bd4`) on all 1,500 cases,
including the 64. Use the original timing control (`70a1658e`) only
to measure how much of its 657-nat advantage remains. The intervention
is the reintroduction of dated opening observations. Use the same 443
columns, fixed scales, seed 1, four chains, 150 warmup, 2,160 draws,
stride 12, carried split and all other settings. Stop before scoring
if maximum split R-hat exceeds 1.01 or minimum bulk ESS is at most 400.

Predict +300 nats against the strict fit, at least 20% lower median
absolute log error, coverage within five percentage points of 80%
and positive changes on both building halves. Expect the largest gains
among the 762 regaining their only history. Expect to remain below the
later-price fit. Report both tails, eras, all closed and open cases
and the original timing groups. Review shuffled misses against controls.

For further use require over two building-clustered SE of improvement,
at least 10% lower median error, gains on both building halves and
coverage at least as close to nominal on the affected group. Require
overall closed ELPD no worse than −2 SE, relative median error growth
under .5% and coverage no more than .2 points farther from 80%.
This is an optional research dataset. No changes to serving.

### Result

The fit at `ce84bc06` cost $3.36. Maximum split R-hat 1.009766
was close to the 1.01 limit. Minimum bulk ESS was 1,124. The
[comparison with withholding](opening-ask-2026-12-12/against-strict.csv)
shows +251 ± 36 nats on 1,500 cases (967 improved), with median
absolute log error .04213, down 16.74%. Both changes came in below
forecast. Both building halves and all eras gained density. The 762
regaining their only earlier ad gained 196 nats, .258 per case,
versus 55 nats or .081 per case for the 674 already having a prior.
The result [against late prices](opening-ask-2026-12-12/against-later.csv)
remains −406 ± 49 nats. The opening ask recovers 38% of the original
density difference at the cost of poorer calibration.

Across closed ads the change against withholding was +243 ± 43 nats,
.14% lower median error and 80.12% coverage. Open ads changed little
(+3 ± 5 nats). The affected group, however, went from 76.87% to
70.93% coverage, well outside the forecast. Its low and high extreme
counts went from 19 and 20 to 41 and 16. Median signed log error
went from −.00651 to −.01812. The model overestimated later rents.
**Reject the opening-only approach** under the declared coverage
criterion. Changes posted *before* the next listing may give more
representative evidence. Test them separately.

### Masked misses

The reader evaluated 60 [ads](opening-ask-2026-12-12/trial-traits.csv)
in three batches, including the 11 stored photos on two listings.
Most images showed shared facilities or staging. Private outdoor
space was noted in 2 low, 5 central and 8 high cases, and private
laundry in 4, 6 and 8. [Other buildings](opening-ask-2026-12-12/trial-followup.csv)
show +.00609 ± .00079 higher mean signed log errors on outdoor
language and +.00546 ± .00078 on laundry phrases. These comparisons
overlap the earlier screens. Check where the private equipment is
missing in the existing measurement, including abbreviated claims.
