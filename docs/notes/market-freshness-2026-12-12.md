# Was the open sample observed on the scoring day?

The [calendar comparison](frozen-market-2026-12-12.md) found 5,665
of 8,887 ACTIVE market listings outside the two-day window on
November 30. In the underlying pipeline across all regions,
6,714 of 9,936 eligible ACTIVE ads had older answers. Every one
matched the same response ID in the previous export. Every recent
one was new to that export. Counting overlap with the feature files
does not detect this problem.

### Protocol

Check every distinct historical ads export still available in the
catalog, in order. Verify the file digest and count. Keep all regions,
split ACTIVE from temporarily off market and separate pipeline
eligibility from capture age. Anchor to the most recent successful
fetch in each file using the New York date. Distinguish reprocessing
an identical collection from advancing the capture day. Measure how
many earlier ACTIVE responses survive when the day advances and how
many previously active listings get a new answer. A reused answer
can also mean the latest request was unsuccessful. Do not infer
cessation or failure to request from a missing refresh alone.

For model verification use the actual scoring date and open IDs in
the market file. Count answers on that date and the day before it,
older answers, future dates and missing times. A majority outside the
two days warrants an explicit warning. Report the absolute counts
even below that level. Do not change open membership, training targets
or published availability. Backtests carry later answers by design,
so the market check should skip them.

### Results

Across [29 distinct exports](market-freshness-2026-12-12/exports.csv)
there were 13 advances in collection day. Two advances brought
zero new successful responses for the previously eligible ACTIVE
ads. On October 19 all 6,516 had the earlier answer, alongside 1,273
recent ads. On November 30 all 6,714 had the earlier answer,
alongside 3,222 recent ads. None of the prior active IDs disappeared
from the files. November 9, on which 1,298 of 7,788 responses carried
over, is another reason to inspect counts even below the warning
threshold. On December 5, 9,844 of the 9,936 previously active had
a new answer. On December 11, 10,037 of 10,121 did.

[Market verification](../../ops/market-dataset) now checks the
chosen open rows against their pinned ads file and prints ages
separately for ACTIVE and TEMPORARILY_OFF_MARKET listings. The
[reader](../../frontier/src/rentfrontier/market.py) verifies the
file digest, membership and status, uses New York dates, and skips
calendar backtests. It makes no eligibility changes. On the
[eight market samples](market-freshness-2026-12-12/markets.json)
only November 30 would trigger the majority warning. On December 11
the original five-borough market had 32 older ACTIVE ads and two
older paused ads. The same counts held on the three-borough research
candidate. Missing replies and no requests can both leave an old
timestamp. See the [answer audit](missing-answers-2026-12-12.md)
for the separate check on actual requests.

Run [history.py](market-freshness-2026-12-12/history.py) against
the archived pipeline catalog and [markets.py](market-freshness-2026-12-12/markets.py)
with the two private December 11 market directories. In the export
table the columns about all previously eligible ACTIVE listings
repeat across statuses and eligibility strata. Use one row per
digest for those columns.
