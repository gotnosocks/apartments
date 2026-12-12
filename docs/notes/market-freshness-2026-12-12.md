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
