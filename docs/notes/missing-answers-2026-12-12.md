# Does the archive still have evidence for an open ad?

The [latest-record policy](../../pipeline/models/ads/latest_record.sql)
preserves the last successful record when the next request gets no
ad. That is useful for historical data but can overstate the freshness
of the open sample. In the December 11 raw export there were 7,395
missing answers. All 79 fit-ready ACTIVE listings whose last successful
record was more than a week old had a subsequent missing answer.
The two such temporarily off-market ads did too. Age is measured
from the capture day in UTC, not the date a broker first posted.

### Review rule before looking at returns

Start with the entire answer archive, including never-returned IDs,
excluded ads, inactive ads and repeated requests on one day. Order by
fetch time and response ID, as in the pipeline. Separate each run of
missing replies after a record from replies before any record. Use
the previous record's status, never its price. Count recoveries after
one missing answer and after a stricter screen. Flag a record for
review when at least two distinct UTC dates return missing and
the last missing date is at least seven days after the record.
Require a new run after each successful answer, even for identical
payloads. No requests is different from missing replies.

Compare December 5 with December 11. Verify the exact final record
against the matching ads export for every gap still open. Check
whether those on the earlier queue received a record in the next six
days, received only more missing replies, or had no follow-up. Track
records moving out of the fit separately. The six-day window is
short and the latest unresolved cases are censored. Missing responses
are not proof of a rental or a withdrawal. Keep the flag independent
of prices and of model selection. Leave historical asks, current
status, rankings and publication alone.
