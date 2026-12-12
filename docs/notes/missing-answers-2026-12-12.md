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

### Results

The [auditor](../../ops/pipeline/missing_answers.py) reads a completed
ads file and its versioned answer table. Each queue entry identifies
the last successful response, the dates and the number of distinct
missing days. The review indicator is stricter than queue membership.
A later record resets the gap. The code rejects an ambiguous catalog,
a different latest record or a changed answer count.

The [December 5](missing-answers-2026-12-12/fit.json) and
[December 11](missing-answers-2026-12-12/archive.json) runs use the
isolated furnishing rebuilds with unchanged source answers. The
first had 3,836 missing answers and 721 gaps after a record. The
second had 7,395 missing answers and 738 such gaps. On both dates
five more identifiers had no record at all. No gap in either
observed archive ended in another record, including short gaps.
This does not establish a benefit from waiting seven days. The
higher threshold prioritizes repeated evidence.

The [follow-up](missing-answers-2026-12-12/follow.csv) found 503
of the 624 earlier repeated gaps got more missing answers, alongside
83 of the other 97. The 135 with no subsequent answer were all drafts.
No ad in either group changed eligibility. Of the 624, 31 were open
in the strict timing sample (29 active and two temporarily off
market) and 36 were training observations in platform review. The
screen uses no ads from later dates in making that determination.

On December 11 the screen selected 126 fit-ready ads in the furnishing
rebuild. Two active cases were independently removed by the offer
review. The [guarded candidate](missing-answers-2026-12-12/candidate.json)
therefore contains 124 cases, including 77 marked active, two paused,
44 in platform review and one in contract. The longest lapse was
57 days. Check source availability before treating these as current.
These cases stay in the broader candidate with their source status.

To regenerate use the pipeline Python environment and run
`ops/pipeline/missing_answers.py STATE/pipeline.duckdb ADS.parquet --queue NEW.csv`
with each isolated build. Save the summaries in this note's directory
and the two furnishing queues as `fit.csv` and `archive.csv` under
`output/missing/`. Run [follow.py](missing-answers-2026-12-12/follow.py)
with the later furnishing database for the six-day counts. It joins
the earlier findings to the previously frozen timing sample.
