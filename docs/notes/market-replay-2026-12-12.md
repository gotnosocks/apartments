# Rebuilding a market sample from an isolated catalog

The datasets command accepted a build hash but passed neither the
rows file nor the catalog directory to the baseline builder. A request
for an earlier build could label the newest data with the old hash.
Even with explicit rows, the baseline dated asks using the **current**
views for latest ask, latest change and kept changes. These can move
independently of the requested files. The December 5 and December 11
catalog entries refer to different physical tables for all three.
This establishes a failure mode. It does not show that a past fit
used the wrong data.

The [refresh](../../ops/deals-refresh) now passes the selected rows,
catalog and state under the same data root. The [market build](../../ops/market-dataset)
also respects that root. The [baseline](../../frontier/src/rentfrontier/b0data.py)
checks the recorded SQLMesh names and counts, reads those table
versions directly, records them in its manifest and checks the output
count. A missing or expired version stops before creating a dataset.
The physical tables can expire even while the exported files survive.
The [regression test](../../frontier/tests/test_b0data.py) gives the
live views no data and a newer catalog entry a different rows hash.
The old listing still gets its own price date. Missing, expired,
misidentified or truncated tables all stop the build.

### Full-scale check

Use a separate data root and the [December 11 candidate](archive-changes-2026-12-12.md).
Use December 11 registries, the same PLUTO and footprint sources
as December 5, and the three versioned price tables from the guarded
build. Run the ordinary market checks, then the optional three-borough
and fractional steps. Check masks, membership, parents and the fields
of every retained row against the inputs. No fitting, scoring,
ranking or publishing of this candidate. This is a buildability
check on the broader candidate. Its regrouped histories require
further evidence before model use.

### Result

The [independent verification](market-replay-2026-12-12/verify.py)
passed on the complete isolated build. The [eight hashes and counts](market-replay-2026-12-12/verification.json)
cover the row files from the initial baseline to the optional final
step. All 2,875,393 baseline rows retained the source building,
history identifier, posting instant, ask, bedrooms and full and half
bath counts. Trimming removed 18 early observations, the NYC filter
removed 73,663 and the market step set aside 345 drafts. Every open
listing matched the input snapshots. The normal 10% sample of
buildings produced 275,281 rows of 243 finite columns and all
training targets finite.

The three-borough step kept 2,729,578 rows. Independently applying
the date, lot and status rules returned exactly those IDs and market
dates. Of 9,816 open, 8,538 were active and 1,278 paused. The
fractional step changed only missing bedroom text and the smaller
layout flag on 4,768 rows, two open. No bedroom count or price
changed. This took 19 minutes 52 seconds locally, without a Modal
job. The sample is for research, including the unresolved links in
the [history check](archive-changes-2026-12-12.md).

For partial builds, previously the snapshot runner could return
success without running amenities or units unless codes was requested
too. Age had the same dependence on attrs. Each requested step now
runs independently in its original chain order and propagates a
failure. The [resume tests](../../tests/test_deals_refresh.py)
reproduced all three skipped steps before the fix.

### Cache independence

I ran both text steps again in the same data root, first using
the populated cache, then forcing the parsers to read the source
without any cache. For each step, both the output Parquet file
and the feature-input JSON matched the original cold build byte
for byte. These comparisons cover 2,801,367 rows in each file.

| Step | Warm cache | Cache disabled | Rows SHA-256 prefix |
| --- | ---: | ---: | --- |
| Bedroom text | 44.55 s | 914.90 s | `7c27fcb7252cd7c3` |
| Text flags | 34.92 s | 1,230.82 s | `ed9e002bcb0b63e5` |

Elapsed time includes other local activity. This is an equality
check, not a controlled performance comparison. To repeat, run
`rentfrontier.b0bedtext` on the market folder, then
`rentfrontier.b0textflags` on the original bedroom folder. Use new
destinations and set `FRONTIER_TEXT_CACHE_DIR=off` for direct reads.
