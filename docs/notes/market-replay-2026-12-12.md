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
