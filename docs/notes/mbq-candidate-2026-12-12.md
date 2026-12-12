# Rebuild the three-borough candidate from the market data

The December 5 fit used a three-borough filter applied to the
five-borough market data after bedroom and other text extraction.
The manual step kept 2,719,218 rows, yet the manifest carried the
five-borough status counts, including 10,511 open ads. The held-out
arrays and the rows contain 9,981 open ads. This is an accounting
error in the description of the dataset. The original scores already
use the correct number of open ads.

Run `ops/deals-refresh mbq-candidate HASH` on a completed market
bedtext dataset. Set `CLOSING_RAISE=1` only for a source built with
that option. An explicit pipeline hash is required. The step builds
or verifies the textflags parent, applies the borough filter, and
runs the [fractional bedroom step](archive-outliers-2026-12-11.md).
Its output ends in `-bedtext-textflags-mbq-fractional`. It never
overwrites a candidate, fits, publishes, or changes what the existing
fit commands read. If interrupted after the filter, the final step
can run separately with `python -m rentfrontier.b0fractional SRC OUT`.

The [builder](../../frontier/src/rentfrontier/b0mbq.py) checks the
bedtext and textflags row digests, reads the registry path from all
three model inputs and checks the registry and pipeline rows against
the attributes snapshot used by the pinned building-age features.
Missing buildings, duplicate registry keys, invalid borough or lot
codes and stale inputs fail the build. Retain Manhattan, Brooklyn and
Queens in source order with the same field types and nulls. Recount
statuses, open ads, original flags and latest-day methods. Preserve
the original market exclusions separately, and keep the text-step
statistics as historical information about their inputs.

### December 5 replay

The filter started with 2,790,892 listings. It kept 1,280,076 in
Manhattan, 1,047,621 in Brooklyn and 391,521 in Queens. It set aside
67,323 Bronx and 4,351 Staten Island rows by exclusion from the
candidate. The 9,981 open rows comprise 8,762 active and 1,219
temporarily off market. Across 2,719,218 retained rows all 35 columns
matched the manual build in order. After adding the 4,766 fractional
claims, all 35 columns again matched the previously fitted fractional
candidate in order. The feature-input file was byte-identical.
The Parquet bytes differ under the streaming write. The replay's
rows hashes were `ad06540eb0a87a7ef40bf66003b6a1e319522658d853491f0606aa0173fd1efa`
and `0f7d7814f26792849226b648fcdc8dfb9f963face4052c62d343ac11d2d027ff`.
No historical manifest was edited.
