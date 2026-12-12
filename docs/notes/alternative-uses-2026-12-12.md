# Commercial premises advertised through their possible uses

A [blinded heat-fit review](utilities-2026-12-12.md) identified an ad for
a space marketed for retail, restaurant or office use. It has a plain
unit number and does not use the [previous screen](product-integrity-2026-12-12.md)'s
conventional letting phrases. Treat this example as discovery only.
Do not add or remove test outcomes based on its error.

### Before combining evidence

[Search](alternative-uses-2026-12-12/find_offers.py) the first 500
characters across both snapshots for explicit use language, commercial
space and specialized fittings. This broad search includes many homes
with offices. [Prioritize](alternative-uses-2026-12-12/sample.py) the
269 ads on December 11 with corroborating cues and no common explicit
home signals, outside the entire original screen. Mix in 50 other
matches to test the distinction. Three readers independently see
masked descriptions and labels, without prices, rankings, model inputs
or one another's answers. Use the same [rubric](product-integrity-2026-12-12/rubric.md).
Require an exact supporting span from each reader and unanimous
business votes. Require stable text and layout across snapshots, no
prior interventions, and the original residential veto. Leave out
controls and the discovery case. Audit surviving proposals with both
the previous queue and the corrections ledger. Only stage evidence,
with no live changes or outcome exclusions.

### Result

On the [December 11 screen](alternative-uses-2026-12-12/hits-archive.csv)
25,814 ads had at least one broad trigger. Of 319 masked reads per
provider, all had matching snapshot text and fields. The
[combined decisions](alternative-uses-2026-12-12/decisions.csv) leave
out 50 comparison cases, the discovery ad, 103 without unanimous
business votes, one prior intervention, 36 with residential or mixed
wording and seven without all three literal spans in the original.
After checking the remaining 121 sets of quotes, hold one that mentions
space above a retail unit. Its quote does not establish what is on offer.

The first simulation combined 120 new proposals with the earlier 216.
One extra row would have entered, three changed label units and one
pair of surviving ads joined a history. Hold all eight new proposals
in the three affected buildings. Keep the evidence for review.
The remaining [112 proposals](alternative-uses-2026-12-12/2026-12-12-proposals.ndjson)
include 86 in the original model, of which one was open, four held out
in the earlier draw and three in the later draw. There were four links
to later original test cases and two in the later draw. No dedicated
refit and no edits to scoring cohorts.

[Replaying](product-integrity-2026-12-12/validate.py) both queues together
checks all 328 exact quotes and conditions on both snapshots. On 6,683
original rows in 294 buildings the simulated exclusion removes exactly
328 ads (288 business and 40 room), adds none, changes zero label units
and renumbers 32 split IDs. The set of surviving history pairs is
unchanged. Thirty surviving rows had an earlier proposed exclusion.
This verifies a staged change. Neither the ledger nor the hosted
dataset was updated.

For reproduction run find_offers.py, then sample.py with `--write`,
split the 319 rows after 160 and obtain three masked verdicts per row.
Run combine.py to see the exact spans and `--stage` to apply the
[chosen quotes](alternative-uses-2026-12-12/spans.json) and holds.
The product validation script accepts the original December 11 pipeline
snapshot as its positional argument. Pass the second proposal file via
`--extra` and a new local CSV for `--output`. The original queue is
included by default.
