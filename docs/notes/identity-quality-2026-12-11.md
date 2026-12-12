# Apartment history integrity, December 11–12, 2026

## Decision rules before confirmation

The full December 11 archive contains 2,867,342 fit-ready listings. Study
consecutive, strictly dated ads within a building and label history. Keep
earlier and later unit labels, layout, dates and latest source evidence.
Do not use a rent, price rank, error, or previous human verdict in any
candidate assignment. This is a retrospective audit. Archived captures do
not establish which words a broker used on the first day.

Use the same hash split as the archive study. Buildings with
`md5_number_lower(building) % 2 = 0` are for discovery. The complementary
buildings are reserved for this study's confirmation. They were used in
earlier work on different questions. The pricing control is the fractional
bedroom run `drift-building-phase-unitkn-ablate-b0-onefit-bc41e4b1-mbq-frac-1211b`.

### Study design

The pipeline's [current rule](../../pipeline/models/analysis/history_splits.py)
can keep two bedroom counts together when the new ad adds a previously
missing size. This occurred 14,723 times in 9,410 buildings. In discovery
buildings, comparing each held-out ad to the most recent strictly earlier
training ad in its fitted unit, 77/1,459 with that pattern were extreme
errors, versus 197/8,581 with the same transition from missing to stated
area and unchanged bedroom count. A pattern against a training predecessor
does not prove the rule fired on that pair. These are unadjusted rates.

The [first packet](identity-quality-2026-12-11/evidence.py) samples 300 pairs
in seven strata. Two readers see shuffled, price-masked ads for each pair.
Count uncertainty and disagreement against precision. We test separately
whether we can safely separate two homes and whether we can reconnect one
home recorded in separate histories. The existing rules already handle
many labeling variants. No broad overrides on count changes alone.

The [confirmation rules](identity-quality-2026-12-11/candidates.py) are fixed
before further review. In the other half of the archive there are 80 candidate
separations in 26 buildings and 1,283 candidate reconnections in 821 buildings.
Read every separation, a random 100 reconnections, 25 near misses, 50 cases
of the missing-size exception and 25 ordinary controls. Each pair must
have support from both readers for the proposed identity action. Require
at least 95% pair agreement in the proposed direction per rule before
considering automatic repairs. Inspect concentration by building, generic
templates and contradictions. Both readers see common source evidence,
so agreement measures support, not verified physical identity.

* Separate only distinct, floor-specific labels supported by both display
  units and floor fields, without substantial common media or identical copy.
* Reconnect only when the same page, display unit, property, bath counts,
  compatible size, floor and timing support it, with at least five shared
  photo keys and a shared plan, matching long copy or matching plausible
  room count. Reused stock media and recycled labels remain risks.

An experimental change to how histories share model information may also
be tested in isolation. A statistical grouping does not assert a physical
move and cannot write ledger changes. Freeze the original onefit assignment
before changing groupings. Require exactly the same 226,320 held-out rows,
dates, buildings and targets and forbid introducing later training
observations into held-out histories. Require convergence, at least two
building-clustered standard errors of positive paired score change and
a 10% drop in median absolute log error in affected confirmation cases
for adoption. Check the full sample, both tails, periods, boroughs and
default Deals secondarily. Record fit-specific predictions before launch.

### Limits

The continuous work window starts at 23:58:25 UTC on December 11 and ends
at 11:58:25 UTC December 12. The $40 Modal allowance includes $5.90 spent
on the preceding work. Count each outstanding reservation and every settled
charge once. Do not use a failed convergence gate as a reason to resample.
