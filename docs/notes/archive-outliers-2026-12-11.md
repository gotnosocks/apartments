# Historical outliers, December 11, 2026

## Predictions before the refit

The discovery population is the December 11 historical pipeline. Rank each
listing against other buildings in its neighborhood, year and bedroom group,
using midpoint ranks for ties. Keep thin groups (under 100 peers) separate.
Also sample extreme errors in both directions and central controls from the
December 5 model. Split by `md5_number_lower(building) % 2` before opening
descriptions, with zero for discovery and one for confirmation.

Two blind readers independently flagged 12 of 180 discovery ads, nine about
bedrooms. Three advertised a half bedroom below the structured count. All
three lacked the model's smaller-layout mark. Some other disagreements were
already captured. A paid refit is conditional on both confirmation readers
supporting at least 95 of 100 flagged source claims, counting abstentions
against precision. Shuffle 40 near-misses into that packet. This tests the
advertised description. A half bedroom is not a verified physical room count.

Change just one feature source in the December 5 MBQ production model
`drift-building-phase-unitkn-ablate-b0-onefit-be73acf1-mbq-live-1205`.
For previously unflagged ads with no extracted size in bedrooms, record
an unambiguous 1.5, 2.5, 3.5 or 4.5 bedroom claim exactly half a bedroom
below the coded count. Set the existing `bed_text_fewer` flag. The existing
model uses that flag for the listing and in the training history of its unit.
Preserve every bedroom count, rent, historical identity and split. No bedroom
or other ledger overrides. No pricing information enters the rule. Use the
listing's own latest text even for held-out rows, as the existing extractor
does. This is retrospective, with no claim about information at first listing.

The frozen treatment contains 4,766 claims including 354 held-out ads. The
primary check is the 185 directly flagged holdouts in confirmation buildings.
The other half informed candidate discovery. The broader December 5 evaluation
includes 216,339 closed and 9,981 open ads, 226,320 total. Repeat the baseline
sampling configuration, four H200 chains, seed 1, 150 warmup sweeps, 1,500
sampling sweeps keeping every twelfth, and the same ordered variants, fixed
scales and level degrees of freedom. Use one Modal fit, expected under $6
against the $40 allowance including the earlier $2.80 bathroom run.

1. Predict a pass at split R-hat at most 1.01 and minimum bulk ESS above 400.
   Do not retry on a different seed.
2. Predict positive change in paired log predictive density, lower median
   absolute log error and a reduction in negative median signed error on the
   185. Require at least two building-clustered standard errors of improvement
   on the primary log score for promotion, plus non-worsening median error.
3. Predict overall closed log score change per ad within 0.002, median error
   within 0.0005 and 80% coverage within 0.2 percentage points. Report both
   extreme tails, periods and boroughs, including the complete open set.
4. Expect at least 95 unchanged members of the default Deals top 100 under
   fixed December 5 support, peers and no user tags. Treat this as secondary.

Rebuild with the scripts in the [experiment directory](archive-outliers-2026-12-11/).
The dataset hash is `55c73ef319c422d42dc66ed6faa5f615bdfa10d0445c2a35c49d75cda8672b75`.
