# Do test listings influence other listings' price corrections?

## Design before replay, December 12

The pipeline selects a latest gross ask before a split is drawn. For a
large discrepancy between first and last ask, or a possible slipped
digit, [the chooser](../../pipeline/models/analysis/latest_ask.sql)
uses the median log first ask among every other kept ad of the same
building and bedroom count. Excluding the current row is insufficient
if a different row belongs to the test set. The [scoring rule](../leak-free-scoring.md)
says a test rent cannot shape another row's data rule. The original
pipeline used this same choice in both study arms.

Check the entire December 5 frozen model population against two masks.
Use both original and replication memberships. No residual or model
score is an input. First reproduce the original latest gross choices
before ledger overrides on all potential peer decisions. Then remove
all held-out IDs from the peer pool, without changing the row's own
price timeline. Count changed choices among training and held-out
rows separately. Also report a strict pool using other fitted training
rows alone. Verify test-price perturbations cannot change any training
result through the protected peer calculation.

A matching result on this archive would bound observed differences,
not prove absence of a dependence. Even one changed training label
warrants fixing this route in a new, split-specific dataset before
relying on it for a fresh performance claim. Audit ledger overrides,
discounts and unit grouping separately if needed. Preserve original
artifacts for diagnosis. Do not use a corrected target to score a
prediction trained against the old labels.

## Original dependency

The [replay](peer-integrity-2026-12-12/replay.py) uses the December 5 ads
before label-month removal and manual corrections. An initial, final or
page price must be outside half to twice the first ask for these branches
to matter. When the current choice is inside that range, a potential
9–11-fold page correction also has to be outside. The screen keeps all
5,402 such model records including intermediate extremes. All original
gross asks and choice routes matched the pipeline. Each reference
held-out ad is removed from consideration as a neighbor for every other
ad, including other test ads. A second version permits only actual
training ads as neighbors.

The [two pools](peer-integrity-2026-12-12/summary.csv) give identical
change counts. Excluding test ads changes six training and one test choice
in the original split, and seven training choices in the replication
split. Each training difference is in a different building within its
split. No changed choice affects an open ad. No ledger override masks a
difference. One involves a concession. The two evaluations therefore
need an additional protection even though every pair shares its targets.

Removing the only peer can silently discard a plausible correction.
Several first prices become around ten to twelve times their later value
when that happens. Merely falling back to the first ask in all cases is
a poor safeguard.

## Training-only fallback design before assessment

Restrict to other fitted training listings with the same building and
original bedroom count. Where there are none, use the median log first
ask of training ads in other buildings of the same neighborhood, year
and bedroom count, provided at least 20 eligible ads exist. Otherwise
use the existing no-peer rule. A first price anywhere in the allowed
range must remain entirely untouched unless the dated price timeline
or the slipped-digit branch already allowed a correction. Only the
price comparisons change. Keep every listing's own price history.
Do not use other prices as fitted predictors.

For an independent check, hide all same-building evidence on training
cases with at least five training peers. Compare to the full training
building choice, counting the fallback and the existing no-peer policy
on the same cases. Exclude the 14 previously identified disagreements
from this diagnostic. Report how often the reference and candidate
agree, especially on digit discrepancies. Reference agreement is not
truth. Before using any alternative, review all new selections, verify
ledger, area, concession and timing behavior, and perturb test asks.
If neighborhood evidence is too weak, keep it out of model inputs.
Leave the earlier experiment as a sensitivity check with a known
dependency. Never compare different outcome vectors as a score gain.
