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
