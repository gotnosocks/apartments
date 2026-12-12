# Separate model histories while preserving layout warnings

## Design frozen December 12, 2026, before fitting

The [first history test](identity-quality-2026-12-11.md) found improved
predictions for homes advertised with different bedroom counts but
failed the overall coverage limit. Its experimental IDs inadvertently
disabled layout comparisons across earlier pieces of a unit page.
This follow-up uses the same holdouts. It is a targeted repeat after
diagnosis, with no claim to a fresh validation population.

With `python -m rentfrontier.b0history SRC OUT --preserve-layout`,
encode the original numeric piece and bedroom count into one numeric
piece. For example, a 2BR on piece 1 becomes `~102`, and one without
a piece becomes `~02`. The original whole-unit key survives removal of
that suffix on every row. Leading zeros remain significant. Each
original history still splits by its own bedroom count. Layout warnings
continue to see all earlier training ads on the same underlying page.
Model unit levels and unit-level covariates use the narrower history.
No ad is reclassified or dropped.

Compare only against the original fractional control under exactly the
same model and sampler configuration. Require 443 coefficients with
the same names and 313,681 count-change warnings across all rows.
[Preflight](identity-quality-2026-12-11/verify.py) with `--preserve-layout`
checks the original columns, the 1,461,360 groups, all 2,719,218 layout
keys and the frozen 226,320 holdouts. The rows hash is
`3ee106433e1f6c9c2fa3df1d4942b8bb646e430539eba260347ac1718bcddd5b`.

I predict +300 nats and a 15% drop in median absolute log error on
the original 1,409 primary cases, with at least five points higher
central 80% coverage. I expect +800 nats overall and fewer than ten
changes in the default top 100. Keep all original thresholds. Require
maximum split R-hat ≤1.01 and minimum bulk ESS >400, primary ELPD
gain ≥2 building standard errors and error reduction ≥10%, overall
ELPD change ≥−2 SE, relative overall error increase <0.5% and coverage
no more than 0.2 points farther from nominal. Inspect extremes and
open ads separately. A strong result on the original holdouts warrants
an independent test before rollout. No live build or publication.
