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

## Result

**Stop at convergence.** The fit at `40b4f343` used $2.75. All 443
coefficients remained in the design and 313,681 rows carried the change
warning as intended. One of 449 monitored quantities failed. The maximum
split R-hat was 1.0101379346 on `beta[seg:bed:3br+:2014q3]`. Its bulk
ESS was 1,009 and the minimum ESS was 919. The scorer stopped before
computing any held-out metrics or rankings. The predictive forecasts
remain untested. Do not promote either form of this grouping, change the
gate, or run the conditional [second pair](history-replication-2026-12-12.md).

### Diagnosis

[Training support](layout-history-2026-12-12/support.csv) covers every
calendar knot by latest-ask day, the time grid of the B0 design. The July 2014 coefficient is a centered contrast. Its
linear weights extend from April to October and other bedroom groups
enter the centering. In the positive-weight window, 9,428 training ads
with three or more bedrooms cover 5,276 buildings. Of those, 192 belong
to histories split by bedroom count, 291 have text suggesting fewer
bedrooms, and none lack a full bath or have six or more bedrooms.
The median ask was $3,800 and the 1st and 99th percentiles were $1,795
and $24,999. The adjacent knots have similar ranges. These summaries
give no reason to remove a month, a building or a rent tail.

The [trace comparison](layout-history-2026-12-12/diagnostics.csv) shows
the same coefficient had the highest R-hat in all four runs, starting
with the December 5 published fit. The values were 1.00813, 1.00900,
1.00667 and 1.01014. Lag-one autocorrelation was .63–.66 across the
four runs. The latest chain means span .00069 against a pooled standard
deviation of .00253. This recurring sampling limitation warrants
attention before future comparisons. It does not isolate a bad record
or show that the proposed grouping improved accuracy. The
[diagnostic](layout-history-2026-12-12/diagnose.py) reads training
summaries and coefficient traces only.
