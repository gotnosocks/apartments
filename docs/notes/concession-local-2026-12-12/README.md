# Using the last advertised net rent in historical comparables

**Decision.** Test verified offers in a controlled model refit before changing historical targets. This cheap local proxy is encouraging on the affected segment. It does not estimate citywide accuracy, deal rankings, or signed rents. Modal cost was $0.

The [plan](plan.md) was written before calculating predictions. The [main script](check.py) uses the Dec 11, 2026 protected sample and frozen roles. Only terminal training observations from the previous year with a terminal capture before the evaluation day enter the comparable pool. The active evaluation asks remain unchanged. They are the pipeline's effective asks including any recognized discounts. This is a same-market snapshot comparison. A target could have been listed before a comparable closed.

The strict rule requires the existing narrow audit to pass (stable unit, layout, price and price history, no reopening or intervening pause, one active span, exit within seven days, verified arithmetic and missing terms at closing). It additionally requires consecutive successful captures within one New York calendar day. The script checks both record identifiers against the archived pair and uses the earlier recorded net directly. It never applies a second discount to a net ask.

Of 100 strict training cases, 88 qualified by date, 54 supplied a comparable and 46 supplied one in the three-way comparison. Of 8,471 Dec 11 active test ads captured that day, 66 had a qualifying comparable for a different unit in the same building with matching bedroom and full bath counts. Dropping the questionable rows eliminated all comparables for eight. Predictions use a geometric mean weighted by days since exit, halving the weight every 90 days.

| Treatment on the same 58 test units in 30 buildings | Mean absolute error | Median absolute error | Average overestimate |
|---|---:|---:|---:|
| Closing ask | $468 | $373 | $383 |
| Omit flagged observations | $432 | $292 | $333 |
| Assume one free month on twelve (exploratory) | $375 | $278 | $274 |
| Earlier advertised net | $356 | $265 | $249 |

Restoring the offer improved 51 of 58 forecasts. The mean reduction was $112 per month (24%). Resampling whole buildings 10,000 times gave a descriptive 95% interval of $77–167 saved. Dropping any one building gave reductions of $99–125. The result includes 48 targets themselves offering concessions. The ten others are too few for a reliable separate conclusion. The proxy overprices this segment even after the adjustment. A generic reduction recovered much of the benefit. The extra $19 improvement using actual terms over a fixed discount has a building bootstrap interval spanning a $4 loss to a $39 gain.

With all 66 exposed ads, error fell from $467 to $335. The stricter three-way result held with 30- and 180-day half-lives ($173 and $84 improvements). Including slower captures expanded the three-way sample to 140, with $55 lower error. These samples overlap. Only four newly seen Dec 12 strict targets matched, all in one building. They offer little independent evidence. This proxy lacks the production model's detailed controls, shrinkage and uncertainty estimates.

## Reproduce

From the repository root with the original frozen files present, run the following commands. The second script recalculates the weighted predictions in Python from the same SQL pairs, asserts agreement, and adds the exploratory fixed-discount comparison.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python docs/notes/concession-local-2026-12-12/check.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python docs/notes/concession-local-2026-12-12/verify.py
```

[Main results](results.json) and [arithmetic checks](checks.json) contain aggregate data only. In the main results, count pairs for training and used offers list the broader count first and the strict count second. Target pairs are ad and building counts. The Dec 12 target count is restricted to affected buildings. Negative changes in error are improvements.
