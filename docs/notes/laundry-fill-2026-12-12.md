# Can explicit laundry claims fill silent records?

The [first placement screen](laundry-evidence-2026-12-12.md) found
higher predictive density only for unstated laundry, along with two
clear errors there. Test a narrower same-ad rule in fresh buildings.
Freeze the parser before knowing the decisions. Do not change the
in-building code, resolve conflicts, carry machines across ads or
infer installation from plumbing. Require a single record and a
direct machine or laundry placement. Drop options, installation,
shared, in-building and negative language across the ad. Require no
structured laundry evidence. Test separately against the original
errors. These screens can miss genuine private machines.

Use 200 new reserved buildings and 40 blocked comparisons outside
the first review, with no duplicate masked descriptions across
packets. Two readers per ad, literal excerpts, prices and metadata
hidden. Count unclear, invalid evidence and disagreements as failures.
Require at least 198/200 dual private readings and no dual shared-only
or excluded case. Check that all first-round definite errors are out.
The model screen reuses previous outcomes for development and is
not a second independent test. Include all earlier training changes
in the unit mean. Keep variance and unit effects fixed initially.

### Location screen before scoring

The [selection](laundry-fill-2026-12-12/sample.py) retains 6,156
December 11 ads across 2,216 buildings and 6,160 on December 5.
All 6,160 have an unstated code in the original unit-feature snapshot.
The placement rules reject all four earlier definite errors. The
[exposure calculation](laundry-fill-2026-12-12/history.py) finds
950 closed and 29 active test listings. In 404 closed cases the ad
itself changes, and in 546 only its earlier history changes.

With the fixed timing-control posterior, add the unit indicator's
coefficient on each current change, plus its unit-mean coefficient
times the increment in the mean including that ad and earlier UTC
training days. Require exact agreement with the model's history
calculation at 1e−12. Do not update scale or re-estimate effects.
Expect a gain on current changes and a loss on some later ads whose
unit effect already absorbs a premium. To spend on a refit require
the review threshold, a gain over two building SE overall and on
current changes, positive overall gain in each building half,
lower median absolute log error and 80% coverage no more than one
percentage point farther from nominal overall. If the screen fails,
leave the parser experimental.

### Verification

The [new reads](laundry-fill-2026-12-12/reads.csv) yielded 195/200
dual private calls. Two ads placed the same extra monthly charge
after a full stop (m112 and m166). Another said to ask how to get
laundry (m195). Two others had possible unit ambiguity. The 40
blocked comparisons include 23 dual private readings. The rule
failed both the count and the no-definite-error conditions. **No
training change or paid fit.** The sampled screen calls `candidate`
for reproducibility. The experimental `placement` wrapper additionally
vetoes the charge and inquiry wording and has regression cases for
both. It has no independent validation or downstream use.

### Fixed effects and unit histories

The [conditional score](laundry-fill-2026-12-12/fixed.csv) verified
the unit-mean increments to 1e−12. Across 950 closed ads, 406 improved,
but the group lost 72.89 ± 24.97 nats (building SE). Median absolute
log error rose 7.58%, the signed median moved from +.00242 to −.01845,
and 80% coverage fell from 80.95% to 75.68%. Both building halves
lost density. Cases changed on the current ad lost 55.40 ± 18.39
(404), and changes confined to earlier ads lost 17.49 ± 4.95 (546).
Twenty-nine open ads were near zero in aggregate. Multiple changed
ads in one history yielded particularly poor results (−63.58 ± 9.49
on 256 closed cases). The gain in the earlier current-indicator-only
check does not carry through the actual unit history calculation.
This is a fixed-coefficient sensitivity test. A refit could change
the coefficients, but neither gate justifies trying it.
