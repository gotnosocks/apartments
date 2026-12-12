# Verification on the local host

The root suite passed 3,901 tests and skipped six. The pipeline
suite passed 358 tests. The focused check of changed and related
files passed 1,001. A broader set of 179 Frontier test files passed
1,708 initially with 17 byte-level failures and 12 slow cases set
aside. The focused and broader checks overlap, so these are separate
run counts. Together they covered all 219 Frontier test files.
One root expectation was updated to require the existing locked
sync step in the daily Deals service. No systemd unit changed.

Eleven of the 12 slow synthetic sampler tests passed across
separate CPU runs. The autoregressive recovery case with true
rho 0.985, building scale 0.05 and walk scale 0.08 reached the
time limit twice without a verdict. That case remains unverified.

### Reproducing the 17 pinned posterior checks

All 17 passed on this host under the modeling environment's ordinary
CPU settings. No draws or expected checksums were replaced. The
[diagnostic table](numerical.csv) compares the failing output with
the same command on the source of the original revision
`d43f2a3b7b9e434a6cc408b2ed6066627dc555ce`. The 202 files of the
reference package matched their Git objects. All 17 checks produced
the same unexpected bytes on those two revisions under restricted
CPU settings.

Two probes, the first and last tests in the original run, isolated
the effect on the same machine with the same modeling environment.
The host has an AMD Ryzen 5 3600X, 12 logical CPUs, Python 3.12,
JAX and jaxlib 0.11.2, NumPy 2.5.3 and SciPy 1.18.1.

| CPUs allowed | OPENBLAS_NUM_THREADS | OMP_NUM_THREADS | Both probes matched pinned bytes |
| --- | --- | --- | --- |
| 0–11 | unset | unset | Yes |
| 0–11 | 1 | unset | No |
| 0–11 | unset | 1 | No |
| 0–11 | 1 | 1 | No |
| 3–5 and 9–11 | unset | unset | No |
| 3–5 and 9–11 | 1 | 1 | No |

To check the pins here, from the repository root in Bash with all
12 logical CPUs available, use the locked Frontier environment with
its dev dependencies. On this machine the interpreter was
`/data1/apartments/venvs/wt-modeling/bin/python`.

```bash
mapfile -t tests < <(tail -n +2 docs/notes/archive-quality-2026-12-12/numerical.csv | cut -d, -f1)
env -u OPENBLAS_NUM_THREADS -u OMP_NUM_THREADS \
  PYTHONPATH="$PWD/frontier/src:$PWD/src" JAX_PLATFORMS=cpu \
  python -m pytest -q --tb=short "${tests[@]}"
```

The checks compare exact bytes of synthetic posterior draws. The
probes establish sensitivity to runtime settings on this host. They
do not quantify the size of numerical differences, test other
hardware or change any statistical acceptance threshold.

### Final capture checks

The last pipeline run included the new follow-up and clock-change
tests. After extracting the market evidence reader, the 43 market
tests passed again. Fifteen separate intraday boundary checks passed.
Replaying the reader on three market pairs reproduced every strict
eligibility decision, amount and exit date. Outcomes outside the
strict rule remained in an aggregate diagnostic only.

The second protected archive was reproduced in two fresh directories.
Both files and manifests matched. The retained December 11 control
still reproduced after the builder was generalized. The December 12
history queue and summaries matched on replay. To conserve storage
we compared three scratch records files to their source bytes and
their catalog SHA-256 digests, then replaced only those scratch
copies with links to the corresponding immutable source files.

### Handoff and monitor checks

The 358-test pipeline run preceded the additional return-queue
and historical-offer tests. On the final code, 40 tests across
the five monitoring files passed. That run included the cases for
clock changes, ambiguous captures, reused controls, reopened ads,
changed identifiers and displaced older comparisons.

Both private artifact checks reproduced the committed JSON byte
for byte. The earlier within-building calculation also reproduced
after the two offer monitors began sharing the same eligibility
expression. An independent Python replay reconstructed every
matched sequence count from the capture stream on both dates.
The [aggregate check](summary.py) reads only committed summaries.

The full formatter had also reformatted ten unrelated scripts in
local output directories. Formatting their saved originals reproduced
each changed file exactly. We restored the original bytes and
checked them again after excluding the root output directory from
Ruff. The directory has no tracked source files. Both repository
format and lint checks and their tests passed. The report's five
controls and seven disclosures were checked at widths of 358 and
840 pixels, including horizontal overflow with all details open.
