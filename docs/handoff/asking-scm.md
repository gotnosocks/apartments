# Independent asking-rent study

The three-borough experiment lives in `rent_scm`. It has no serving or publication
step. Use the local `bash rent_scm/run -m …` driver in the foreground. On thelio
it checks available memory and swap and uses a single 3 GiB light scope. Never
overlap local extractions or run full price fits on the shared host. The combined
model, building transfer test, earlier-export and masked replays, active-ad
comparisons, return hurdle, weekly paths and last-offer equations have been
scored. See `docs/notes/asking-scm-2026-12-12.md` and `rent_scm/results`.
Private inputs and fitted weights live in `data/model/scm` in this checkout.
The Modal budget is shared across all stages via its `modal.jsonl`. All work
uses the three-borough snapshot e6deb79ae55ebdd2.

Run the reserved next-morning evaluation via `rent_scm.arrival` in order
(`prepare`, `predict --modal`, save the seal, then `score`) when the catalog
adds its December 13 morning build. Do not overwrite an existing forecast.
Rebuild the report and zip via `rent_scm.package` after any code or results edits.
