# Make reviewed record changes visible to the corrections ledger

The [initial offer audit](product-integrity-2026-12-12.md) and
[additional use review](alternative-uses-2026-12-12.md) found
328 non-apartment offers whose quoted evidence survived both the
December 5 and December 11 exports. A month and bedroom guard alone
can keep excluding an ad after a change to its text, unit or use.

An optional `when.record_sha256` on an exclude or set pins the export's
64 lowercase hexadecimal digest of the **entire reviewed record**.
[Status](../../pipeline/models/ledger/status.sql) compares it to the
record selected by `ads.latest_record`, including its response ID
tie break. A new answer without a record leaves the last stored
record in place. A different stored record makes the decision stale
until reviewed, even if the difference is unrelated to the decision.
A later return to the exact reviewed record again satisfies the
guard. Existing entries without a pin retain their previous behavior.
This does not modify the requirements for backing a correction.

In the pipeline environment run [pin.py](record-guards-2026-12-12/pin.py)
with the December 11 pipeline database and a new local output path
ending in `.ndjson`. Use the two evidence caches from the
[identity study](identity-quality-2026-12-11/snapshot.py). The script
checks both original quotes, uses the export digest associated with
each reviewed capture, and only prepares decisions with identical
digests in both exports. It checks the actual status SQL, introduces
a deliberate digest mismatch on every decision, and replays grouping
and history in temporary tables. The companion CSV lists surviving
ads losing earlier observations. Keep the proposals outside the
active ledger.

Three commercial ads (4926486, 4884296, 5187203) retain the quoted
text but have different record hashes. Leave them aside. The resulting
325 proposals cover 285 nonresidential and 40 shared-space offers.
All pass on December 11 and all 325 correctly go stale in the
perturbation. Across 6,639 original rows in 292 buildings, 325 rows
leave, none enter, and 32 split identifiers are renumbered. No pair
of surviving ads joins or separates. 31 ads lose earlier observations.
The SHA-256 of the generated proposal file is
`81592f44d8bfc90a618a62cecda61a1edc31409b68f1f560b451c3c2a165d725`.

Next compare a separate SQLMesh build with these proposals against
the isolated December 11 build that already has the outdoor furniture
fix. Require exactly those removals, no other field changes except
piece numbering, and identical sets of surviving history pairs.

The same check against the isolated December 5 database produced a
byte-identical proposal file. The 292 buildings then contained 6,634
fit-ready rows. All 325 decisions matched there and rejected a
perturbed digest. Again 32 IDs changed number without changing pairs.
The list of 31 surviving ads losing history and their remaining
history counts matched the December 11 list exactly.

### Full isolated rebuild

The [archive check](record-guards-2026-12-12/check.py) passed. With the
same input exports, the candidate fell from 2,875,718 to 2,875,393
rows. It removed the exact 325 ads once each and introduced none.
All fields of every surviving row compared equal in order except
32 renumbered split identifiers. The mapping within buildings was
one to one in both directions. The resulting file was
`rows-4ad79c2e62a429b2.parquet`. This tests the pipeline effect.
It does not estimate a model improvement. These remain proposals.

### Independent replay from empty state

With fresh SQLMesh state, an empty records cache and a fresh projection
of the source data, the build took about 37 minutes locally. The city
inputs, source exports and ledger were the same. All 325 exclusions
and the same 32 identifier changes reproduced. The entire rows, ads and
records exports matched the prior incremental candidate byte for byte.
Their SHA-256 prefixes were `4ad79c2e62a429b2`, `616988157aba8d4d`
and `8a255525ad4ad399`. See the [full comparison](archive-changes-2026-12-12.md)
for a separate check of the effect of restoring outdoor amenities.
