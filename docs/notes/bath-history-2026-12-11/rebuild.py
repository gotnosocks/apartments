"""Replay this batch's ledger sets against the frozen December 5 fit and feature rows.

Usage: .venv/bin/python docs/notes/bath-history-2026-12-11/rebuild.py OUT
This is an isolated experiment. It never advances the pipeline catalog.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BASE = Path(
    "/data1/apartments/frontier/runs/drift-building-phase-unitkn-ablate-b0-onefit-be73acf1-mbq-live-1205"
)
BATCH = Path(__file__).with_name("candidate.ndjson")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def patch(src, dst, edits, held=None):
    """Preserve order, schema, targets and other features. Reject stale or duplicate edits."""
    source = pq.ParquetFile(src)
    schema = source.schema_arrow
    seen = set()
    offset = 0
    idx = schema.get_field_index("full_baths")
    ids = pa.array(list(edits), type=schema.field("listing_id").type)
    with pq.ParquetWriter(dst, schema, compression="zstd") as out:
        for batch in source.iter_batches(batch_size=65536):
            mask = pc.is_in(batch.column("listing_id"), value_set=ids)
            if pc.any(mask).as_py():
                values = batch.column(idx).to_pylist()
                for i in pc.indices_nonzero(mask).to_pylist():
                    lid = batch.column("listing_id")[i].as_py()
                    rec = edits[lid]
                    if lid in seen or (held is not None and held[offset + i]):
                        raise ValueError(f"duplicate or held-out ad {lid}")
                    for key, wanted in rec["when"].items():
                        if key == "period" and held is not None:
                            continue
                        found = batch.column(key)[i].as_py()
                        if key == "period":
                            found = found.strftime("%Y-%m")
                        if found != wanted:
                            raise ValueError(f"stale {lid} {key}")
                    if (
                        rec["set"]["half_baths"]
                        != batch.column("half_baths")[i].as_py()
                    ):
                        raise ValueError(f"half bath change {lid}")
                    values[i] = rec["set"]["full_baths"]
                    seen.add(lid)
                batch = batch.set_column(
                    idx,
                    schema.field(idx),
                    pa.array(values, type=schema.field(idx).type),
                )
            out.write_batch(batch)
            offset += batch.num_rows
    if seen != set(edits) or (held is not None and offset != len(held)):
        raise ValueError("missing rows or inconsistent split")


def batch(candidate):
    lines = BATCH.read_bytes().splitlines(keepends=True)
    if candidate:
        return lines
    # Reconstruct the exact preregistered 110 before the later evidence vetoes.
    lines += (
        Path(__file__)
        .with_name("deferred.ndjson")
        .read_bytes()
        .splitlines(keepends=True)
    )
    lines.sort(key=lambda line: json.loads(line)["listing_id"])
    if (
        hashlib.sha256(b"".join(lines)).hexdigest()
        != "ae6352c6d209699b92ef6f4effb5a19199a621b952eaba651bfb228e097d2652"
    ):
        raise ValueError("changed experimental batch")
    return lines


def main(out, candidate):
    result = json.loads((BASE / "result.json").read_text())
    src = Path(result["dataset"])
    manifest = json.loads((src / "manifest.json").read_text())
    source = manifest["build"]["rows"]
    raw = Path(source["path"])
    if (
        sha(src / "rows.parquet") != result["dataset_observations_sha256"]
        or sha(raw) != source["sha256"]
    ):
        raise ValueError("changed December 5 inputs")
    edits = {}
    lines = batch(candidate)
    for line in lines:
        rec = json.loads(line)
        lid = rec["listing_id"]
        if (
            rec["change"] != "set"
            or set(rec["set"]) != {"full_baths", "half_baths"}
            or lid in edits
        ):
            raise ValueError(f"unsupported entry for {lid}")
        edits[lid] = rec
    if not edits or out.exists():
        raise ValueError("expected edits and a new output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dst = Path(tmp) / "dataset"
        dst.mkdir()
        with np.load(BASE / "posterior.npz") as z:
            patch(src / "rows.parquet", dst / "rows.parquet", edits, z["heldout"])
        patch(raw, dst / "pipeline.parquet", edits)
        inputs = json.loads((src / "inputs.json").read_text())
        for k, v in inputs.items():
            if k.endswith(".ROWS"):
                if v != str(raw):
                    raise ValueError("unexpected pipeline snapshot")
                inputs[k] = str(out / "pipeline.parquet")
        manifest["market"]["inputs"] = inputs
        manifest["bath_history"] = {
            "source_run": BASE.name,
            "source_rows_sha256": manifest["rows_sha256"],
            "source_pipeline": source,
            "ledger": str(BATCH),
            "ledger_sha256": hashlib.sha256(b"".join(lines)).hexdigest(),
            "experimental": not candidate,
            "training_edits": len(edits),
        }
        manifest["rows_sha256"] = sha(dst / "rows.parquet")
        manifest["build"]["rows"] = {
            "path": str(out / "pipeline.parquet"),
            "sha256": sha(dst / "pipeline.parquet"),
        }
        for name, data in [("inputs", inputs), ("manifest", manifest)]:
            (dst / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
        dst.rename(out)
        print(manifest["bath_history"], manifest["rows_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--candidate", action="store_true", help="apply just the 104 proposed entries"
    )
    args = parser.parse_args()
    main(args.out.resolve(), args.candidate)
