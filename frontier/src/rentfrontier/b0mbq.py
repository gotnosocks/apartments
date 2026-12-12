"""Keep Manhattan, Brooklyn and Queens in a market dataset after b0textflags.

    python -m rentfrontier.b0mbq SRC OUT [--bedtext DIR] [--pipeline-rows PATH]

Use the building registry already pinned for the fit. Refuse unknown buildings:
silently dropping them could hide a stale registry. Preserve order, schema,
feature inputs and the upstream market exclusions. The counts under bedtext
and textflags describe those earlier steps, while rows, flags, latest_day_how
and market status/open describe the retained rows.
"""

import argparse
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .b0data import sha256
from .market import OPEN

BOROUGHS = ("1", "3", "4")
REGISTRIES = ("building_attrs", "two_zone", "whitened_zones")


def _registry(src, m, bedtext, pipeline_rows):
    inputs = json.loads((src / "inputs.json").read_text())
    if m["market"]["inputs"] != inputs or m["market"]["backtest"] is not False:
        raise ValueError("expected current market with matching inputs")
    if "mbq_filter" in m or "fractional_beds" in m:
        raise ValueError("already processed")
    if not m.get("bedtext") or not m.get("textflags"):
        raise ValueError("expected bedtext and textflags")
    bedtext = bedtext or Path(m["textflags"]["source"])
    parent = json.loads((bedtext / "manifest.json").read_text())
    if (
        Path(m["textflags"]["source"]).resolve() != bedtext.resolve()
        or m["textflags"]["source_rows_sha256"] != parent["rows_sha256"]
        or sha256(bedtext / "rows.parquet") != parent["rows_sha256"]
        or any(m[k] != parent[k] for k in ("build", "market", "bedtext", "rows"))
        or json.loads((bedtext / "inputs.json").read_text()) != inputs
    ):
        raise ValueError("textflags do not match bedtext source")
    pipeline_rows = pipeline_rows or Path(m["build"]["rows"]["path"])
    pinned = m["build"]["rows"]
    if (
        Path(pinned["path"]).resolve() != pipeline_rows.resolve()
        or sha256(pipeline_rows) != pinned["sha256"]
        or any(
            Path(value).resolve() != pipeline_rows.resolve()
            for key, value in inputs.items()
            if key.endswith(".ROWS")
        )
    ):
        raise ValueError("pipeline rows do not match build")
    paths = {Path(inputs[f"rentfrontier.{key}.REGISTRY"]) for key in REGISTRIES}
    if len(paths) != 1:
        raise ValueError("inconsistent building registries")
    registry = paths.pop()
    # The age snapshot names the attributes build that pinned the registry
    # and the pipeline file together. inputs.json alone pins only their paths.
    age = Path(inputs["rentfrontier.building_zones_age.AGE_SNAPSHOT"])
    snapshot = json.loads((age / "provenance.json").read_text())
    attrs = Path(snapshot["attrs"]).parent
    digests = json.loads((attrs / "provenance.json").read_text())["inputs"]
    if (
        Path(snapshot["registry"]) != registry
        or digests.get(str(registry)) != sha256(registry)
        or digests.get(pinned["path"]) != pinned["sha256"]
    ):
        raise ValueError("registry or rows differ from the attributes snapshot")
    return registry


def _add_counts(counts, arr):
    for item in pc.value_counts(arr).to_pylist():
        if item["values"] is not None:
            counts[item["values"]] += item["counts"]


def _filter(source, registry, dst, m):
    table = pq.read_table(registry, columns=["building", "bbl"]).combine_chunks()
    if not len(table):
        raise ValueError("empty registry")
    keys = table["building"].chunk(0)
    if keys.null_count or len(pc.unique(keys)) != len(keys):
        raise ValueError("duplicate or missing registry building")
    codes = pc.cast(table["bbl"], pa.string())
    codes = pc.if_else(pc.match_substring_regex(codes, r"^[1-5][0-9]{9}$"), codes, None)
    borough = pc.utf8_slice_codeunits(codes, 0, 1).combine_chunks()
    flags = dict.fromkeys(m["flags"], 0)
    how, status, by_borough = Counter(), Counter(), Counter()
    n = opened = 0
    with pq.ParquetWriter(dst, source.schema_arrow, compression="zstd") as writer:
        for batch in source.iter_batches():
            digit = pc.take(
                borough, pc.index_in(batch.column("building"), value_set=keys)
            )
            if digit.null_count:
                raise ValueError("unknown building or invalid BBL")
            _add_counts(by_borough, digit)
            kept = batch.filter(pc.is_in(digit, value_set=pa.array(BOROUGHS)))
            if not len(kept):
                continue
            state = pc.fill_null(kept.column("status"), "missing")
            if not kept.column("open").equals(
                pc.is_in(state, value_set=pa.array(OPEN))
            ):
                raise ValueError("market status and open flag disagree")
            n += len(kept)
            opened += pc.sum(kept.column("open")).as_py()
            _add_counts(status, state)
            _add_counts(how, kept.column("latest_day_how"))
            for name in flags:
                flags[name] += pc.sum(kept.column(name)).as_py() or 0
            writer.write_batch(kept)
    if not n:
        raise ValueError("empty three-borough dataset")
    m.update(rows=n, flags=flags, latest_day_how=how)
    m["market"].update(open=opened, status=status)
    return by_borough


def build(src: Path, out: Path, *, bedtext=None, pipeline_rows=None) -> dict:
    if out.exists():
        raise FileExistsError(out)
    m = json.loads((src / "manifest.json").read_text())
    registry = _registry(src, m, bedtext, pipeline_rows)
    rows = src / "rows.parquet"
    source = pq.ParquetFile(rows)
    if source.metadata.num_rows != m["rows"] or sha256(rows) != m["rows_sha256"]:
        raise ValueError("source rows differ from manifest")
    required = {
        "bed_text",
        "bed_text_fewer",
        "bed_text_more",
        "bed_flex_at",
        "income_restricted_v2",
        "shared_space_v2",
        "building",
        "status",
        "open",
    }
    if missing := required.difference(source.schema_arrow.names):
        raise ValueError(f"missing market columns: {sorted(missing)}")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "dataset"
        dest.mkdir()
        dst = dest / "rows.parquet"
        counts = _filter(source, registry, dst, m)
        m["mbq_filter"] = dict(
            source=str(src.resolve()),
            source_rows_sha256=m["rows_sha256"],
            registry=str(registry.resolve()),
            registry_sha256=sha256(registry),
            boroughs=list(BOROUGHS),
            source_counts=counts,
            dropped_rows=source.metadata.num_rows - m["rows"],
        )
        m["rows_sha256"] = sha256(dst)
        for name in ("inputs.json", "set_aside.parquet"):
            if (src / name).is_file():
                shutil.copyfile(src / name, dest / name)
        (dest / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
        dest.rename(out)
    return m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bedtext", type=Path)
    parser.add_argument("--pipeline-rows", type=Path)
    result = build(**vars(parser.parse_args()))
    print(json.dumps(result["mbq_filter"], indent=2))
