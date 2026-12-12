"""Build an isolated onefit trial with bedroom-specific histories.

    python -m rentfrontier.b0history SRC OUT [--preserve-layout]

This tests how much information to share across ads. A different bedroom
count can reflect a conversion, typo or marketing decision. The new grouping
never asserts a different physical apartment and does not touch the ledger.
"""

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .b0data import sha256

REFERENCE = "onefit_reference_unit_id"
SEPARATOR = "|bedrooms="


_PIECE = re.compile(r"~(\d+)$")


def layout_piece(unit: str, beds: int) -> str:
    """Keep the original whole-unit key used by layout features and cautions.

    These readers strip a single trailing ~number. Encode the source piece
    digits (empty for the first piece) and two bedroom digits together.
    Preserve leading zeros so different source histories can never merge.
    """
    if not 0 <= beds <= 99 or "\n" in unit:
        raise ValueError("layout pieces need a single-line ID and 0–99 bedrooms")
    old = _PIECE.search(unit)
    if old:
        return f"{unit}{beds:02d}"
    return f"{unit}~{beds:02d}"


def subdivide(src: Path, dst: Path, *, preserve_layout=False) -> dict:
    """Partition each history by its own coded bedroom count without reading prices.

    Appending a suffix to every ID makes the grouping independent of row order
    and future ads. Restore the original IDs only when drawing the test set.
    """
    file = pq.ParquetFile(src)
    schema = file.schema_arrow
    if REFERENCE in schema.names:
        raise ValueError("input already carries reference histories")
    field = schema.field("unit_id")
    target = schema.append(pa.field(REFERENCE, field.type))
    n = 0
    with pq.ParquetWriter(dst, target, compression="zstd") as writer:
        for batch in file.iter_batches():
            unit = batch.column("unit_id")
            beds = batch.column("bedrooms")
            if (
                unit.null_count
                or beds.null_count
                or pc.any(pc.match_substring(unit, SEPARATOR)).as_py()
            ):
                raise ValueError(
                    "expected complete IDs without the trial suffix and complete bedroom counts"
                )
            count = pc.cast(beds, pa.int32(), safe=True)
            if pc.any(pc.less(count, 0)).as_py():
                raise ValueError("negative bedroom count")
            if preserve_layout:
                new_id = pa.array(
                    [
                        layout_piece(u, b)
                        for u, b in zip(
                            unit.to_pylist(), count.to_pylist(), strict=True
                        )
                    ],
                    type=field.type,
                )
            else:
                new_id = pc.binary_join_element_wise(
                    unit,
                    pc.cast(count, field.type),
                    pa.scalar(SEPARATOR, type=field.type),
                )
            out = batch.set_column(schema.get_field_index("unit_id"), field, new_id)
            out = out.append_column(target.field(REFERENCE), unit)
            writer.write_batch(out)
            n += len(batch)
    return {
        "rows": n,
        "rule": "separate by coded bedroom count within original history",
        "preserve_layout": preserve_layout,
    }


def build(src: Path, out: Path, *, preserve_layout=False):
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((src / "manifest.json").read_text())
    raw = src / "rows.parquet"
    if sha256(raw) != manifest["rows_sha256"]:
        raise ValueError("input rows differ from manifest")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / "dataset"
        dest.mkdir()
        info = subdivide(raw, dest / "rows.parquet", preserve_layout=preserve_layout)
        for path in src.iterdir():
            if path.is_file() and path.name not in {"rows.parquet", "manifest.json"}:
                shutil.copyfile(path, dest / path.name)
        info.update(
            source=str(src.resolve()),
            source_rows=manifest["rows_sha256"],
            code=sha256(Path(__file__)),
        )
        manifest["history_trial"] = info
        manifest["rows_sha256"] = sha256(dest / "rows.parquet")
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dest.rename(out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--preserve-layout",
        action="store_true",
        help="keep same-page bedroom and bathroom change flags across pieces",
    )
    args = parser.parse_args()
    result = build(args.src, args.out, preserve_layout=args.preserve_layout)
    print(result["history_trial"], result["rows_sha256"])
